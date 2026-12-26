#!/usr/bin/env python
"""Controlled benchmarks on V-JEPA 2 features + masked surprise + high-frequency dual stream.

Experiments (strictly identical leakage-free splits; SDXL & DALLE2 100% held out):
  - Exp 0a: Zero-shot real-only Mahalanobis on 14-d masked JEPA surprise
  - Exp 0b: Zero-shot real-only PCA(256)+LedoitWolf Mahalanobis on 6158-d V-JEPA 2 + surprise
  - Exp 1a: Linear probe (L2 logistic regression) on standardized 6158-d features
  - Exp 1b: Bottleneck MLP (ablation: lambda_sadl=0 vs 0.1 variance+decorrelation reg)
  - Exp 2 : Dual-Stream MoE-JEPA (Frozen V-JEPA 2 + Trainable SRM/NPR ResNet + 4-Expert MoE)

Saves:
  - jepa_benchmark_report.json
  - best_jepa_forensic.pt (winning model weights + normalization + calibrated threshold)
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
CACHE_DIR = Path(r"D:\aigi\jepa_cache")
REPORT_PATH = HERE / "jepa_benchmark_report.json"
BEST_CKPT_PATH = HERE / "best_jepa_forensic.pt"
UNSEEN = {"SDXL", "DALLE2"}
SEED = 20261208


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def calibrate_threshold_on_val(y_val: np.ndarray, s_val: np.ndarray, max_fpr: float = 0.05) -> float:
    """Select threshold strictly on validation split maximizing TPR subject to FPR <= max_fpr."""
    neg = np.sort(s_val[y_val == 0])
    pos = s_val[y_val == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 0.0
    # Candidate thresholds at quantiles of negative validation scores up to max_fpr
    q_grid = np.linspace(1.0 - max_fpr, 1.0, 201)
    best_thr = float(np.quantile(neg, 1.0 - max_fpr))
    best_j = -1.0
    for q in q_grid:
        t = float(np.quantile(neg, min(1.0, q)))
        fpr = float(np.mean(neg >= t))
        if fpr > max_fpr + 1e-6:
            continue
        tpr = float(np.mean(pos >= t))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_thr = t
    return best_thr


def to_prob_centered(scores: np.ndarray, thr: float, scale: float) -> np.ndarray:
    """Convert raw score or logit to a smooth [0, 1] display probability centered at thr -> 0.5."""
    x = np.clip((scores - thr) / max(scale, 1e-6), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def evaluate_model_scores(
    name: str,
    s_val: np.ndarray,
    y_val: np.ndarray,
    s_real_test: np.ndarray,
    s_seen_test: np.ndarray,
    g_seen_test: List[str],
    s_unseen_test: np.ndarray,
    g_unseen_test: List[str],
    ood_scores: Dict[str, Tuple[np.ndarray, List[str]]],
    rob_scores: Dict[str, Dict[str, np.ndarray]],
    is_logit: bool = True,
) -> Dict[str, Any]:
    thr = calibrate_threshold_on_val(y_val, s_val, max_fpr=0.05)
    val_auc = safe_auc(y_val, s_val)
    real_val_fpr = float(np.mean(s_val[y_val == 0] >= thr))
    real_test_fpr = float(np.mean(s_real_test >= thr))

    # Scale for calibrated display probability (IQR of val scores or 1.0 for logits)
    disp_scale = 1.0 if is_logit else max(float(np.std(s_val[y_val == 0])), 1e-6)

    per_gen: Dict[str, Dict[str, Any]] = {}
    for gen in sorted(set(g_seen_test)):
        mask = np.array([g == gen for g in g_seen_test])
        sg = s_seen_test[mask]
        y_bin = np.concatenate([np.ones(len(sg)), np.zeros(len(s_real_test))])
        sc_bin = np.concatenate([sg, s_real_test])
        per_gen[gen] = {
            "n": int(len(sg)),
            "auc_vs_real": round(safe_auc(y_bin, sc_bin), 4),
            "tpr_at_thr": round(float(np.mean(sg >= thr)), 4),
            "is_unseen": False,
        }
    for gen in sorted(set(g_unseen_test)):
        mask = np.array([g == gen for g in g_unseen_test])
        sg = s_unseen_test[mask]
        y_bin = np.concatenate([np.ones(len(sg)), np.zeros(len(s_real_test))])
        sc_bin = np.concatenate([sg, s_real_test])
        per_gen[gen] = {
            "n": int(len(sg)),
            "auc_vs_real": round(safe_auc(y_bin, sc_bin), 4),
            "tpr_at_thr": round(float(np.mean(sg >= thr)), 4),
            "is_unseen": True,
        }

    seen_mean_auc = float(np.mean([v["auc_vs_real"] for v in per_gen.values() if not v["is_unseen"]]))
    unseen_mean_auc = float(np.mean([v["auc_vs_real"] for v in per_gen.values() if v["is_unseen"]]))

    ood_summary: Dict[str, Any] = {}
    for grp, (sc, names) in ood_scores.items():
        if grp in ("handwriting_99", "real_highres"):
            ood_summary[grp] = {
                "n": int(len(sc)),
                "fpr_at_thr": round(float(np.mean(sc >= thr)), 4),
                "mean_prob": round(float(np.mean(to_prob_centered(sc, thr, disp_scale))), 4),
            }
        elif grp == "joycn_modern_ai":
            ood_summary[grp] = {
                "n": int(len(sc)),
                "tpr_at_thr": round(float(np.mean(sc >= thr)), 4),
                "mean_prob": round(float(np.mean(to_prob_centered(sc, thr, disp_scale))), 4),
            }
        else:
            probs = to_prob_centered(sc, thr, disp_scale)
            ood_summary[grp] = {
                nm: {
                    "score": round(float(s_i), 4),
                    "prob": round(float(p_i), 4),
                    "pred": "AI" if s_i >= thr else "REAL",
                }
                for nm, s_i, p_i in zip(names, sc, probs)
            }

    rob_summary: Dict[str, Any] = {}
    for deg, dmap in rob_scores.items():
        rt = dmap["real_test"]
        sd = dmap["SDXL"]
        dl = dmap["DALLE2"]
        hw = dmap["handwriting_99"]
        auc_sdxl = safe_auc(np.concatenate([np.ones(len(sd)), np.zeros(len(rt))]), np.concatenate([sd, rt]))
        auc_dalle2 = safe_auc(np.concatenate([np.ones(len(dl)), np.zeros(len(rt))]), np.concatenate([dl, rt]))
        rob_summary[deg] = {
            "sdxl_auc": round(auc_sdxl, 4),
            "dalle2_auc": round(auc_dalle2, 4),
            "unseen_mean_auc": round(0.5 * (auc_sdxl + auc_dalle2), 4),
            "real_test_fpr": round(float(np.mean(rt >= thr)), 4),
            "handwriting_99_fpr": round(float(np.mean(hw >= thr)), 4),
        }

    return {
        "name": name,
        "threshold": round(float(thr), 6),
        "val_auc": round(val_auc, 4),
        "seen_mean_auc": round(seen_mean_auc, 4),
        "unseen_mean_auc": round(unseen_mean_auc, 4),
        "real_val_fpr": round(real_val_fpr, 4),
        "real_test_fpr": round(real_test_fpr, 4),
        "per_generator": per_gen,
        "ood": ood_summary,
        "robustness": rob_summary,
        "disp_scale": round(float(disp_scale), 6),
        "is_logit": bool(is_logit),
    }


def sadl_inspired_reg(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Variance floor + off-diagonal covariance decorrelation on bottleneck features.

    Inspired by Junhan Sun's SADL (demand-supply collapse prevention), applied here
    to prevent a supervised/fusion bottleneck from collapsing onto one generator shortcut.
    """
    if z.shape[0] < 4:
        return z.new_tensor(0.0)
    z = z.float()
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / float(z.shape[0] - 1)
    diag = torch.eye(cov.shape[0], device=z.device, dtype=cov.dtype)
    off = cov * (1.0 - diag)
    cov_loss = (off.pow(2).sum()) / float(cov.shape[0])
    return var_loss + 0.04 * cov_loss


# --------------------------------------------------------------------------- Models
class BottleneckMLP(nn.Module):
    def __init__(self, in_dim: int = 6158, hidden: int = 512, bn_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, bn_dim),
            nn.LayerNorm(bn_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(bn_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        logit = self.head(z).squeeze(-1)
        return logit, z


def _build_srm_kernels() -> torch.Tensor:
    """Build 30 classic 5x5 SRM high-pass filters applied as luminance residual bank."""
    # Core canonical SRM kernels (embedded in 5x5), expanded across rotations & orders
    k_list = []
    # 1st order directional (8)
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -1.0
        k[2 + dy, 2 + dx] = 1.0
        k_list.append(k)
    # 2nd order directional (4)
    for (y1, x1), (y2, x2) in [((0, -1), (0, 1)), ((-1, 0), (1, 0)), ((-1, -1), (1, 1)), ((-1, 1), (1, -1))]:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -2.0
        k[2 + y1, 2 + x1] = 1.0
        k[2 + y2, 2 + x2] = 1.0
        k_list.append(k / 2.0)
    # 3rd order directional (4)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2 - dy, 2 - dx] = -1.0
        k[2, 2] = 3.0
        k[2 + dy, 2 + dx] = -3.0
        k[2 + 2 * dy, 2 + 2 * dx] = 1.0
        k_list.append(k / 3.0)
    # Square 3x3 & 5x5 KV / Laplacian (4)
    lap3 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
    sq3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0
    sq3b = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32) / 4.0
    diag3 = np.array([[-1, 0, -1], [0, 4, 0], [-1, 0, -1]], dtype=np.float32) / 4.0
    for m3 in (lap3, sq3, sq3b, diag3):
        k = np.zeros((5, 5), dtype=np.float32)
        k[1:4, 1:4] = m3
        k_list.append(k)
    kv = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32) / 12.0
    k_list.append(kv)
    # Edge 5x5 (4 rotations) + 3x3 edge (4 rotations) + 1 Gabor-like high-pass
    e5 = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / 12.0
    for rot in range(4):
        k_list.append(np.rot90(e5, rot).copy())
    e3 = np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], dtype=np.float32) / 4.0
    for rot in range(4):
        k = np.zeros((5, 5), dtype=np.float32)
        k[1:4, 1:4] = np.rot90(e3, rot)
        k_list.append(k)
    cb = np.array([
        [1, -1, 1, -1, 1],
        [-1, 1, -1, 1, -1],
        [1, -1, 1, -1, 1],
        [-1, 1, -1, 1, -1],
        [1, -1, 1, -1, 1],
    ], dtype=np.float32) / 25.0
    k_list.append(cb)
    assert len(k_list) == 30
    return torch.from_numpy(np.stack(k_list, axis=0)).unsqueeze(1)  # (30, 1, 5, 5)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class HighFreqForensicNet(nn.Module):
    """Lightweight SRM (30-ch luminance) + NPR (3-ch RGB) residual forensic CNN (~0.9M params)."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.register_buffer("srm_weight", _build_srm_kernels())  # (30, 1, 5, 5)
        self.in_bn = nn.BatchNorm2d(33)
        self.stem = nn.Sequential(
            nn.Conv2d(33, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.stage1 = ConvBlock(48, 48, stride=1)
        self.stage2 = ConvBlock(48, 96, stride=2)
        self.stage3 = ConvBlock(96, 160, stride=2)
        self.stage4 = ConvBlock(160, 256, stride=2)
        self.proj = nn.Sequential(
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        # Luminance SRM residuals
        luma = 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]
        srm = F.conv2d(luma, self.srm_weight, padding=2)
        srm = torch.clamp(srm, -0.5, 0.5)
        # NPR resampling residual (local interpolation fingerprint)
        down = F.interpolate(rgb_01, scale_factor=0.5, mode="bilinear", align_corners=False)
        up = F.interpolate(down, size=rgb_01.shape[-2:], mode="bilinear", align_corners=False)
        npr = torch.clamp(rgb_01 - up, -0.5, 0.5)
        x = self.in_bn(torch.cat([srm, npr], dim=1))
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        mean = h.mean(dim=(2, 3))
        std = h.std(dim=(2, 3), unbiased=False)
        return self.proj(torch.cat([mean, std], dim=1))


class DualStreamMoEJEPA(nn.Module):
    """Frozen V-JEPA 2 world model features + trainable SRM/NPR CNN + 4-expert gated MoE."""

    def __init__(self, jepa_dim: int = 6158, emb_dim: int = 256, n_experts: int = 4, bn_dim: int = 128):
        super().__init__()
        self.jepa_proj = nn.Sequential(
            nn.Linear(jepa_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.hf_net = HighFreqForensicNet(out_dim=emb_dim)
        self.aux_jepa = nn.Linear(emb_dim, 1)
        self.aux_hf = nn.Linear(emb_dim, 1)

        in_fuse = emb_dim * 3
        self.fuse_norm = nn.LayerNorm(in_fuse)
        self.router = nn.Linear(in_fuse, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_fuse, bn_dim),
                nn.LayerNorm(bn_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            for _ in range(n_experts)
        ])
        self.head = nn.Linear(bn_dim, 1)

    def forward(
        self, jepa_x: torch.Tensor, rgb_01: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_j = self.jepa_proj(jepa_x)
        z_h = self.hf_net(rgb_01)
        u = self.fuse_norm(torch.cat([z_j, z_h, z_j * z_h], dim=-1))
        gates = F.softmax(self.router(u), dim=-1)  # (B, E)
        exp_out = torch.stack([exp(u) for exp in self.experts], dim=1)  # (B, E, bn_dim)
        z_fused = torch.sum(gates.unsqueeze(-1) * exp_out, dim=1)
        logit = self.head(z_fused).squeeze(-1)
        logit_j = self.aux_jepa(z_j).squeeze(-1)
        logit_h = self.aux_hf(z_h).squeeze(-1)
        return logit, logit_j, logit_h, z_fused, gates


# --------------------------------------------------------------------------- Dataset for Exp 2
def _resize_short(im: Image.Image, target: int) -> Image.Image:
    w, h = im.size
    if w == target and h == target:
        return im
    scale = target / min(w, h)
    return im.resize((max(target, int(round(w * scale))), max(target, int(round(h * scale)))), Image.BICUBIC)


def _jpeg_rt(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class DualStreamDataset(Dataset):
    def __init__(
        self,
        paths: List[str],
        jepa_clean: torch.Tensor,
        labels: np.ndarray,
        mode: str = "center",
        jepa_aug: Optional[torch.Tensor] = None,
        size: int = 256,
    ):
        self.paths = paths
        self.jepa_clean = jepa_clean
        self.jepa_aug = jepa_aug
        self.labels = labels
        self.mode = mode
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            if self.mode == "train":
                if random.random() < 0.70:
                    im = _jpeg_rt(im, random.randint(60, 95))
                if random.random() < 0.20:
                    im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
                if random.random() < 0.50:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                im = _resize_short(im, random.randint(self.size, int(self.size * 1.375)))
                w, h = im.size
                x0 = random.randint(0, w - self.size) if w > self.size else 0
                y0 = random.randint(0, h - self.size) if h > self.size else 0
                im = im.crop((x0, y0, x0 + self.size, y0 + self.size))
            elif self.mode == "jpeg75":
                im = _jpeg_rt(im, 75)
                im = _resize_short(im, self.size)
                w, h = im.size
                im = im.crop(((w - self.size) // 2, (h - self.size) // 2, (w - self.size) // 2 + self.size, (h - self.size) // 2 + self.size))
            elif self.mode == "resize512_jpeg80":
                if min(im.size) > 512:
                    im = _resize_short(im, 512)
                im = _jpeg_rt(im, 80)
                im = _resize_short(im, self.size)
                w, h = im.size
                im = im.crop(((w - self.size) // 2, (h - self.size) // 2, (w - self.size) // 2 + self.size, (h - self.size) // 2 + self.size))
            else:
                im = _resize_short(im, self.size)
                w, h = im.size
                im = im.crop(((w - self.size) // 2, (h - self.size) // 2, (w - self.size) // 2 + self.size, (h - self.size) // 2 + self.size))

        arr = np.asarray(im, dtype=np.float32) / 255.0
        rgb = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        if self.mode == "train" and self.jepa_aug is not None and random.random() < 0.5:
            jx = self.jepa_aug[idx]
        else:
            jx = self.jepa_clean[idx]
        return jx, rgb, float(self.labels[idx])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs-mlp", type=int, default=25)
    ap.add_argument("--epochs-moe", type=int, default=12)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    set_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V-JEPA 2 forensic experiments on {dev}", flush=True)

    # Load caches
    clean = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    rob = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)
    aug_file = CACHE_DIR / "genimage_train_aug.pt"
    has_aug = aug_file.exists()
    aug = torch.load(aug_file, map_location="cpu", weights_only=False) if has_aug else None
    print(f"Loaded caches: clean={clean['feats'].shape}, aug={has_aug}", flush=True)

    X_all = torch.cat([clean["feats"].float(), clean["surprise"].float()], dim=1)  # (N, 6158)
    S_all = clean["surprise"].float()
    y_all = clean["labels"].numpy()
    gens = clean["generators"]
    splits = np.array(clean["splits"])
    paths = clean["paths"]

    idx_rtr = np.where(splits == "real_train")[0]
    idx_ftr = np.where(splits == "fake_seen_train")[0]
    idx_tr = np.concatenate([idx_rtr, idx_ftr])
    idx_rva = np.where(splits == "real_val")[0]
    idx_fva = np.where(splits == "fake_seen_val")[0]
    idx_va = np.concatenate([idx_rva, idx_fva])
    idx_rte = np.where(splits == "real_test")[0]
    idx_ste = np.where(splits == "fake_seen_test")[0]
    idx_ute = np.where(splits == "fake_unseen_test")[0]

    g_ste = [gens[i] for i in idx_ste]
    g_ute = [gens[i] for i in idx_ute]

    # Build combined train tensors (clean + aug if present)
    if has_aug:
        Xa = torch.cat([aug["feats"].float(), aug["surprise"].float()], dim=1)
        ya = aug["labels"].numpy()
        X_tr_fit = torch.cat([X_all[idx_tr], Xa], dim=0)
        y_tr_fit = np.concatenate([y_all[idx_tr], ya])
    else:
        X_tr_fit = X_all[idx_tr]
        y_tr_fit = y_all[idx_tr]

    # Standardize strictly on train split
    feat_mean = X_tr_fit.mean(dim=0)
    feat_std = X_tr_fit.std(dim=0, unbiased=False).clamp_min(1e-6)
    X_all_std = (X_all - feat_mean) / feat_std
    X_tr_std = (X_tr_fit - feat_mean) / feat_std

    def _std_pair(f: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return (torch.cat([f.float(), s.float()], dim=1) - feat_mean) / feat_std

    # Prepare OOD & robust standardized tensors
    ood_groups = [k for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in ood]
    ood_X = {k: _std_pair(ood[k]["feats"], ood[k]["surprise"]) for k in ood_groups}
    ood_S = {k: ood[k]["surprise"].float() for k in ood_groups}
    ood_names = {k: ood[k]["names"] for k in ood_groups}

    rob_X = {
        deg: {sn: _std_pair(d["feats"], d["surprise"]) for sn, d in dmap.items()}
        for deg, dmap in rob.items()
    }
    rob_S = {
        deg: {sn: d["surprise"].float() for sn, d in dmap.items()}
        for deg, dmap in rob.items()
    }

    report: Dict[str, Any] = {
        "split_counts": {sp: int(np.sum(splits == sp)) for sp in sorted(set(splits))},
        "has_train_aug": has_aug,
        "experiments": [],
    }

    # ---------------------------------------------------------------- Exp 0a: Zero-shot Surprise (14-d)
    print("\n=== Exp 0a: Zero-Shot Real-Only Masked Surprise (14-d Mahalanobis) ===", flush=True)
    sm = S_all[idx_rtr].mean(dim=0)
    ss = S_all[idx_rtr].std(dim=0, unbiased=False).clamp_min(1e-6)
    lw_s = LedoitWolf().fit(((S_all[idx_rtr] - sm) / ss).numpy())

    def _maha_s(st: torch.Tensor) -> np.ndarray:
        z = ((st - sm) / ss).numpy() - lw_s.location_
        return np.sum((z @ lw_s.precision_) * z, axis=1)

    res_0a = evaluate_model_scores(
        "Exp0a_ZeroShot_Surprise14_Mahal",
        _maha_s(S_all[idx_va]), y_all[idx_va],
        _maha_s(S_all[idx_rte]),
        _maha_s(S_all[idx_ste]), g_ste,
        _maha_s(S_all[idx_ute]), g_ute,
        {k: (_maha_s(ood_S[k]), ood_names[k]) for k in ood_groups},
        {deg: {sn: _maha_s(rob_S[deg][sn]) for sn in dmap} for deg, dmap in rob_S.items()},
        is_logit=False,
    )
    report["experiments"].append(res_0a)
    print(f"  seen={res_0a['seen_mean_auc']:.4f} | UNSEEN={res_0a['unseen_mean_auc']:.4f} | "
          f"real_test_fpr={res_0a['real_test_fpr']:.4f} | hw_fpr={res_0a['ood']['handwriting_99']['fpr_at_thr']:.4f}", flush=True)

    # ---------------------------------------------------------------- Exp 0b: Zero-shot V-JEPA 2 PCA(256) + Mahal
    print("\n=== Exp 0b: Zero-Shot Real-Only V-JEPA2+Surprise PCA(256)+Mahal ===", flush=True)
    rm = X_all[idx_rtr].mean(dim=0)
    rs = X_all[idx_rtr].std(dim=0, unbiased=False).clamp_min(1e-6)
    pca = PCA(n_components=256, random_state=SEED)
    zr_tr = pca.fit_transform(((X_all[idx_rtr] - rm) / rs).numpy())
    lw_f = LedoitWolf().fit(zr_tr)

    def _maha_f(xt: torch.Tensor) -> np.ndarray:
        z = pca.transform(((xt - rm) / rs).numpy()) - lw_f.location_
        return np.sum((z @ lw_f.precision_) * z, axis=1)

    res_0b = evaluate_model_scores(
        "Exp0b_ZeroShot_VJEPA2_PCA256_Mahal",
        _maha_f(X_all[idx_va]), y_all[idx_va],
        _maha_f(X_all[idx_rte]),
        _maha_f(X_all[idx_ste]), g_ste,
        _maha_f(X_all[idx_ute]), g_ute,
        {k: (_maha_f(ood[k]["feats"].float().new_tensor(torch.cat([ood[k]["feats"].float(), ood[k]["surprise"].float()], dim=1))), ood_names[k]) for k in ood_groups},
        {deg: {sn: _maha_f(torch.cat([rob[deg][sn]["feats"].float(), rob[deg][sn]["surprise"].float()], dim=1)) for sn in dmap} for deg, dmap in rob.items()},
        is_logit=False,
    )
    report["experiments"].append(res_0b)
    print(f"  seen={res_0b['seen_mean_auc']:.4f} | UNSEEN={res_0b['unseen_mean_auc']:.4f} | "
          f"real_test_fpr={res_0b['real_test_fpr']:.4f} | hw_fpr={res_0b['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
          f"rob_jpeg75_unseen={res_0b['robustness']['jpeg75']['unseen_mean_auc']:.4f}", flush=True)

    # ---------------------------------------------------------------- Exp 1a: Linear Probe (PyTorch L2 AdamW sweep on GPU)
    print("\n=== Exp 1a: Linear Probe on Frozen V-JEPA2 + Surprise ===", flush=True)
    Xtr_g = X_tr_std.to(dev)
    ytr_g = torch.from_numpy(y_tr_fit).float().to(dev)
    Xva_g = X_all_std[idx_va].to(dev)
    yva_np = y_all[idx_va]

    best_lin_auc, best_lin_state, best_wd = -1.0, None, None
    for wd in (1e-4, 1e-3, 1e-2, 5e-2, 2e-1):
        lin = nn.Linear(X_tr_std.shape[1], 1).to(dev)
        opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        for ep in range(30):
            lin.train()
            perm = torch.randperm(len(Xtr_g), device=dev)
            for b0 in range(0, len(Xtr_g), 512):
                bi = perm[b0 : b0 + 512]
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(lin(Xtr_g[bi]).squeeze(-1), ytr_g[bi])
                loss.backward()
                opt.step()
            sch.step()
        lin.eval()
        with torch.no_grad():
            sv = lin(Xva_g).squeeze(-1).cpu().numpy()
        auc_v = safe_auc(yva_np, sv)
        print(f"  wd={wd:.0e} -> val_auc={auc_v:.4f}", flush=True)
        if auc_v > best_lin_auc:
            best_lin_auc = auc_v
            best_wd = wd
            best_lin_state = {k: v.detach().cpu().clone() for k, v in lin.state_dict().items()}

    lin_best = nn.Linear(X_tr_std.shape[1], 1).to(dev)
    lin_best.load_state_dict(best_lin_state)
    lin_best.eval()

    def _lin_score(xt: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return lin_best(xt.to(dev)).squeeze(-1).cpu().numpy()

    res_1a = evaluate_model_scores(
        f"Exp1a_LinearProbe_wd{best_wd:.0e}",
        _lin_score(X_all_std[idx_va]), yva_np,
        _lin_score(X_all_std[idx_rte]),
        _lin_score(X_all_std[idx_ste]), g_ste,
        _lin_score(X_all_std[idx_ute]), g_ute,
        {k: (_lin_score(ood_X[k]), ood_names[k]) for k in ood_groups},
        {deg: {sn: _lin_score(rob_X[deg][sn]) for sn in dmap} for deg, dmap in rob_X.items()},
        is_logit=True,
    )
    report["experiments"].append(res_1a)
    print(f"  BEST wd={best_wd:.0e}: seen={res_1a['seen_mean_auc']:.4f} | UNSEEN={res_1a['unseen_mean_auc']:.4f} | "
          f"real_test_fpr={res_1a['real_test_fpr']:.4f} | hw_fpr={res_1a['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
          f"rob_jpeg75={res_1a['robustness']['jpeg75']['unseen_mean_auc']:.4f}", flush=True)

    # ---------------------------------------------------------------- Exp 1b: Bottleneck MLP (SADL ablation)
    mlp_states: Dict[str, Dict[str, torch.Tensor]] = {}
    for lam_sadl in (0.0, 0.1):
        tag = f"Exp1b_BottleneckMLP_sadl{lam_sadl}"
        print(f"\n=== {tag} ===", flush=True)
        set_seed(SEED)
        mlp = BottleneckMLP(in_dim=X_tr_std.shape[1], hidden=512, bn_dim=256, dropout=0.35).to(dev)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_mlp)
        best_auc, best_st = -1.0, None
        for ep in range(1, args.epochs_mlp + 1):
            mlp.train()
            perm = torch.randperm(len(Xtr_g), device=dev)
            for b0 in range(0, len(Xtr_g), 256):
                bi = perm[b0 : b0 + 256]
                xb = Xtr_g[bi] + 0.05 * torch.randn_like(Xtr_g[bi])
                yb = ytr_g[bi]
                opt.zero_grad()
                logit, z = mlp(xb)
                loss = F.binary_cross_entropy_with_logits(logit, yb)
                if lam_sadl > 0.0:
                    loss = loss + lam_sadl * sadl_inspired_reg(z)
                loss.backward()
                opt.step()
            sch.step()
            mlp.eval()
            with torch.no_grad():
                sv, _ = mlp(Xva_g)
                auc_v = safe_auc(yva_np, sv.cpu().numpy())
            if auc_v > best_auc:
                best_auc = auc_v
                best_st = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
        mlp.load_state_dict(best_st)
        mlp.eval()
        mlp_states[tag] = best_st

        def _mlp_score(xt: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                lg, _ = mlp(xt.to(dev))
                return lg.cpu().numpy()

        res_1b = evaluate_model_scores(
            tag,
            _mlp_score(X_all_std[idx_va]), yva_np,
            _mlp_score(X_all_std[idx_rte]),
            _mlp_score(X_all_std[idx_ste]), g_ste,
            _mlp_score(X_all_std[idx_ute]), g_ute,
            {k: (_mlp_score(ood_X[k]), ood_names[k]) for k in ood_groups},
            {deg: {sn: _mlp_score(rob_X[deg][sn]) for sn in dmap} for deg, dmap in rob_X.items()},
            is_logit=True,
        )
        report["experiments"].append(res_1b)
        print(f"  val={best_auc:.4f} | seen={res_1b['seen_mean_auc']:.4f} | UNSEEN={res_1b['unseen_mean_auc']:.4f} | "
              f"real_test_fpr={res_1b['real_test_fpr']:.4f} | hw_fpr={res_1b['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
              f"rob_jpeg75={res_1b['robustness']['jpeg75']['unseen_mean_auc']:.4f}", flush=True)

    # Free GPU memory before Exp 2
    del Xtr_g, ytr_g, Xva_g
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- Exp 2: Dual-Stream MoE-JEPA
    print(f"\n=== Exp 2: Dual-Stream MoE-JEPA (epochs={args.epochs_moe}) ===", flush=True)
    set_seed(SEED)
    # Build aligned aug tensor for idx_tr if present
    jepa_tr_aug = None
    if has_aug:
        # aug['clean_indices'] corresponds to idx_tr order in split_manifest
        idx_map = {int(ci): k for k, ci in enumerate(aug["clean_indices"].tolist())}
        aligned = [idx_map[int(ci)] for ci in idx_tr]
        jepa_tr_aug = (Xa[aligned] - feat_mean) / feat_std

    ds_tr = DualStreamDataset(
        [paths[i] for i in idx_tr], X_all_std[idx_tr], y_all[idx_tr], mode="train", jepa_aug=jepa_tr_aug
    )
    ds_va = DualStreamDataset([paths[i] for i in idx_va], X_all_std[idx_va], y_all[idx_va], mode="center")
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    moe = DualStreamMoEJEPA(jepa_dim=X_all_std.shape[1], emb_dim=256, n_experts=4, bn_dim=128).to(dev)
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_moe)

    def _run_moe_loader(dl: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        moe.eval()
        lf, lj, lh = [], [], []
        with torch.no_grad():
            for jx, rgb, _ in dl:
                jx = jx.to(dev, non_blocking=True)
                rgb = rgb.to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    l, l_j, l_h, _, _ = moe(jx, rgb)
                lf.append(l.float().cpu().numpy())
                lj.append(l_j.float().cpu().numpy())
                lh.append(l_h.float().cpu().numpy())
        return np.concatenate(lf), np.concatenate(lj), np.concatenate(lh)

    best_moe_auc, best_moe_state = -1.0, None
    for ep in range(1, args.epochs_moe + 1):
        t_ep = time.perf_counter()
        moe.train()
        tot_loss = 0.0
        n_steps = 0
        for jx, rgb, yb in dl_tr:
            jx = jx.to(dev, non_blocking=True)
            rgb = rgb.to(dev, non_blocking=True)
            yb = yb.float().to(dev, non_blocking=True)
            jx = jx + 0.04 * torch.randn_like(jx)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                l, l_j, l_h, zf, gates = moe(jx, rgb)
                loss_main = F.binary_cross_entropy_with_logits(l, yb)
                loss_aux = 0.25 * F.binary_cross_entropy_with_logits(l_j, yb) + 0.25 * F.binary_cross_entropy_with_logits(l_h, yb)
                g_mean = gates.float().mean(dim=0)
                loss_lb = ((g_mean - 1.0 / gates.shape[1]) ** 2).sum()
                loss = loss_main + loss_aux + 0.05 * loss_lb + 0.05 * sadl_inspired_reg(zf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(moe.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        sch.step()
        sv, sv_j, sv_h = _run_moe_loader(dl_va)
        auc_f = safe_auc(yva_np, sv)
        auc_j = safe_auc(yva_np, sv_j)
        auc_h = safe_auc(yva_np, sv_h)
        print(
            f"  ep {ep:2d}/{args.epochs_moe} ({time.perf_counter()-t_ep:.1f}s): loss={tot_loss/max(1,n_steps):.4f} | "
            f"val_fused={auc_f:.4f} (jepa={auc_j:.4f}, hf={auc_h:.4f})",
            flush=True,
        )
        if auc_f > best_moe_auc:
            best_moe_auc = auc_f
            best_moe_state = {k: v.detach().cpu().clone() for k, v in moe.state_dict().items()}

    moe.load_state_dict(best_moe_state)
    moe.eval()

    def _eval_subset(p_list: List[str], jx_t: torch.Tensor, mode: str = "center") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ds = DualStreamDataset(p_list, jx_t, np.zeros(len(p_list)), mode=mode)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True)
        return _run_moe_loader(dl)

    va_f, va_j, va_h = _run_moe_loader(dl_va)
    rte_f, rte_j, rte_h = _eval_subset([paths[i] for i in idx_rte], X_all_std[idx_rte])
    ste_f, ste_j, ste_h = _eval_subset([paths[i] for i in idx_ste], X_all_std[idx_ste])
    ute_f, ute_j, ute_h = _eval_subset([paths[i] for i in idx_ute], X_all_std[idx_ute])

    ood_f, ood_j, ood_h = {}, {}, {}
    for k in ood_groups:
        sf, sj, sh = _eval_subset(ood[k]["paths"], ood_X[k], mode="center")
        ood_f[k] = (sf, ood_names[k])
        ood_j[k] = (sj, ood_names[k])
        ood_h[k] = (sh, ood_names[k])

    rob_f, rob_j, rob_h = {}, {}, {}
    for deg, dmap in rob.items():
        rob_f[deg], rob_j[deg], rob_h[deg] = {}, {}, {}
        for sn, d in dmap.items():
            sf, sj, sh = _eval_subset(d["paths"], rob_X[deg][sn], mode=deg)
            rob_f[deg][sn] = sf
            rob_j[deg][sn] = sj
            rob_h[deg][sn] = sh

    res_2_fused = evaluate_model_scores(
        "Exp2_DualStream_MoE_JEPA_Fused",
        va_f, yva_np, rte_f, ste_f, g_ste, ute_f, g_ute, ood_f, rob_f, is_logit=True
    )
    res_2_jepa = evaluate_model_scores(
        "Exp2_Branch_JEPA_Only",
        va_j, yva_np, rte_j, ste_j, g_ste, ute_j, g_ute, ood_j, rob_j, is_logit=True
    )
    res_2_hf = evaluate_model_scores(
        "Exp2_Branch_HF_SRM_NPR_Only",
        va_h, yva_np, rte_h, ste_h, g_ste, ute_h, g_ute, ood_h, rob_h, is_logit=True
    )
    report["experiments"].extend([res_2_fused, res_2_jepa, res_2_hf])
    for rr in (res_2_fused, res_2_jepa, res_2_hf):
        print(f"  {rr['name']:32s}: seen={rr['seen_mean_auc']:.4f} | UNSEEN={rr['unseen_mean_auc']:.4f} | "
              f"real_test_fpr={rr['real_test_fpr']:.4f} | hw_fpr={rr['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
              f"rob_jpeg75={rr['robustness']['jpeg75']['unseen_mean_auc']:.4f}", flush=True)

    # Select winning trainable model strictly by unseen_mean_auc (tie-break by rob_jpeg75 & -hw_fpr)
    candidates = [
        ("Exp1a", res_1a, {"arch": "linear", "state_dict": best_lin_state}),
        ("Exp1b_sadl0.0", report["experiments"][3], {"arch": "mlp", "state_dict": mlp_states["Exp1b_BottleneckMLP_sadl0.0"]}),
        ("Exp1b_sadl0.1", report["experiments"][4], {"arch": "mlp", "state_dict": mlp_states["Exp1b_BottleneckMLP_sadl0.1"]}),
        ("Exp2_MoE_JEPA", res_2_fused, {"arch": "moe_jepa", "state_dict": best_moe_state}),
    ]
    win_key, win_res, win_pack = max(
        candidates,
        key=lambda c: (
            c[1]["unseen_mean_auc"],
            c[1]["robustness"]["jpeg75"]["unseen_mean_auc"],
            -c[1]["ood"]["handwriting_99"]["fpr_at_thr"],
        ),
    )

    # Save BOTH winning checkpoint AND DualStream checkpoint metadata so CLI works regardless
    ckpt = {
        "winner_key": win_key,
        "winner_arch": win_pack["arch"],
        "winner_name": win_res["name"],
        "state_dict": win_pack["state_dict"],
        "feat_mean": feat_mean.cpu(),
        "feat_std": feat_std.cpu(),
        "threshold": float(win_res["threshold"]),
        "disp_scale": float(win_res["disp_scale"]),
        "surprise_stats": {
            "mean": sm.cpu(),
            "std": ss.cpu(),
            "location": torch.from_numpy(lw_s.location_.astype(np.float32)),
            "precision": torch.from_numpy(lw_s.precision_.astype(np.float32)),
        },
        "metrics_summary": {
            "val_auc": win_res["val_auc"],
            "seen_mean_auc": win_res["seen_mean_auc"],
            "unseen_mean_auc": win_res["unseen_mean_auc"],
            "real_test_fpr": win_res["real_test_fpr"],
            "handwriting_99_fpr": win_res["ood"]["handwriting_99"]["fpr_at_thr"],
        },
    }
    torch.save(ckpt, BEST_CKPT_PATH)
    # Also save MoE dual-stream checkpoint separately for inspection/ablation
    torch.save({
        "arch": "moe_jepa",
        "state_dict": best_moe_state,
        "feat_mean": feat_mean.cpu(),
        "feat_std": feat_std.cpu(),
        "threshold": float(res_2_fused["threshold"]),
        "disp_scale": float(res_2_fused["disp_scale"]),
    }, HERE / "moe_jepa_dual.pt")

    report["winner"] = {
        "key": win_key,
        "name": win_res["name"],
        "arch": win_pack["arch"],
        "ckpt_path": str(BEST_CKPT_PATH),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWINNER: {win_res['name']} (UNSEEN AUC={win_res['unseen_mean_auc']:.4f})")
    print(f"Saved {BEST_CKPT_PATH} and {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
