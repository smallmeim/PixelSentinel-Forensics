#!/usr/bin/env python
"""v5 Step 1: 3-Fold LGO-17 LP-FT LoRA fine-tuning of truncated 8-layer DINOv2-Small (L4_L8).

Zero network downloads (100% offline).
  - Backbone: local D:/aigi/jepa_cache/dinov2_small, truncated to first 8 layers (extract L4+L8 = 2304-d).
  - LoRA: zero-dependency LoRALinear (r=8, alpha=16, dropout=0.10) injected ONLY into
    attention.{q_proj, v_proj, o_proj} of layers 2..7 (layers 3..8, ~110.6K trainable params).
    Embeddings and layers 0..1 remain strictly frozen.
  - Teacher targets: fold-aligned V-JEPA 2 v4 teacher (avg of clean + aug standardized z, clamped [-6, 10]).
  - LP-FT:
      Stage 1: Warm up BottleneckMLP(2304, 384, 192) on cached frozen DINOv2 L4_L8 features (20 ep).
      Stage 2: End-to-end LoRA + Head fine-tune (4 ep, bf16 autocast, online scale+JPEG-matched aug),
               recording Epoch 0 baseline and early-stopping strictly on each fold's held-out LGO val AUC.

Saves resumable checkpoints: v5_lora/fold_{0,1,2}_lora.pt
"""

from __future__ import annotations

import io
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP, sadl_inspired_reg, set_seed  # noqa: E402
from train_jepa_lgo import apply_norm as vj_apply_norm, select_features as vj_select_features  # noqa: E402
from train_distill_v3 import dino_block_l2, dino_select  # noqa: E402
from train_v4_pipeline import LGO_FOLDS_17, _infer_mlp, _train_fold_mlp  # noqa: E402
from extract_dinov2 import LOCAL_DIR as DINO_DIR, MEAN as DINO_MEAN, SIZE as DINO_SIZE, STD as DINO_STD  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DINO_OLD = CACHE_DIR / "dinov2_cache"
DELTA_DIR = CACHE_DIR / "v4_delta"
TEACHER_PATH = V4_DIR / "best_jepa_v4_teacher.pt"

SEED = 20261229
N_LAYERS = 8
EXTRACT_LAYERS = (4, 8)
IN_DIM = 2304
LORA_LAYERS = (2, 3, 4, 5, 6, 7)
LORA_PROJS = ("q_proj", "v_proj", "o_proj")
LORA_R = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.10
SHORT_SCALES = (256, 384, 512, 768, 1024)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = self.drop(x)
        delta = F.linear(F.linear(dx, self.lora_A.to(dx.dtype)), self.lora_B.to(dx.dtype))
        return out + delta * self.scale

    @torch.no_grad()
    def get_delta(self) -> torch.Tensor:
        return ((self.lora_B.float() @ self.lora_A.float()) * self.scale).detach().cpu().clone()


class TruncatedDinoLoRA(nn.Module):
    """8-layer DINOv2-Small (L4+L8 mean+std+cls = 2304-d) with LoRA on layers 2..7."""

    def __init__(self, dino_dir: Path = DINO_DIR):
        super().__init__()
        full = Dinov2Model.from_pretrained(str(dino_dir), dtype=torch.float32, local_files_only=True)
        self.embeddings = full.embeddings
        self.layers = nn.ModuleList(list(full.encoder.layer[:N_LAYERS]))
        for p in self.parameters():
            p.requires_grad = False
        self.lora_modules: Dict[str, LoRALinear] = {}
        for li in LORA_LAYERS:
            attn = self.layers[li].attention
            for pname in LORA_PROJS:
                base = getattr(attn, pname)
                wrapped = LoRALinear(base, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
                setattr(attn, pname, wrapped)
                self.lora_modules[f"layer.{li}.attention.{pname}"] = wrapped

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.embeddings(pixel_values)
        parts: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers, start=1):
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            if idx in EXTRACT_LAYERS:
                hf = h.float()
                patch = hf[:, 1:, :]
                cls = hf[:, 0, :]
                parts.extend([patch.mean(dim=1), patch.std(dim=1, unbiased=False), cls])
        return torch.cat(parts, dim=1)

    def get_lora_deltas(self) -> Dict[str, torch.Tensor]:
        return {k: m.get_delta() for k, m in self.lora_modules.items()}

    def lora_parameters(self) -> List[nn.Parameter]:
        ps = []
        for m in self.lora_modules.values():
            ps.extend([m.lora_A, m.lora_B])
        return ps


def _resize_short(im: Image.Image, target: int) -> Image.Image:
    w, h = im.size
    if w == target and h == target:
        return im
    s = target / min(w, h)
    return im.resize((max(target, int(round(w * s))), max(target, int(round(h * s)))), Image.BICUBIC)


def _jpeg_rt(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class ImageLoRADataset(Dataset):
    def __init__(self, paths: List[str], labels: np.ndarray, z_teach: np.ndarray | None, is_train: bool, epoch_seed: int = 0):
        self.paths = paths
        self.labels = labels.astype(np.float32)
        self.z_teach = z_teach.astype(np.float32) if z_teach is not None else None
        self.is_train = is_train
        self.epoch_seed = epoch_seed
        self.mean = np.array(DINO_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(DINO_STD, dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            if self.is_train:
                rng = random.Random(self.epoch_seed + idx * 7919)
                if rng.random() < 0.75:
                    tpre = rng.choice(SHORT_SCALES)
                    if min(im.size) > tpre:
                        im = _resize_short(im, tpre)
                    im = _jpeg_rt(im, rng.randint(55, 95))
                if rng.random() < 0.20:
                    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
                if rng.random() < 0.50:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                im = _resize_short(im, rng.randint(DINO_SIZE, 308))
                w, h = im.size
                x0 = rng.randint(0, w - DINO_SIZE) if w > DINO_SIZE else 0
                y0 = rng.randint(0, h - DINO_SIZE) if h > DINO_SIZE else 0
                im = im.crop((x0, y0, x0 + DINO_SIZE, y0 + DINO_SIZE))
            else:
                im = _resize_short(im, DINO_SIZE)
                w, h = im.size
                im = im.crop(((w - DINO_SIZE) // 2, (h - DINO_SIZE) // 2, (w - DINO_SIZE) // 2 + DINO_SIZE, (h - DINO_SIZE) // 2 + DINO_SIZE))
            arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
        arr = (arr - self.mean) / self.std
        x = torch.from_numpy(arr.copy())
        y = self.labels[idx]
        zt = self.z_teach[idx] if self.z_teach is not None else 0.0
        return x, y, zt


@torch.no_grad()
def _eval_fold(backbone: TruncatedDinoLoRA, head: BottleneckMLP, mu: torch.Tensor, sd: torch.Tensor, dl: DataLoader, dev: torch.device) -> float:
    backbone.eval()
    head.eval()
    preds, ys = [], []
    for x, y, _ in dl:
        x = x.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            rf = backbone(x)
        xf = dino_block_l2(rf.float(), mu, sd)
        lg, _ = head(xf)
        preds.append(lg.float().cpu().numpy())
        ys.append(y.numpy())
    y_all = np.concatenate(ys)
    p_all = np.concatenate(preds)
    if not np.isfinite(p_all).all():
        raise RuntimeError("Non-finite validation logits!")
    return float(roc_auc_score(y_all, p_all))


def main() -> int:
    t_all = time.perf_counter()
    HERE.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v5 Step 1: 3-Fold LGO-17 LP-FT LoRA (8-layer L4_L8) on {dev} ===", flush=True)

    # Load V-JEPA 2 v4 teacher + features to build exact fold-aligned clean+aug targets by path
    tck = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)
    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_a_old = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)
    vj_a_new = torch.load(DELTA_DIR / "vjepa2_v4_train_aug.pt", map_location="cpu", weights_only=False)

    paths_c = list(vj_c_old["paths"]) + list(vj_c_new["paths"])
    splits_c = np.array(list(vj_c_old["splits"]) + list(vj_c_new["splits"]))
    gens_c = np.array(list(vj_c_old["generators"]) + list(vj_c_new["generators"]))
    labels_c = np.array([int(x) for x in vj_c_old["labels"]] + [int(x) for x in vj_c_new["labels"]], dtype=np.int64)

    old_aug_paths = [vj_c_old["paths"][int(i)] for i in vj_a_old["clean_indices"]]
    paths_a = old_aug_paths + list(vj_a_new["paths"])
    splits_a = np.array(list(vj_a_old["splits"]) + list(vj_a_new["splits"]))
    gens_a = np.array(list(vj_a_old["generators"]) + list(vj_a_new["generators"]))

    X_vj_c = torch.cat([
        vj_select_features(vj_c_old["feats"], vj_c_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_c_new["feats"], vj_c_new["surprise"], "L8_L16_surp"),
    ], dim=0)
    X_vj_a = torch.cat([
        vj_select_features(vj_a_old["feats"], vj_a_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_a_new["feats"], vj_a_new["surprise"], "L8_L16_surp"),
    ], dim=0)

    tz_clean, tz_aug = [], []
    for fi in range(3):
        st = tck["fold_states"][fi]
        mu_t = tck["fold_mus"][fi]
        sd_t = tck["fold_sds"][fi]
        rmu, rsd = tck["fold_real_val_stats"][fi]
        zc = (_infer_mlp(st, vj_apply_norm(X_vj_c, mu_t, sd_t, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
        za = (_infer_mlp(st, vj_apply_norm(X_vj_a, mu_t, sd_t, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
        tz_clean.append(zc.astype(np.float32))
        tz_aug.append(za.astype(np.float32))
    del X_vj_c, X_vj_a, vj_c_old, vj_a_old, vj_c_new, vj_a_new

    # Load frozen DINOv2 L4_L8 cached features for Stage 1 head warm-up
    dn_c_old = torch.load(DINO_OLD / "genimage_clean.pt", map_location="cpu", weights_only=False)
    dn_a_old = torch.load(DINO_OLD / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    dn_c_new = torch.load(DELTA_DIR / "dino_v4_clean.pt", map_location="cpu", weights_only=False)
    dn_a_new = torch.load(DELTA_DIR / "dino_v4_train_aug.pt", map_location="cpu", weights_only=False)
    X_dn_c = dino_select(torch.cat([dn_c_old["feats"], dn_c_new["feats"]], dim=0), "L4_L8")
    X_dn_a = dino_select(torch.cat([dn_a_old["feats"], dn_a_new["feats"]], dim=0), "L4_L8")
    del dn_c_old, dn_a_old, dn_c_new, dn_a_new

    idx_rtr = np.where(splits_c == "real_train")[0]
    idx_ftr = np.where(splits_c == "fake_seen_train")[0]
    idx_rva = np.where(splits_c == "real_val")[0]
    idx_fva = np.where(splits_c == "fake_seen_val")[0]
    aug_rtr = np.where(splits_a == "real_train")[0]
    aug_ftr = np.where(splits_a == "fake_seen_train")[0]

    # Map path -> aug index for fast avg(clean, aug) teacher target lookup
    path_to_aug_idx = {p: i for i, p in enumerate(paths_a)}

    epochs_ft = 4
    batch_size = 64
    for fi, held in enumerate(LGO_FOLDS_17):
        out_p = HERE / f"fold_{fi}_lora.pt"
        if out_p.exists():
            ck = torch.load(out_p, map_location="cpu", weights_only=False)
            print(f"SKIP completed Fold {fi}: epoch0={ck['epoch0_val_auc']:.4f} -> best={ck['best_val_auc']:.4f} (ep {ck['best_epoch']})", flush=True)
            continue

        t_f = time.perf_counter()
        print(f"\n========== Fold {fi} | held_out={held} ==========", flush=True)
        tr_fc = idx_ftr[~np.isin(gens_c[idx_ftr], held)]
        tr_fa = aug_ftr[~np.isin(gens_a[aug_ftr], held)]
        va_fi = idx_fva[np.isin(gens_c[idx_fva], held)]

        # Stage 1: LP Warm-up BottleneckMLP(2304, 384, 192) on frozen cached DINOv2 L4_L8
        X_lp_tr = torch.cat([X_dn_c[idx_rtr], X_dn_a[aug_rtr], X_dn_c[tr_fc], X_dn_a[tr_fa]], dim=0)
        y_lp_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
        zt_lp_tr = np.r_[tz_clean[fi][idx_rtr], tz_aug[fi][aug_rtr], tz_clean[fi][tr_fc], tz_aug[fi][tr_fa]]
        X_lp_va = torch.cat([X_dn_c[idx_rva], X_dn_c[va_fi]], dim=0)
        y_lp_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_fi))]

        mu_f = X_lp_tr.mean(dim=0)
        sd_f = X_lp_tr.std(dim=0, unbiased=False).clamp_min(1e-6)
        head_state_lp, lp_auc = _train_fold_mlp(
            dino_block_l2(X_lp_tr, mu_f, sd_f), y_lp_tr, zt_lp_tr,
            dino_block_l2(X_lp_va, mu_f, sd_f), y_lp_va,
            w_bce=1.0, w_kd=0.5, lam_sadl=0.1, dev=dev, epochs=20, batch_size=256, seed=SEED + fi * 17,
        )
        print(f"  Stage 1 LP warm-up done: frozen val_auc={lp_auc:.4f}", flush=True)

        # Stage 2: Build LoRA backbone + warmed head
        set_seed(SEED + 500 + fi * 31)
        backbone = TruncatedDinoLoRA(DINO_DIR).to(dev)
        head = BottleneckMLP(in_dim=IN_DIM, hidden=384, bn_dim=192, dropout=0.35).to(dev)
        head.load_state_dict(head_state_lp)
        n_lora_p = sum(p.numel() for p in backbone.lora_parameters())
        print(f"  Injected LoRA (r={LORA_R}, alpha={LORA_ALPHA}) on layers {LORA_LAYERS} ({n_lora_p:,} trainable backbone params)", flush=True)

        mu_dev = mu_f.to(dev)
        sd_dev = sd_f.to(dev)

        # Build Stage 2 train & val lists
        tr_indices = np.concatenate([idx_rtr, tr_fc])
        tr_paths = [paths_c[i] for i in tr_indices]
        tr_labels = labels_c[tr_indices].astype(np.float32)
        tr_zt = []
        for i in tr_indices:
            zc = float(tz_clean[fi][i])
            ai = path_to_aug_idx.get(paths_c[i])
            za = float(tz_aug[fi][ai]) if ai is not None else zc
            tr_zt.append(max(-6.0, min(10.0, 0.5 * (zc + za))))
        tr_zt_arr = np.asarray(tr_zt, dtype=np.float32)

        va_indices = np.concatenate([idx_rva, va_fi])
        va_paths = [paths_c[i] for i in va_indices]
        va_labels = labels_c[va_indices].astype(np.float32)
        va_ds = ImageLoRADataset(va_paths, va_labels, None, is_train=False)
        va_dl = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

        # Evaluate Epoch 0 baseline strictly BEFORE any gradient update
        ep0_auc = _eval_fold(backbone, head, mu_dev, sd_dev, va_dl, dev)
        best_auc = ep0_auc
        best_ep = 0
        best_deltas = backbone.get_lora_deltas()
        best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        print(f"  Epoch 0 (LP baseline, lora_B=0): val_auc={ep0_auc:.4f}", flush=True)

        steps_per_ep = math.ceil(len(tr_paths) / batch_size)
        total_steps = steps_per_ep * epochs_ft
        warmup_steps = max(1, int(0.05 * total_steps))
        opt = torch.optim.AdamW([
            {"params": backbone.lora_parameters(), "lr": 1e-4, "weight_decay": 0.05},
            {"params": head.parameters(), "lr": 2e-4, "weight_decay": 0.02},
        ])

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        gstep = 0
        for ep in range(1, epochs_ft + 1):
            te = time.perf_counter()
            tr_ds = ImageLoRADataset(tr_paths, tr_labels, tr_zt_arr, is_train=True, epoch_seed=SEED + fi * 10000 + ep * 97)
            tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
            backbone.train()
            head.train()
            # Keep frozen embeddings & layers 0..1 strictly in eval mode
            backbone.embeddings.eval()
            for li in range(LORA_LAYERS[0]):
                backbone.layers[li].eval()

            loss_sum, nb = 0.0, 0
            for x, y, zt in tr_dl:
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                zt = zt.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    rf = backbone(x)
                xf = dino_block_l2(rf.float(), mu_dev, sd_dev)
                logit, z = head(xf)
                loss = (
                    1.0 * F.binary_cross_entropy_with_logits(logit, y)
                    + 0.5 * F.smooth_l1_loss(logit, zt)
                    + 0.1 * sadl_inspired_reg(z)
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at fold={fi} ep={ep} step={gstep}: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(backbone.lora_parameters() + list(head.parameters()), 1.0)
                opt.step()
                sch.step()
                gstep += 1
                loss_sum += float(loss.item())
                nb += 1

            va_auc = _eval_fold(backbone, head, mu_dev, sd_dev, va_dl, dev)
            mark = ""
            if va_auc > best_auc:
                best_auc = va_auc
                best_ep = ep
                best_deltas = backbone.get_lora_deltas()
                best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                mark = " *BEST*"
            print(f"  Epoch {ep}/{epochs_ft} | loss={loss_sum/max(nb,1):.4f} | val_auc={va_auc:.4f}{mark} | {time.perf_counter()-te:.1f}s", flush=True)

        del va_dl, backbone, head, opt, sch
        torch.cuda.empty_cache()

        torch.save({
            "fold": fi,
            "held_out": held,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_layers": LORA_LAYERS,
            "lora_projs": LORA_PROJS,
            "lora_deltas": best_deltas,
            "head_state": best_head,
            "mu": mu_f.cpu(),
            "sd": sd_f.cpu(),
            "lp_warmup_val_auc": round(lp_auc, 4),
            "epoch0_val_auc": round(ep0_auc, 4),
            "best_val_auc": round(best_auc, 4),
            "best_epoch": best_ep,
            "elapsed_s": round(time.perf_counter() - t_f, 1),
        }, out_p)
        print(f"  Saved {out_p} | {ep0_auc:.4f} -> {best_auc:.4f} (best ep {best_ep}) in {time.perf_counter()-t_f:.1f}s", flush=True)

    print(f"\nAll 3 LP-FT LoRA folds complete in {time.perf_counter()-t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
