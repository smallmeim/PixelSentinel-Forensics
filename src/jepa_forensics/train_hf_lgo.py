#!/usr/bin/env python
"""Stream B (v2): Standalone High-Frequency SRM+NPR+Laplacian+Contrast 3-Fold LGO Ensemble.

Trains an independent ~1.3M-param forensic CNN on the EXACT same 3-Fold LGO split
as Stream A (V-JEPA 2), with SDXL & DALLE2 100% blind. Uses:
  - 30 fixed SRM luminance high-pass filters
  - 3-ch NPR 2x bilinear resampling residual
  - 3-ch 3x3 Laplacian high-pass residual
  - 4-stage ResNet with SE attention in stages 3-4
  - Mean + Std + PatchCraft-inspired rich-vs-poor energy contrast pooling
  - SADL-inspired bottleneck variance/decorrelation regularization

Saves D:/aigi/jepa_cache/stream_b_oof.pt.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_eval_jepa import _build_srm_kernels, sadl_inspired_reg, set_seed  # noqa: E402
from train_jepa_lgo import LGO_FOLDS, _auc_pair  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
OUT_PATH = CACHE_DIR / "stream_b_oof.pt"
SEED = 20261208


class SEBlock(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        mid = max(8, c // r)
        self.fc = nn.Sequential(
            nn.Linear(c, mid),
            nn.GELU(),
            nn.Linear(mid, c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class HFResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, use_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = SEBlock(c_out) if use_se else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class StandaloneHFNet(nn.Module):
    """SRM(30) + NPR(3) + Laplacian(3) -> ResNet+SE -> Mean/Std/Rich-Poor Contrast -> Logit."""

    def __init__(self, emb_dim: int = 256):
        super().__init__()
        self.register_buffer("srm_weight", _build_srm_kernels())  # (30, 1, 5, 5)
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        self.register_buffer("lap_weight", lap.view(1, 1, 3, 3).repeat(3, 1, 1, 1))  # (3, 1, 3, 3)

        self.in_bn = nn.BatchNorm2d(36)
        self.stem = nn.Sequential(
            nn.Conv2d(36, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.stage1 = HFResBlock(48, 48, stride=1, use_se=False)
        self.stage2 = HFResBlock(48, 96, stride=2, use_se=False)
        self.stage3 = HFResBlock(96, 160, stride=2, use_se=True)
        self.stage4 = HFResBlock(160, 256, stride=2, use_se=True)
        self.proj = nn.Sequential(
            nn.Linear(768, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, rgb_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        luma = 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]
        srm = torch.clamp(F.conv2d(luma, self.srm_weight, padding=2), -0.5, 0.5)
        down = F.interpolate(rgb_01, scale_factor=0.5, mode="bilinear", align_corners=False)
        up = F.interpolate(down, size=rgb_01.shape[-2:], mode="bilinear", align_corners=False)
        npr = torch.clamp(rgb_01 - up, -0.5, 0.5)
        lap = torch.clamp(F.conv2d(rgb_01, self.lap_weight, padding=1, groups=3), -0.5, 0.5)

        x = self.in_bn(torch.cat([srm, npr, lap], dim=1))
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))  # (B, 256, Hp, Wp)

        B, C, Hp, Wp = h.shape
        hf = h.reshape(B, C, Hp * Wp)
        mean = hf.mean(dim=-1)
        std = hf.std(dim=-1, unbiased=False)

        # PatchCraft-inspired rich-vs-poor spatial energy contrast
        energy = hf.float().pow(2).mean(dim=1)  # (B, N)
        k = max(1, (Hp * Wp) // 4)
        top_idx = torch.topk(energy, k=k, dim=1).indices.unsqueeze(1).expand(-1, C, -1)
        bot_idx = torch.topk(-energy, k=k, dim=1).indices.unsqueeze(1).expand(-1, C, -1)
        rich = torch.gather(hf, 2, top_idx).mean(dim=-1)
        poor = torch.gather(hf, 2, bot_idx).mean(dim=-1)
        contrast = rich - poor

        z = self.proj(torch.cat([mean, std, contrast], dim=1))
        logit = self.head(z).squeeze(-1)
        return logit, z


def _load_rgb_cv(path: str) -> np.ndarray:
    """Fast BGR->RGB load via OpenCV with PIL fallback for .webp/unicode paths."""
    if not path.lower().endswith(".webp"):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _resize_short_cv(rgb: np.ndarray, target: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h == target and w == target:
        return rgb
    scale = target / min(h, w)
    nw = max(target, int(round(w * scale)))
    nh = max(target, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)


def _pil_eval_crop(path: str, mode: str, size: int = 256) -> np.ndarray:
    """PIL eval preprocessing matching vjepa2_extractor.py bit-for-bit."""
    def _rs(im: Image.Image, t: int) -> Image.Image:
        w, h = im.size
        if w == t and h == t:
            return im
        s = t / min(w, h)
        return im.resize((max(t, int(round(w * s))), max(t, int(round(h * s)))), Image.BICUBIC)

    def _jpg(im: Image.Image, q: int) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    with Image.open(path) as im:
        im = im.convert("RGB")
        if mode == "jpeg75":
            im = _jpg(im, 75)
        elif mode == "resize512_jpeg80":
            if min(im.size) > 512:
                im = _rs(im, 512)
            im = _jpg(im, 80)
        im = _rs(im, size)
        w, h = im.size
        x0, y0 = (w - size) // 2, (h - size) // 2
        im = im.crop((x0, y0, x0 + size, y0 + size))
        return np.asarray(im, dtype=np.uint8)


class HFImageDataset(Dataset):
    def __init__(self, paths: List[str], labels: np.ndarray, mode: str = "center", size: int = 256):
        self.paths = paths
        self.labels = labels
        self.mode = mode
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        p = self.paths[idx]
        if self.mode == "train":
            rgb = _load_rgb_cv(p)
            if random.random() < 0.80:
                q = random.randint(55, 98)
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None:
                        rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
            if random.random() < 0.20:
                k = 3
                sigma = random.uniform(0.3, 0.9)
                rgb = cv2.GaussianBlur(rgb, (k, k), sigma)
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            rgb = _resize_short_cv(rgb, random.randint(self.size, int(self.size * 1.375)))
            h, w = rgb.shape[:2]
            x0 = random.randint(0, w - self.size) if w > self.size else 0
            y0 = random.randint(0, h - self.size) if h > self.size else 0
            rgb = rgb[y0 : y0 + self.size, x0 : x0 + self.size]
            arr = rgb.astype(np.float32) / 255.0
            if random.random() < 0.20:
                sigma = random.uniform(0.002, 0.012)
                arr = np.clip(arr + np.random.normal(0.0, sigma, arr.shape).astype(np.float32), 0.0, 1.0)
        else:
            arr = _pil_eval_crop(p, self.mode, self.size).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), float(self.labels[idx])


@torch.no_grad()
def predict_loader(model: nn.Module, dl: DataLoader, dev: torch.device) -> np.ndarray:
    model.eval()
    outs = []
    for rgb, _ in dl:
        rgb = rgb.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg, _ = model(rgb)
        outs.append(lg.float().cpu().numpy())
    return np.concatenate(outs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--lam-sadl", type=float, default=0.05)
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Stream B (StandaloneHFNet) 3-Fold LGO on {dev} | epochs={args.epochs}", flush=True)

    clean = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    rob = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    paths = clean["paths"]
    splits = np.array(clean["splits"])
    gens = np.array(clean["generators"])
    y_all = clean["labels"].numpy()

    idx_rtr = np.where(splits == "real_train")[0]
    idx_ftr = np.where(splits == "fake_seen_train")[0]
    idx_rva = np.where(splits == "real_val")[0]
    idx_fva = np.where(splits == "fake_seen_val")[0]
    idx_rte = np.where(splits == "real_test")[0]
    idx_ste = np.where(splits == "fake_seen_test")[0]
    idx_ute = np.where(splits == "fake_unseen_test")[0]

    # Build shared deterministic eval loaders
    def _eval_dl(p_list: List[str], mode: str = "center") -> DataLoader:
        ds = HFImageDataset(p_list, np.zeros(len(p_list)), mode=mode)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=min(4, args.num_workers), pin_memory=(dev.type == "cuda"))

    dl_rva = _eval_dl([paths[i] for i in idx_rva], "center")
    dl_fva = _eval_dl([paths[i] for i in idx_fva], "center")
    dl_rte = _eval_dl([paths[i] for i in idx_rte], "center")
    dl_ste = _eval_dl([paths[i] for i in idx_ste], "center")
    dl_ute = _eval_dl([paths[i] for i in idx_ute], "center")

    ood_keys = [k for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in ood]
    dl_ood = {k: _eval_dl(ood[k]["paths"], "center") for k in ood_keys}
    dl_rob = {
        deg: {sn: _eval_dl(d["paths"], deg) for sn, d in dmap.items()}
        for deg, dmap in rob.items()
    }

    fold_states, fold_stats, fold_val_aucs = [], [], []
    rva_z_list = []
    oof_fva_z = np.zeros(len(idx_fva), dtype=np.float64)
    rte_z_list, ste_z_list, ute_z_list = [], [], []
    ood_z_lists: Dict[str, List[np.ndarray]] = {k: [] for k in ood_keys}
    rob_z_lists: Dict[str, Dict[str, List[np.ndarray]]] = {deg: {sn: [] for sn in dmap} for deg, dmap in rob.items()}

    fva_gens = gens[idx_fva]

    for fi, held_gens in enumerate(LGO_FOLDS):
        print(f"\n=== Stream B Fold {fi}/2 | held-out val gens: {held_gens} ===", flush=True)
        set_seed(SEED + fi * 31)
        tr_f = idx_ftr[~np.isin(gens[idx_ftr], held_gens)]
        tr_idx = np.concatenate([idx_rtr, tr_f])
        tr_paths = [paths[i] for i in tr_idx]
        tr_y = np.concatenate([np.zeros(len(idx_rtr)), np.ones(len(tr_f))])

        va_f_mask = np.isin(fva_gens, held_gens)
        va_f_idx = idx_fva[va_f_mask]
        va_paths = [paths[i] for i in idx_rva] + [paths[i] for i in va_f_idx]
        va_y = np.concatenate([np.zeros(len(idx_rva)), np.ones(len(va_f_idx))])

        ds_tr = HFImageDataset(tr_paths, tr_y, mode="train")
        dl_tr = DataLoader(
            ds_tr, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=(dev.type == "cuda"),
            drop_last=True, persistent_workers=(args.num_workers > 0),
        )
        dl_va_fold = _eval_dl(va_paths, "center")

        model = StandaloneHFNet(emb_dim=256).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best_auc = -1.0
        best_state = None
        for ep in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            loss_sum, steps = 0.0, 0
            for rgb, yb in dl_tr:
                rgb = rgb.to(dev, non_blocking=True)
                yb = yb.float().to(dev, non_blocking=True)
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    lg, z = model(rgb)
                    loss = F.binary_cross_entropy_with_logits(lg, yb)
                    if args.lam_sadl > 0.0:
                        loss = loss + args.lam_sadl * sadl_inspired_reg(z)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                loss_sum += float(loss.item())
                steps += 1
            sch.step()
            sv = predict_loader(model, dl_va_fold, dev)
            auc_v = float(roc_auc_score(va_y, sv))
            print(f"  fold {fi} ep {ep:2d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s): "
                  f"loss={loss_sum/max(1,steps):.4f} | lgo_val_auc={auc_v:.4f}", flush=True)
            if auc_v > best_auc:
                best_auc = auc_v
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        fold_states.append(best_state)
        fold_val_aucs.append(best_auc)
        model.load_state_dict(best_state)
        model.eval()

        # Standardize fold logits strictly by fold's real_val mean & std
        rva_raw = predict_loader(model, dl_rva, dev)
        r_mu = float(np.mean(rva_raw))
        r_sd = max(float(np.std(rva_raw)), 1e-6)
        fold_stats.append((r_mu, r_sd))

        rva_z_list.append((rva_raw - r_mu) / r_sd)
        fva_all_raw = predict_loader(model, dl_fva, dev)
        oof_fva_z[va_f_mask] = (fva_all_raw[va_f_mask] - r_mu) / r_sd

        rte_z_list.append((predict_loader(model, dl_rte, dev) - r_mu) / r_sd)
        ste_z_list.append((predict_loader(model, dl_ste, dev) - r_mu) / r_sd)
        ute_z_list.append((predict_loader(model, dl_ute, dev) - r_mu) / r_sd)

        for k in ood_keys:
            ood_z_lists[k].append((predict_loader(model, dl_ood[k], dev) - r_mu) / r_sd)
        for deg, dmap in dl_rob.items():
            for sn, dl_r in dmap.items():
                rob_z_lists[deg][sn].append((predict_loader(model, dl_r, dev) - r_mu) / r_sd)

        # Clear persistent workers between folds
        del dl_tr, ds_tr

    oof_rva_z = np.mean(rva_z_list, axis=0)
    oof_unseen_auc = _auc_pair(oof_fva_z, oof_rva_z)

    rte_z = np.mean(rte_z_list, axis=0)
    ste_z = np.mean(ste_z_list, axis=0)
    ute_z = np.mean(ute_z_list, axis=0)
    ood_z = {k: np.mean(v, axis=0) for k, v in ood_z_lists.items()}
    rob_z = {deg: {sn: np.mean(v, axis=0) for sn, v in dmap.items()} for deg, dmap in rob_z_lists.items()}

    g_ute = gens[idx_ute]
    auc_sdxl = _auc_pair(ute_z[g_ute == "SDXL"], rte_z)
    auc_dalle2 = _auc_pair(ute_z[g_ute == "DALLE2"], rte_z)
    jpg75_sd = _auc_pair(rob_z["jpeg75"]["SDXL"], rob_z["jpeg75"]["real_test"])
    jpg75_dl = _auc_pair(rob_z["jpeg75"]["DALLE2"], rob_z["jpeg75"]["real_test"])
    thr_diag = float(np.quantile(oof_rva_z, 0.95))

    pack = {
        "config": {"arch": "StandaloneHFNet", "emb_dim": 256, "lam_sadl": args.lam_sadl, "epochs": args.epochs},
        "lgo_folds": LGO_FOLDS,
        "fold_states": fold_states,
        "fold_real_val_stats": fold_stats,
        "fold_val_aucs": [round(x, 4) for x in fold_val_aucs],
        "oof_unseen_auc": round(oof_unseen_auc, 4),
        "oof_real_val_z": oof_rva_z.astype(np.float32),
        "oof_fake_seen_val_z": oof_fva_z.astype(np.float32),
        "real_test_z": rte_z.astype(np.float32),
        "fake_seen_test_z": ste_z.astype(np.float32),
        "fake_unseen_test_z": ute_z.astype(np.float32),
        "ood_z": {k: v.astype(np.float32) for k, v in ood_z.items()},
        "rob_z": {deg: {sn: v.astype(np.float32) for sn, v in dmap.items()} for deg, dmap in rob_z.items()},
    }
    torch.save(pack, OUT_PATH)

    print(
        f"\nStream B DONE in {time.perf_counter()-t_all:.1f}s | OOF15={oof_unseen_auc:.4f} | "
        f"blind SDXL={auc_sdxl:.4f}, DALLE2={auc_dalle2:.4f}, UNSEEN={0.5*(auc_sdxl+auc_dalle2):.4f} | "
        f"jpg75(SDXL/DALLE2)=({jpg75_sd:.4f}/{jpg75_dl:.4f}) | "
        f"hw_fpr={float(np.mean(ood_z['handwriting_99']>=thr_diag)):.3f} | "
        f"joy_tpr={float(np.mean(ood_z['joycn_modern_ai']>=thr_diag)):.3f}"
    )
    print(f"Saved {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
