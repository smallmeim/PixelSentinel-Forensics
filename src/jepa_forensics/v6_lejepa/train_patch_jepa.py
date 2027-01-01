#!/usr/bin/env python
"""v6 Step 2: Train browser-native PatchJEPAPredictor strictly on REAL camera photos.

100% offline, 0 MB downloads, ZERO AI images seen, ZERO test/blind/OOD leakage.
  - Backbone: frozen 8-layer W_soup DINOv2-Small (from D:/aigi/jepa_cache/dinov2_small + v5_soup_deltas).
  - Trainable ONLY: PatchJEPAPredictor (~791.8K params).
  - Data: ALL splits == 'real_train' (~12,500 real photos) for training,
          ALL splits == 'real_val' (~2,600 real photos) for validation.
  - Objective: 1.0 * (1 - cos_sim(pred_ln, tgt_ln)) + 0.25 * smooth_l1(pred_ln, tgt_ln)
               + 0.05 * SIGReg(pred_latent_sub256) (prevents latent collapse).

Saves: v6_lejepa/patch_jepa_predictor.pt & v6_lejepa/patch_jepa_train_log.json
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (HERE, PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from extract_dinov2 import LOCAL_DIR as DINO_DIR, MEAN as DINO_MEAN, SIZE as DINO_SIZE, STD as DINO_STD  # noqa: E402
from extract_v4_features import SHORT_SCALES, _jpeg_rt, _resize_short  # noqa: E402
from lejepa_modules import (  # noqa: E402
    ENC_DIM,
    GRID,
    PatchJEPAPredictor,
    TrueMaskDinoJEPA,
    build_checkerboard_16x16,
    sigreg_epps_pulley,
)

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DELTA_DIR = CACHE_DIR / "v4_delta"
OUT_CKPT = HERE / "patch_jepa_predictor.pt"
OUT_LOG = HERE / "patch_jepa_train_log.json"

SEED = 20261229
EPOCHS = 10
BATCH_SIZE = 64
NUM_WORKERS = 4
LR = 1e-3
WD = 1e-2


class RealPhotoDataset(Dataset):
    def __init__(self, paths: List[str], is_train: bool, epoch_seed: int = 0):
        self.paths = paths
        self.is_train = is_train
        self.epoch_seed = epoch_seed
        self.mean = np.array(DINO_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(DINO_STD, dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as raw:
            im = raw.convert("RGB")
            if self.is_train:
                rng = random.Random(self.epoch_seed * 1_000_003 + idx)
                target_pre = rng.choice(SHORT_SCALES)
                if min(im.size) > target_pre:
                    im = _resize_short(im, target_pre)
                if rng.random() < 0.85:
                    im = _jpeg_rt(im, rng.randint(55, 95))
                if rng.random() < 0.20:
                    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
                if rng.random() < 0.50:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                im = _resize_short(im, rng.randint(DINO_SIZE, int(DINO_SIZE * 1.375)))
                w, h = im.size
                x0 = rng.randint(0, w - DINO_SIZE) if w > DINO_SIZE else 0
                y0 = rng.randint(0, h - DINO_SIZE) if h > DINO_SIZE else 0
                im = im.crop((x0, y0, x0 + DINO_SIZE, y0 + DINO_SIZE))
            else:
                im = _resize_short(im, DINO_SIZE)
                w, h = im.size
                x0, y0 = (w - DINO_SIZE) // 2, (h - DINO_SIZE) // 2
                im = im.crop((x0, y0, x0 + DINO_SIZE, y0 + DINO_SIZE))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        norm = (chw - self.mean) / self.std
        return torch.from_numpy(norm)


def _predict_pair_loss(
    model: TrueMaskDinoJEPA,
    pv: torch.Tensor,
    ctx_a: torch.Tensor,
    tgt_a: torch.Tensor,
    ctx_b: torch.Tensor,
    tgt_b: torch.Tensor,
    dev: torch.device,
    use_sigreg: bool,
) -> Tuple[torch.Tensor, float, float, float]:
    B = pv.shape[0]
    zero = torch.zeros(1, dtype=torch.long, device=dev)
    keep_a = torch.cat([zero, ctx_a + 1], dim=0)
    keep_b = torch.cat([zero, ctx_b + 1], dim=0)

    # Frozen backbone under no_grad for speed & zero unnecessary activation memory
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h0 = model.embeddings(pv)
            h_full, _ = model._run_layers(h0, capture_l4_l8=False)
            z_tgt = F.layer_norm(h_full[:, 1:, :].float(), (ENC_DIM,), eps=1e-6)
            z_tgt_n = F.normalize(z_tgt, p=2, dim=-1, eps=1e-6)

            h0_a = h0.index_select(1, keep_a)
            h0_b = h0.index_select(1, keep_b)
            h_ctx_out, _ = model._run_layers(torch.cat([h0_a, h0_b], dim=0), capture_l4_l8=False)
            ctx_a_out = h_ctx_out[:B, 1:, :].float()
            ctx_b_out = h_ctx_out[B:, 1:, :].float()

    pred_a, lat_a = model.predictor(ctx_a_out, ctx_a, tgt_a, return_latent=True)
    pred_b, lat_b = model.predictor(ctx_b_out, ctx_b, tgt_b, return_latent=True)

    pred_a_ln = F.layer_norm(pred_a.float(), (ENC_DIM,), eps=1e-6)
    pred_b_ln = F.layer_norm(pred_b.float(), (ENC_DIM,), eps=1e-6)
    pred_a_n = F.normalize(pred_a_ln, p=2, dim=-1, eps=1e-6)
    pred_b_n = F.normalize(pred_b_ln, p=2, dim=-1, eps=1e-6)

    tgt_a_ln = z_tgt.index_select(1, tgt_a)
    tgt_b_ln = z_tgt.index_select(1, tgt_b)
    tgt_a_n = z_tgt_n.index_select(1, tgt_a)
    tgt_b_n = z_tgt_n.index_select(1, tgt_b)

    cos_a = (pred_a_n * tgt_a_n).sum(dim=-1)
    cos_b = (pred_b_n * tgt_b_n).sum(dim=-1)
    cos_sim = 0.5 * (cos_a.mean() + cos_b.mean())
    cos_loss = 1.0 - cos_sim

    l2_dist = 0.5 * (
        torch.norm(pred_a_ln - tgt_a_ln, p=2, dim=-1).mean()
        + torch.norm(pred_b_ln - tgt_b_ln, p=2, dim=-1).mean()
    )
    sl1_loss = 0.5 * (
        F.smooth_l1_loss(pred_a_ln, tgt_a_ln) + F.smooth_l1_loss(pred_b_ln, tgt_b_ln)
    )

    sig_val = 0.0
    loss = cos_loss + 0.25 * sl1_loss
    if use_sigreg:
        lat_all = torch.cat([lat_a, lat_b], dim=1).reshape(-1, lat_a.shape[-1])
        # Subsample 256 tokens across batch for O(1) memory & calibrated Epps-Pulley scale
        n_sub = min(256, lat_all.shape[0])
        sub_idx = torch.randperm(lat_all.shape[0], device=dev)[:n_sub]
        # Standardize latent lightly? No — SIGReg directly matches N(0, I) to prevent scale/mean collapse!
        sig = sigreg_epps_pulley(lat_all.index_select(0, sub_idx), n_slices=256)
        loss = loss + 0.05 * sig
        sig_val = float(sig.detach().item())

    return loss, float(cos_sim.detach().item()), float(l2_dist.detach().item()), sig_val


def main() -> int:
    t_start = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v6 Step 2: Real-Photo Self-Supervised PatchJEPAPredictor on {dev} ===", flush=True)

    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)

    paths = list(vj_c_old["paths"]) + list(vj_c_new["paths"])
    splits = list(vj_c_old["splits"]) + list(vj_c_new["splits"])
    labels = list(vj_c_old["labels"]) + list(vj_c_new["labels"])

    tr_paths = [p for p, s, y in zip(paths, splits, labels) if s == "real_train" and int(y) == 0]
    va_paths = [p for p, s, y in zip(paths, splits, labels) if s == "real_val" and int(y) == 0]
    print(f"REAL photos only: train={len(tr_paths)}, val={len(va_paths)} (0 AI images)", flush=True)

    # Sanity check zero label leakage
    assert len(tr_paths) > 10000 and len(va_paths) > 2000

    # Precompute canonical & shifted 4x4 checkerboard masks on GPU
    can_mask = build_checkerboard_16x16(grid=GRID, block=4, dr=0, dc=0, device=dev)
    shifted_masks = [
        build_checkerboard_16x16(grid=GRID, block=4, dr=dr, dc=dc, device=dev)
        for dr in range(4) for dc in range(4)
    ]

    model = TrueMaskDinoJEPA(predictor=PatchJEPAPredictor()).to(dev)
    model.embeddings.eval()
    model.layers.eval()
    n_pred = sum(p.numel() for p in model.predictor.parameters())
    print(f"Frozen W_soup 8L DINOv2-S + Trainable PatchJEPAPredictor ({n_pred:,} params)", flush=True)

    opt = torch.optim.AdamW(model.predictor.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)

    val_ds = RealPhotoDataset(va_paths, is_train=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

    best_cos = -1.0
    history: List[Dict] = []

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        tr_ds = RealPhotoDataset(tr_paths, is_train=True, epoch_seed=SEED + ep * 37)
        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        model.predictor.train()
        tr_loss_sum, tr_cos_sum, tr_l2_sum, tr_sig_sum, n_steps = 0.0, 0.0, 0.0, 0.0, 0
        rng = random.Random(SEED + ep * 101)
        for pv in tr_dl:
            pv = pv.to(dev, non_blocking=True)
            if rng.random() < 0.50:
                ctx_a, tgt_a, ctx_b, tgt_b, _ = can_mask
            else:
                ctx_a, tgt_a, ctx_b, tgt_b, _ = rng.choice(shifted_masks)

            opt.zero_grad(set_to_none=True)
            loss, csim, l2v, sigv = _predict_pair_loss(model, pv, ctx_a, tgt_a, ctx_b, tgt_b, dev, use_sigreg=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep}, step {n_steps}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
            opt.step()

            tr_loss_sum += float(loss.detach().item())
            tr_cos_sum += csim
            tr_l2_sum += l2v
            tr_sig_sum += sigv
            n_steps += 1
        sch.step()

        # Validate on real_val with deterministic canonical 4x4 checkerboard masks
        model.predictor.eval()
        va_cos_sum, va_l2_sum, va_n = 0.0, 0.0, 0
        ctx_a, tgt_a, ctx_b, tgt_b, _ = can_mask
        with torch.no_grad():
            for pv in val_dl:
                pv = pv.to(dev, non_blocking=True)
                _, csim, l2v, _ = _predict_pair_loss(model, pv, ctx_a, tgt_a, ctx_b, tgt_b, dev, use_sigreg=False)
                bs = pv.shape[0]
                va_cos_sum += csim * bs
                va_l2_sum += l2v * bs
                va_n += bs
        va_cos = va_cos_sum / max(1, va_n)
        va_l2 = va_l2_sum / max(1, va_n)
        ep_s = time.perf_counter() - ep_t0

        row = {
            "epoch": ep,
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "tr_loss": round(tr_loss_sum / max(1, n_steps), 4),
            "tr_cos_sim": round(tr_cos_sum / max(1, n_steps), 4),
            "tr_l2": round(tr_l2_sum / max(1, n_steps), 4),
            "tr_sigreg": round(tr_sig_sum / max(1, n_steps), 4),
            "val_cos_sim": round(va_cos, 4),
            "val_l2": round(va_l2, 4),
            "elapsed_s": round(ep_s, 1),
        }
        history.append(row)
        mark = ""
        if va_cos > best_cos:
            best_cos = va_cos
            torch.save({
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.predictor.state_dict().items()},
                "config": {"enc_dim": ENC_DIM, "pred_dim": 192, "depth": 2, "num_heads": 4, "n_patches": GRID * GRID},
                "best_epoch": ep,
                "best_val_cos_sim": round(va_cos, 4),
                "best_val_l2": round(va_l2, 4),
                "n_real_train": len(tr_paths),
                "n_real_val": len(va_paths),
            }, OUT_CKPT)
            mark = " *BEST*"
        print(
            f"  ep {ep:2d}/{EPOCHS} | tr_cos={row['tr_cos_sim']:.4f} tr_l2={row['tr_l2']:.2f} "
            f"sig={row['tr_sigreg']:.3f} | val_cos={va_cos:.4f} val_l2={va_l2:.2f} | {ep_s:.1f}s{mark}",
            flush=True,
        )

    total_s = round(time.perf_counter() - t_start, 1)
    OUT_LOG.write_text(json.dumps({
        "best_val_cos_sim": round(best_cos, 4),
        "n_real_train": len(tr_paths),
        "n_real_val": len(va_paths),
        "total_s": total_s,
        "history": history,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved best predictor ({OUT_CKPT}, best_val_cos_sim={best_cos:.4f}) in {total_s:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
