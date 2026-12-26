#!/usr/bin/env python
"""Stream A (v2): V-JEPA 2 layer-selected SADL-regularized 3-Fold LGO Ensemble.

Uses a strict 3-Fold Leave-Generator-Group-Out (LGO) split across the 15 seen
generators (SDXL & DALLE2 remain 100% blind). Early stopping, hyperparameter
selection, and fold calibration optimize TRUE internal unseen-generator AUC.

Saves D:/aigi/jepa_cache/stream_a_oof.pt.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_eval_jepa import BottleneckMLP, sadl_inspired_reg, set_seed  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
OUT_PATH = CACHE_DIR / "stream_a_oof.pt"
SEED = 20261208

# Strict balanced 3-fold LGO partition of the 15 seen generators (SDXL & DALLE2 100% blind)
LGO_FOLDS: List[List[str]] = [
    ["ADM", "Midjourney", "BigGAN", "StyleGAN", "VQDM"],
    ["GLIDE", "SD14", "CycleGAN", "StyleGAN2", "WhichFaceIsReal"],
    ["SD15", "Wukong", "GauGAN", "ProGAN", "StarGAN"],
]

GRID: List[Tuple[str, str, float]] = [
    ("L8_L16", "block_l2", 0.0),
    ("L8_L16", "block_l2", 0.1),
    ("L8_L16", "block_l2", 0.3),
    ("L8_L16", "block_l2", 0.5),
    ("L8_L16_surp", "block_l2", 0.1),
    ("L8_L16_surp", "block_l2", 0.3),
    ("L8_L16_surp", "zscore", 0.3),
    ("All_6158", "block_l2", 0.3),
]


def get_block_slices(feat_mode: str) -> List[Tuple[int, int]]:
    if feat_mode == "L8_L16":
        return [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]
    if feat_mode == "L8_L16_surp":
        return [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096), (4096, 4110)]
    if feat_mode == "All_6158":
        return [
            (0, 1024), (1024, 2048),
            (2048, 3072), (3072, 4096),
            (4096, 5120), (5120, 6144),
            (6144, 6158),
        ]
    raise ValueError(f"Unknown feat_mode: {feat_mode}")


def select_features(feats: torch.Tensor, surprise: torch.Tensor, feat_mode: str) -> torch.Tensor:
    f = feats.float()
    if feat_mode == "L8_L16":
        return f[:, :4096]
    if feat_mode == "L8_L16_surp":
        return torch.cat([f[:, :4096], surprise.float()], dim=1)
    if feat_mode == "All_6158":
        return torch.cat([f, surprise.float()], dim=1)
    raise ValueError(f"Unknown feat_mode: {feat_mode}")


def apply_norm(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    feat_mode: str,
    norm_mode: str,
) -> torch.Tensor:
    z = (x - mean) / std
    if norm_mode == "zscore":
        return z
    if norm_mode == "block_l2":
        parts = []
        for a, b in get_block_slices(feat_mode):
            parts.append(F.normalize(z[:, a:b], p=2, dim=1, eps=1e-6))
        return torch.cat(parts, dim=1)
    raise ValueError(f"Unknown norm_mode: {norm_mode}")


def _auc_pair(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(roc_auc_score(
        np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]),
        np.concatenate([pos, neg]),
    ))


def train_fold(
    X_tr_raw: torch.Tensor,
    y_tr: np.ndarray,
    X_va_raw: torch.Tensor,
    y_va: np.ndarray,
    feat_mode: str,
    norm_mode: str,
    lam_sadl: float,
    dev: torch.device,
    epochs: int = 25,
    batch_size: int = 256,
    seed: int = SEED,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float]:
    set_seed(seed)
    mu = X_tr_raw.mean(dim=0)
    sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
    X_tr = apply_norm(X_tr_raw, mu, sd, feat_mode, norm_mode).to(dev)
    X_va = apply_norm(X_va_raw, mu, sd, feat_mode, norm_mode).to(dev)
    y_tr_g = torch.from_numpy(y_tr).float().to(dev)

    noise_std = 0.02 if norm_mode == "block_l2" else 0.05
    model = BottleneckMLP(in_dim=X_tr.shape[1], hidden=512, bn_dim=256, dropout=0.35).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=dev)
        for b0 in range(0, len(X_tr), batch_size):
            bi = perm[b0 : b0 + batch_size]
            xb = X_tr[bi] + noise_std * torch.randn_like(X_tr[bi])
            yb = y_tr_g[bi]
            opt.zero_grad()
            logit, z = model(xb)
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            if lam_sadl > 0.0:
                loss = loss + lam_sadl * sadl_inspired_reg(z)
            loss.backward()
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            sv, _ = model(X_va)
            auc_v = float(roc_auc_score(y_va, sv.cpu().numpy()))
        if auc_v > best_auc:
            best_auc = auc_v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    return best_state, mu.cpu(), sd.cpu(), best_auc


@torch.no_grad()
def infer_fold(
    state: Dict[str, torch.Tensor],
    mu: torch.Tensor,
    sd: torch.Tensor,
    X_raw: torch.Tensor,
    feat_mode: str,
    norm_mode: str,
    dev: torch.device,
) -> np.ndarray:
    model = BottleneckMLP(in_dim=X_raw.shape[1], hidden=512, bn_dim=256, dropout=0.35).to(dev)
    model.load_state_dict(state)
    model.eval()
    Xn = apply_norm(X_raw, mu, sd, feat_mode, norm_mode)
    outs = []
    for i in range(0, len(Xn), 1024):
        lg, _ = model(Xn[i : i + 1024].to(dev))
        outs.append(lg.cpu().numpy())
    return np.concatenate(outs)


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stream A (V-JEPA 2) 3-Fold LGO ablation on {dev}", flush=True)

    clean = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    aug = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    rob = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    splits = np.array(clean["splits"])
    gens = np.array(clean["generators"])
    y_all = clean["labels"].numpy()

    aug_gens = np.array(aug["generators"])
    aug_splits = np.array(aug["splits"])

    idx_rtr = np.where(splits == "real_train")[0]
    idx_ftr = np.where(splits == "fake_seen_train")[0]
    idx_rva = np.where(splits == "real_val")[0]
    idx_fva = np.where(splits == "fake_seen_val")[0]
    idx_rte = np.where(splits == "real_test")[0]
    idx_ste = np.where(splits == "fake_seen_test")[0]
    idx_ute = np.where(splits == "fake_unseen_test")[0]

    aug_rtr = np.where(aug_splits == "real_train")[0]
    aug_ftr = np.where(aug_splits == "fake_seen_train")[0]

    gen_to_fold = {g: fi for fi, glist in enumerate(LGO_FOLDS) for g in glist}
    assert len(gen_to_fold) == 15

    # Map clean/aug feature subsets lazily per feat_mode
    ablation_rows: List[Dict[str, Any]] = []
    best_oof_auc = -1.0
    best_pack: Dict[str, Any] = {}

    print(f"\n{'Config':34s} | {'OOF15':>6s} | {'SDXL':>6s} | {'DALLE2':>6s} | {'UNSEEN':>6s} | {'jpg75':>6s} | {'hwFPR':>6s} | {'hrFPR':>6s} | {'rtFPR':>6s}")
    print("-" * 108)

    for feat_mode, norm_mode, lam_sadl in GRID:
        X_all = select_features(clean["feats"], clean["surprise"], feat_mode)
        X_aug = select_features(aug["feats"], aug["surprise"], feat_mode)

        fold_states, fold_mus, fold_sds, fold_stats = [], [], [], []
        fold_val_aucs = []
        rva_z_list = []
        oof_fva_z = np.zeros(len(idx_fva), dtype=np.float64)

        rte_z_list, ste_z_list, ute_z_list = [], [], []
        ood_z_lists: Dict[str, List[np.ndarray]] = {k: [] for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in ood}
        rob_z_lists: Dict[str, Dict[str, List[np.ndarray]]] = {deg: {sn: [] for sn in dmap} for deg, dmap in rob.items()}

        for fi, held_gens in enumerate(LGO_FOLDS):
            held_set = set(held_gens)
            # Training: real_train + 10 fold-train generators (clean + aug)
            tr_f_c = idx_ftr[~np.isin(gens[idx_ftr], held_gens)]
            tr_f_a = aug_ftr[~np.isin(aug_gens[aug_ftr], held_gens)]
            X_tr_raw = torch.cat([X_all[idx_rtr], X_aug[aug_rtr], X_all[tr_f_c], X_aug[tr_f_a]], dim=0)
            y_tr_f = np.concatenate([
                np.zeros(len(idx_rtr) + len(aug_rtr), dtype=np.float32),
                np.ones(len(tr_f_c) + len(tr_f_a), dtype=np.float32),
            ])
            # Internal unseen validation: real_val vs 5 fold-held-out generators in fake_seen_val
            va_f_mask = np.isin(gens[idx_fva], held_gens)
            va_f_idx = idx_fva[va_f_mask]
            X_va_raw = torch.cat([X_all[idx_rva], X_all[va_f_idx]], dim=0)
            y_va_f = np.concatenate([np.zeros(len(idx_rva)), np.ones(len(va_f_idx))])

            st, mu, sd, b_auc = train_fold(
                X_tr_raw, y_tr_f, X_va_raw, y_va_f,
                feat_mode=feat_mode, norm_mode=norm_mode, lam_sadl=lam_sadl,
                dev=dev, epochs=25, batch_size=256, seed=SEED + fi * 17,
            )
            fold_states.append(st)
            fold_mus.append(mu)
            fold_sds.append(sd)
            fold_val_aucs.append(b_auc)

            # Standardize fold logits strictly by fold's real_val mean & std
            rva_raw = infer_fold(st, mu, sd, X_all[idx_rva], feat_mode, norm_mode, dev)
            r_mu = float(np.mean(rva_raw))
            r_sd = max(float(np.std(rva_raw)), 1e-6)
            fold_stats.append((r_mu, r_sd))

            rva_z_list.append((rva_raw - r_mu) / r_sd)
            fva_held_raw = infer_fold(st, mu, sd, X_all[va_f_idx], feat_mode, norm_mode, dev)
            oof_fva_z[va_f_mask] = (fva_held_raw - r_mu) / r_sd

            rte_z_list.append((infer_fold(st, mu, sd, X_all[idx_rte], feat_mode, norm_mode, dev) - r_mu) / r_sd)
            ste_z_list.append((infer_fold(st, mu, sd, X_all[idx_ste], feat_mode, norm_mode, dev) - r_mu) / r_sd)
            ute_z_list.append((infer_fold(st, mu, sd, X_all[idx_ute], feat_mode, norm_mode, dev) - r_mu) / r_sd)

            for k in ood_z_lists:
                Xo = select_features(ood[k]["feats"], ood[k]["surprise"], feat_mode)
                ood_z_lists[k].append((infer_fold(st, mu, sd, Xo, feat_mode, norm_mode, dev) - r_mu) / r_sd)
            for deg, dmap in rob.items():
                for sn, d in dmap.items():
                    Xr = select_features(d["feats"], d["surprise"], feat_mode)
                    rob_z_lists[deg][sn].append((infer_fold(st, mu, sd, Xr, feat_mode, norm_mode, dev) - r_mu) / r_sd)

        # Combine across 3 folds
        oof_rva_z = np.mean(rva_z_list, axis=0)
        oof_unseen_auc = _auc_pair(oof_fva_z, oof_rva_z)

        rte_z = np.mean(rte_z_list, axis=0)
        ste_z = np.mean(ste_z_list, axis=0)
        ute_z = np.mean(ute_z_list, axis=0)
        ood_z = {k: np.mean(v, axis=0) for k, v in ood_z_lists.items()}
        rob_z = {deg: {sn: np.mean(v, axis=0) for sn, v in dmap.items()} for deg, dmap in rob_z_lists.items()}

        # Blind diagnostics (logged ONLY, never used to select winner!)
        thr_diag = float(np.quantile(oof_rva_z, 0.95))
        g_ute = gens[idx_ute]
        auc_sdxl = _auc_pair(ute_z[g_ute == "SDXL"], rte_z)
        auc_dalle2 = _auc_pair(ute_z[g_ute == "DALLE2"], rte_z)
        unseen_auc = 0.5 * (auc_sdxl + auc_dalle2)
        jpg75_auc = 0.5 * (
            _auc_pair(rob_z["jpeg75"]["SDXL"], rob_z["jpeg75"]["real_test"])
            + _auc_pair(rob_z["jpeg75"]["DALLE2"], rob_z["jpeg75"]["real_test"])
        )
        hw_fpr = float(np.mean(ood_z["handwriting_99"] >= thr_diag))
        hr_fpr = float(np.mean(ood_z["real_highres"] >= thr_diag))
        rt_fpr = float(np.mean(rte_z >= thr_diag))

        cfg_name = f"{feat_mode}|{norm_mode}|s={lam_sadl}"
        print(
            f"{cfg_name:34s} | {oof_unseen_auc:6.4f} | {auc_sdxl:6.4f} | {auc_dalle2:6.4f} | "
            f"{unseen_auc:6.4f} | {jpg75_auc:6.4f} | {hw_fpr:6.3f} | {hr_fpr:6.3f} | {rt_fpr:6.3f}",
            flush=True,
        )
        row = {
            "feat_mode": feat_mode,
            "norm_mode": norm_mode,
            "lam_sadl": lam_sadl,
            "fold_val_aucs": [round(x, 4) for x in fold_val_aucs],
            "oof_unseen_auc": round(oof_unseen_auc, 4),
            "blind_sdxl_auc": round(auc_sdxl, 4),
            "blind_dalle2_auc": round(auc_dalle2, 4),
            "blind_unseen_mean_auc": round(unseen_auc, 4),
            "blind_jpeg75_unseen_auc": round(jpg75_auc, 4),
            "blind_hw_fpr_q95": round(hw_fpr, 4),
            "blind_hr_fpr_q95": round(hr_fpr, 4),
            "blind_real_test_fpr_q95": round(rt_fpr, 4),
        }
        ablation_rows.append(row)

        # STRICT selection: ONLY by 3-fold OOF internal-unseen AUC
        if oof_unseen_auc > best_oof_auc:
            best_oof_auc = oof_unseen_auc
            best_pack = {
                "config": {"feat_mode": feat_mode, "norm_mode": norm_mode, "lam_sadl": lam_sadl, "in_dim": int(X_all.shape[1])},
                "lgo_folds": LGO_FOLDS,
                "fold_states": fold_states,
                "fold_mus": fold_mus,
                "fold_sds": fold_sds,
                "fold_real_val_stats": fold_stats,
                "oof_real_val_z": oof_rva_z.astype(np.float32),
                "oof_fake_seen_val_z": oof_fva_z.astype(np.float32),
                "real_test_z": rte_z.astype(np.float32),
                "fake_seen_test_z": ste_z.astype(np.float32),
                "fake_unseen_test_z": ute_z.astype(np.float32),
                "ood_z": {k: v.astype(np.float32) for k, v in ood_z.items()},
                "rob_z": {deg: {sn: v.astype(np.float32) for sn, v in dmap.items()} for deg, dmap in rob_z.items()},
                "winner_row": row,
                "ablation": ablation_rows,
            }

    best_pack["ablation"] = ablation_rows
    torch.save(best_pack, OUT_PATH)
    w = best_pack["winner_row"]
    print(f"\nSelected Stream A (by OOF15 ONLY): {w['feat_mode']}|{w['norm_mode']}|s={w['lam_sadl']} "
          f"(OOF15={w['oof_unseen_auc']:.4f}, blind UNSEEN={w['blind_unseen_mean_auc']:.4f}, "
          f"SDXL={w['blind_sdxl_auc']:.4f}, DALLE2={w['blind_dalle2_auc']:.4f}, "
          f"hw_fpr={w['blind_hw_fpr_q95']:.3f}, jpg75={w['blind_jpeg75_unseen_auc']:.4f})")
    print(f"Saved {OUT_PATH} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
