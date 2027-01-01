#!/usr/bin/env python
"""v7 Step 2: Standalone I-JEPA Teacher + Dual-JEPA Fusion + Dual-JEPA Distilled Student.

Zero extra downloads (100% offline once extract_ijepa.py completes).
  Part 1: 3-Fold LGO-17 layer ablation on I-JEPA ViT-H/14 (L16, L24, L16_L24, L16_L24_L32).
  Part 2: Decoupled OOF17 Dual-JEPA Teacher fusion (V-JEPA 2 ViT-L + I-JEPA ViT-H/14),
          sweeping alpha_vj in [0.0..1.0] strictly on OOF17_AUC.
  Part 3: Browser Student v7 distillation from Dual-JEPA Teacher (logit KD + training-only
          auxiliary bottleneck alignment to concat(norm(bn_vj), norm(bn_ij)) -> 0 extra bytes/ms!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (HERE, PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP, sadl_inspired_reg, set_seed  # noqa: E402
from train_jepa_lgo import apply_norm as vj_apply_norm, select_features as vj_select_features  # noqa: E402
from train_distill_v3 import dino_block_l2, dino_select  # noqa: E402
from train_v4_pipeline import LGO_FOLDS_17, _eval_pack  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DELTA_DIR = CACHE_DIR / "v4_delta"
IJEPA_CACHE = CACHE_DIR / "ijepa_cache"
SOUP_CACHE = CACHE_DIR / "v5_soup_cache"
DINO_OLD = CACHE_DIR / "dinov2_cache"

V4_TEACHER_CKPT = V4_DIR / "best_jepa_v4_teacher.pt"
V5_SOUP_CKPT = PARENT / "v5_lora" / "best_jepa_v5_soup.pt"

OUT_DUAL_TEACHER = HERE / "best_jepa_v7_dual_teacher.pt"
OUT_STUDENT = HERE / "best_jepa_v7_student.pt"
OUT_REPORT = HERE / "jepa_v7_report.json"

SEED = 20261229

IJEPA_MODES: List[Tuple[str, List[Tuple[int, int]]]] = [
    ("IJEPA_L16", [(0, 1280), (1280, 2560)]),
    ("IJEPA_L24", [(2560, 3840), (3840, 5120)]),
    ("IJEPA_L16_L24", [(0, 1280), (1280, 2560), (2560, 3840), (3840, 5120)]),
    ("IJEPA_L16_L24_L32", [(0, 1280), (1280, 2560), (2560, 3840), (3840, 5120), (5120, 6400), (6400, 7680)]),
]
ALPHA_GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

# (tag, backbone_kind, w_kd, w_feat)
STUDENT_GRID: List[Tuple[str, str, float, float]] = [
    ("v5_ref|W_soup_8L|kd=0.0|fkd=0.0", "soup8", 0.0, 0.0),
    ("W_soup_8L|kd=0.25|fkd=0.0", "soup8", 0.25, 0.0),
    ("W_soup_8L|kd=0.50|fkd=0.0", "soup8", 0.50, 0.0),
    ("W_soup_8L|kd=0.75|fkd=0.0", "soup8", 0.75, 0.0),
    ("W_soup_8L|kd=0.00|fkd=0.25", "soup8", 0.0, 0.25),
    ("W_soup_8L|kd=0.00|fkd=0.50", "soup8", 0.0, 0.50),
    ("W_soup_8L|kd=0.25|fkd=0.25", "soup8", 0.25, 0.25),
    ("W_soup_8L|kd=0.50|fkd=0.25", "soup8", 0.50, 0.25),
    ("DINOv2S_12L|kd=0.50|fkd=0.25", "dino12", 0.50, 0.25),
]


def _select_ijepa(x: torch.Tensor, slices: List[Tuple[int, int]]) -> torch.Tensor:
    return torch.cat([x[:, a:b] for a, b in slices], dim=1)


def _block_l2_generic(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, block_dim: int = 1280) -> torch.Tensor:
    z = (x - mu) / sd
    D = z.shape[1]
    nb = D // block_dim
    zb = z.view(z.shape[0], nb, block_dim)
    zn = F.normalize(zb, p=2, dim=2, eps=1e-6)
    return zn.view(z.shape[0], D)


@torch.no_grad()
def _infer_mlp_and_bn(state: Dict[str, torch.Tensor], X_n: torch.Tensor, dev: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    m = BottleneckMLP(in_dim=X_n.shape[1], hidden=384, bn_dim=192, dropout=0.35).to(dev)
    m.load_state_dict(state)
    m.eval()
    lgs, bns = [], []
    for i in range(0, len(X_n), 1024):
        lg, bn = m(X_n[i : i + 1024].to(dev))
        lgs.append(lg.cpu().numpy())
        bns.append(bn.cpu().numpy())
    return np.concatenate(lgs), np.concatenate(bns, axis=0).astype(np.float32)


def _train_fold_mlp_featkd(
    X_tr_n: torch.Tensor,
    y_tr: np.ndarray,
    z_teach_tr: Optional[np.ndarray],
    bn_teach_tr: Optional[np.ndarray],
    X_va_n: torch.Tensor,
    y_va: np.ndarray,
    w_bce: float,
    w_kd: float,
    w_feat: float,
    lam_sadl: float,
    dev: torch.device,
    epochs: int = 25,
    batch_size: int = 256,
    seed: int = SEED,
) -> Tuple[Dict[str, torch.Tensor], float]:
    set_seed(seed)
    X_tr = X_tr_n.to(dev)
    X_va = X_va_n.to(dev)
    y_tr_g = torch.from_numpy(y_tr).float().to(dev)
    zt_g = torch.clamp(torch.from_numpy(z_teach_tr).float().to(dev), -6.0, 10.0) if z_teach_tr is not None else None
    bnt_g = torch.from_numpy(bn_teach_tr).float().to(dev) if bn_teach_tr is not None else None

    model = BottleneckMLP(in_dim=X_tr.shape[1], hidden=384, bn_dim=192, dropout=0.35).to(dev)
    aux_proj = nn.Linear(192, bnt_g.shape[1]).to(dev) if (w_feat > 0.0 and bnt_g is not None) else None
    params = list(model.parameters()) + (list(aux_proj.parameters()) if aux_proj is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        if aux_proj is not None:
            aux_proj.train()
        perm = torch.randperm(len(X_tr), device=dev)
        for b0 in range(0, len(X_tr), batch_size):
            bi = perm[b0 : b0 + batch_size]
            xb = X_tr[bi] + 0.02 * torch.randn_like(X_tr[bi])
            yb = y_tr_g[bi]
            opt.zero_grad(set_to_none=True)
            logit, z_bn = model(xb)
            loss = logit.new_tensor(0.0)
            if w_bce > 0.0:
                loss = loss + w_bce * F.binary_cross_entropy_with_logits(logit, yb)
            if w_kd > 0.0 and zt_g is not None:
                loss = loss + w_kd * F.smooth_l1_loss(logit, zt_g[bi])
            if aux_proj is not None and bnt_g is not None:
                pred_bn = F.normalize(aux_proj(z_bn), p=2, dim=1, eps=1e-6)
                loss = loss + w_feat * (1.0 - (pred_bn * bnt_g[bi]).sum(dim=1).mean())
            if lam_sadl > 0.0:
                loss = loss + lam_sadl * sadl_inspired_reg(z_bn)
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
    return best_state, best_auc


def _print_hdr(title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Config':34s} | {'OOF17':>6s} | {'Spear':>6s} | {'DScore':>6s} | {'QwenO':>6s} | {'GI25O':>6s} | {'GPT2':>6s} | {'NB2':>6s} | {'SDXL':>6s} | {'DL2':>6s} | {'hwFPR':>5s} | {'oiFPR':>5s} | {'rtFPR':>5s} | {'joy':>5s}")
    print("-" * 150)


def _print_row(tag: str, m: Dict[str, Any], spear: float = 0.0, dscore: float = 0.0) -> None:
    print(
        f"{tag:34s} | {m['oof17_auc']:6.4f} | {spear:6.4f} | {dscore:6.4f} | "
        f"{m['oof_qwenimage_auc']:6.4f} | {m['oof_gptimage25_auc']:6.4f} | "
        f"{m['gpt_image2_vs_oi_hr_auc']:6.4f} | {m['nanobanana2_vs_oi_hr_auc']:6.4f} | "
        f"{m['sdxl_auc']:6.4f} | {m['dalle2_auc']:6.4f} | "
        f"{m['handwriting_99_fpr']:5.3f} | {m['openimages_hr_test_fpr']:5.3f} | "
        f"{m['real_test_fpr']:5.3f} | {m['joycn_modern_ai_tpr']:5.3f}",
        flush=True,
    )


def _norm_bn(arr: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(n, 1e-6)).astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v7 Dual-JEPA (I-JEPA ViT-H/14 + V-JEPA 2 ViT-L) Pipeline on {dev} ===", flush=True)

    # Load reference manifests
    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_a_old = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    vj_ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    vj_rob_old = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)
    vj_a_new = torch.load(DELTA_DIR / "vjepa2_v4_train_aug.pt", map_location="cpu", weights_only=False)
    vj_blind = torch.load(DELTA_DIR / "vjepa2_v4_blind.pt", map_location="cpu", weights_only=False)
    vj_rob_new = torch.load(DELTA_DIR / "vjepa2_v4_robust.pt", map_location="cpu", weights_only=False)

    splits = np.array(list(vj_c_old["splits"]) + list(vj_c_new["splits"]))
    gens = np.array(list(vj_c_old["generators"]) + list(vj_c_new["generators"]))
    aug_splits = np.array(list(vj_a_old["splits"]) + list(vj_a_new["splits"]))
    aug_gens = np.array(list(vj_a_old["generators"]) + list(vj_a_new["generators"]))

    idx_rtr = np.where(splits == "real_train")[0]
    idx_ftr = np.where(splits == "fake_seen_train")[0]
    idx_rva = np.where(splits == "real_val")[0]
    idx_fva = np.where(splits == "fake_seen_val")[0]
    idx_rte_gen = np.where((splits == "real_test") & (gens == "Real"))[0]
    idx_oi_te = np.where((splits == "real_test") & (gens == "OpenImages_HR"))[0]
    idx_ste = np.where(splits == "fake_seen_test")[0]
    idx_ute = np.where(splits == "fake_unseen_test")[0]
    aug_rtr = np.where(aug_splits == "real_train")[0]
    aug_ftr = np.where(aug_splits == "fake_seen_train")[0]
    fva_gens = gens[idx_fva]
    ute_gens = gens[idx_ute]
    ood_keys = [k for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in vj_ood]
    blind_keys = list(vj_blind.keys())

    # Load I-JEPA caches
    ij_c_full = torch.cat([torch.load(IJEPA_CACHE / "gi_clean.pt", weights_only=True).float(),
                           torch.load(IJEPA_CACHE / "v4_clean.pt", weights_only=True).float()], dim=0)
    ij_a_full = torch.cat([torch.load(IJEPA_CACHE / "gi_aug.pt", weights_only=True).float(),
                           torch.load(IJEPA_CACHE / "v4_aug.pt", weights_only=True).float()], dim=0)
    ij_ood = torch.load(IJEPA_CACHE / "ood_clean.pt", weights_only=False)
    ood_names = {k: ij_ood[k]["names"] for k in ood_keys}
    ij_bl = torch.load(IJEPA_CACHE / "v4_blind.pt", weights_only=True)
    ij_ro = torch.load(IJEPA_CACHE / "rob_old.pt", weights_only=True)
    ij_rn = torch.load(IJEPA_CACHE / "rob_v4.pt", weights_only=True)

    # ---------- PART 1: Standalone I-JEPA ViT-H/14 Layer Ablation ----------
    _print_hdr("Part 1: Standalone I-JEPA ViT-H/14 3-Fold LGO-17 (block_l2 | sadl=0.1)")
    ij_packs = []
    ij_rows = []
    for mode_name, slices in IJEPA_MODES:
        Xc = _select_ijepa(ij_c_full, slices)
        Xa = _select_ijepa(ij_a_full, slices)
        in_dim = int(Xc.shape[1])

        st_l, mu_l, sd_l, rstat_l, auc_l = [], [], [], [], []
        zc_folds, za_folds, bnc_folds, bna_folds = [], [], [], []
        rva_l, oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        rte_l, oi_l, ste_l, ute_l = [], [], [], []
        bl_l = {k: [] for k in blind_keys}
        od_l = {k: [] for k in ood_keys}
        ro_l = {d: {s: [] for s in ij_ro[d]} for d in ("jpeg75", "resize512_jpeg80")}
        rn_l = {d: {s: [] for s in ij_rn[d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([Xc[idx_rtr], Xa[aug_rtr], Xc[tr_fc], Xa[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([Xc[idx_rva], Xc[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp_featkd(
                _block_l2_generic(X_tr_raw, mu, sd, 1280), y_tr, None, None,
                _block_l2_generic(X_va_raw, mu, sd, 1280), y_va,
                w_bce=1.0, w_kd=0.0, w_feat=0.0, lam_sadl=0.1, dev=dev,
                epochs=25, batch_size=256, seed=SEED + fi * 19,
            )
            st_l.append(st); mu_l.append(mu); sd_l.append(sd); auc_l.append(bauc)

            def _inf_ij(Xr):
                return _infer_mlp_and_bn(st, _block_l2_generic(Xr.float(), mu, sd, 1280), dev)

            rva_raw, _ = _inf_ij(Xc[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            rstat_l.append((rmu, rsd))
            zc_all, bnc_all = _inf_ij(Xc)
            za_all, bna_all = _inf_ij(Xa)
            zc_n = ((zc_all - rmu) / rsd).astype(np.float32)
            za_n = ((za_all - rmu) / rsd).astype(np.float32)
            zc_folds.append(zc_n); za_folds.append(za_n)
            bnc_folds.append(_norm_bn(bnc_all)); bna_folds.append(_norm_bn(bna_all))

            rva_l.append(zc_n[idx_rva])
            oof_fva[va_mask] = zc_n[va_idx]
            rte_l.append(zc_n[idx_rte_gen])
            oi_l.append(zc_n[idx_oi_te])
            ste_l.append(zc_n[idx_ste])
            ute_l.append(zc_n[idx_ute])
            for k in blind_keys:
                lg, _ = _inf_ij(_select_ijepa(ij_bl[k].float(), slices))
                bl_l[k].append((lg - rmu) / rsd)
            for k in ood_keys:
                lg, _ = _inf_ij(_select_ijepa(ij_ood[k]["feats"].float(), slices))
                od_l[k].append((lg - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, fts in ij_ro[deg].items():
                    lg, _ = _inf_ij(_select_ijepa(fts.float(), slices))
                    ro_l[deg][sn].append((lg - rmu) / rsd)
                for sn, fts in ij_rn[deg].items():
                    lg, _ = _inf_ij(_select_ijepa(fts.float(), slices))
                    rn_l[deg][sn].append((lg - rmu) / rsd)

        oof_rva = np.mean(rva_l, 0)
        im_met, imu, isd, ithr, isc = _eval_pack(
            f"IJEPA_v7_{mode_name}",
            oof_rva, oof_fva, fva_gens,
            np.mean(rte_l, 0), np.mean(oi_l, 0), np.mean(ste_l, 0), np.mean(ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in bl_l.items()},
            {k: np.mean(v, 0) for k, v in od_l.items()}, ood_names,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in ro_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in rn_l.items()},
        )
        im_met["mode_name"] = mode_name
        im_met["in_dim"] = in_dim
        im_met["fold_val_aucs"] = [round(x, 4) for x in auc_l]
        _print_row(mode_name, im_met)
        ij_rows.append(im_met)
        ij_packs.append((
            im_met["oof17_auc"], im_met, mode_name, slices,
            {"fold_states": st_l, "fold_mus": mu_l, "fold_sds": sd_l, "fold_real_val_stats": rstat_l,
             "ens_real_val_mu": imu, "ens_real_val_sd": isd, "threshold": ithr, "disp_scale": isc,
             "in_dim": in_dim, "slices": slices, "mode_name": mode_name},
            {"rva": oof_rva, "fva": oof_fva, "rte": np.mean(rte_l, 0), "oi": np.mean(oi_l, 0),
             "ste": np.mean(ste_l, 0), "ute": np.mean(ute_l, 0),
             "bl": {k: np.mean(v, 0) for k, v in bl_l.items()},
             "od": {k: np.mean(v, 0) for k, v in od_l.items()},
             "ro": {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in ro_l.items()},
             "rn": {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in rn_l.items()},
             "zc_folds": zc_folds, "za_folds": za_folds, "bnc_folds": bnc_folds, "bna_folds": bna_folds},
        ))

    _, best_ij_met, best_ij_mode, best_ij_slices, best_ij_ckpt, ij_vec = max(ij_packs, key=lambda p: p[0])
    print(f"I-JEPA WINNER (strictly by OOF17): {best_ij_mode} | OOF17={best_ij_met['oof17_auc']:.4f}", flush=True)
    del ij_c_full, ij_a_full, ij_bl, ij_ro, ij_rn

    # ---------- PART 2: Decoupled OOF17 Dual-JEPA Teacher Fusion ----------
    tck = torch.load(V4_TEACHER_CKPT, map_location="cpu", weights_only=False)
    X_vj_c = torch.cat([vj_select_features(vj_c_old["feats"], vj_c_old["surprise"], "L8_L16_surp"),
                        vj_select_features(vj_c_new["feats"], vj_c_new["surprise"], "L8_L16_surp")], dim=0)
    X_vj_a = torch.cat([vj_select_features(vj_a_old["feats"], vj_a_old["surprise"], "L8_L16_surp"),
                        vj_select_features(vj_a_new["feats"], vj_a_new["surprise"], "L8_L16_surp")], dim=0)

    vj_rva_l, vj_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
    vj_rte_l, vj_oi_l, vj_ste_l, vj_ute_l = [], [], [], []
    vj_bl_l = {k: [] for k in blind_keys}
    vj_od_l = {k: [] for k in ood_keys}
    vj_ro_l = {d: {s: [] for s in vj_rob_old[d]} for d in ("jpeg75", "resize512_jpeg80")}
    vj_rn_l = {d: {s: [] for s in vj_rob_new[d]} for d in ("jpeg75", "resize512_jpeg80")}
    vj_zc_folds, vj_za_folds, vj_bnc_folds, vj_bna_folds = [], [], [], []

    for fi, held in enumerate(LGO_FOLDS_17):
        st, mu, sd = tck["fold_states"][fi], tck["fold_mus"][fi], tck["fold_sds"][fi]
        rmu, rsd = tck["fold_real_val_stats"][fi]
        rsd = max(float(rsd), 1e-6)
        def _inf_vj(Xr):
            return _infer_mlp_and_bn(st, vj_apply_norm(Xr, mu, sd, "L8_L16_surp", "block_l2"), dev)
        zc_all, bnc_all = _inf_vj(X_vj_c)
        za_all, bna_all = _inf_vj(X_vj_a)
        zc_n = ((zc_all - rmu) / rsd).astype(np.float32)
        za_n = ((za_all - rmu) / rsd).astype(np.float32)
        vj_zc_folds.append(zc_n); vj_za_folds.append(za_n)
        vj_bnc_folds.append(_norm_bn(bnc_all)); vj_bna_folds.append(_norm_bn(bna_all))

        va_mask = np.isin(gens[idx_fva], held)
        vj_rva_l.append(zc_n[idx_rva])
        vj_oof_fva[va_mask] = zc_n[idx_fva[va_mask]]
        vj_rte_l.append(zc_n[idx_rte_gen])
        vj_oi_l.append(zc_n[idx_oi_te])
        vj_ste_l.append(zc_n[idx_ste])
        vj_ute_l.append(zc_n[idx_ute])
        for k in blind_keys:
            lg, _ = _inf_vj(vj_select_features(vj_blind[k]["feats"], vj_blind[k]["surprise"], "L8_L16_surp"))
            vj_bl_l[k].append((lg - rmu) / rsd)
        for k in ood_keys:
            # Align to exact same valid names as ij_ood (site_samples has 4 existing files)
            orig_names = vj_ood[k]["names"]
            keep_names = set(ood_names[k])
            keep_idx = [i for i, nm in enumerate(orig_names) if nm in keep_names]
            lg, _ = _inf_vj(vj_select_features(vj_ood[k]["feats"][keep_idx], vj_ood[k]["surprise"][keep_idx], "L8_L16_surp"))
            vj_od_l[k].append((lg - rmu) / rsd)
        for deg in ("jpeg75", "resize512_jpeg80"):
            for sn, d in vj_rob_old[deg].items():
                lg, _ = _inf_vj(vj_select_features(d["feats"], d["surprise"], "L8_L16_surp"))
                vj_ro_l[deg][sn].append((lg - rmu) / rsd)
            for sn, d in vj_rob_new[deg].items():
                lg, _ = _inf_vj(vj_select_features(d["feats"], d["surprise"], "L8_L16_surp"))
                vj_rn_l[deg][sn].append((lg - rmu) / rsd)

    vj_vec = {
        "rva": np.mean(vj_rva_l, 0), "fva": vj_oof_fva,
        "rte": np.mean(vj_rte_l, 0), "oi": np.mean(vj_oi_l, 0),
        "ste": np.mean(vj_ste_l, 0), "ute": np.mean(vj_ute_l, 0),
        "bl": {k: np.mean(v, 0) for k, v in vj_bl_l.items()},
        "od": {k: np.mean(v, 0) for k, v in vj_od_l.items()},
        "ro": {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in vj_ro_l.items()},
        "rn": {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in vj_rn_l.items()},
    }
    del X_vj_c, X_vj_a

    # Sweep alpha_vj strictly on OOF17_AUC
    y_oof = np.r_[np.zeros(len(idx_rva)), np.ones(len(idx_fva))]
    _print_hdr("Part 2: Decoupled OOF17 Dual-JEPA Teacher Fusion (V-JEPA 2 + I-JEPA)")
    best_alpha, best_oof = -1.0, -1.0
    alpha_sweep = []
    for a in ALPHA_GRID:
        rva_f = a * vj_vec["rva"] + (1.0 - a) * ij_vec["rva"]
        fva_f = a * vj_vec["fva"] + (1.0 - a) * ij_vec["fva"]
        auc_oof = float(roc_auc_score(y_oof, np.r_[rva_f, fva_f]))
        alpha_sweep.append({"alpha_vj": a, "oof17_auc": round(auc_oof, 4)})
        if auc_oof > best_oof:
            best_oof, best_alpha = auc_oof, a

    def _eval_alpha(a: float, label: str):
        return _eval_pack(
            label,
            a * vj_vec["rva"] + (1.0 - a) * ij_vec["rva"],
            a * vj_vec["fva"] + (1.0 - a) * ij_vec["fva"],
            fva_gens,
            a * vj_vec["rte"] + (1.0 - a) * ij_vec["rte"],
            a * vj_vec["oi"] + (1.0 - a) * ij_vec["oi"],
            a * vj_vec["ste"] + (1.0 - a) * ij_vec["ste"],
            a * vj_vec["ute"] + (1.0 - a) * ij_vec["ute"],
            ute_gens,
            {k: a * vj_vec["bl"][k] + (1.0 - a) * ij_vec["bl"][k] for k in blind_keys},
            {k: a * vj_vec["od"][k] + (1.0 - a) * ij_vec["od"][k] for k in ood_keys},
            ood_names,
            {d: {s: a * vj_vec["ro"][d][s] + (1.0 - a) * ij_vec["ro"][d][s] for s in vj_vec["ro"][d]} for d in ("jpeg75", "resize512_jpeg80")},
            {d: {s: a * vj_vec["rn"][d][s] + (1.0 - a) * ij_vec["rn"][d][s] for s in vj_vec["rn"][d]} for d in ("jpeg75", "resize512_jpeg80")},
        )

    m_ij, _, _, _, _ = _eval_alpha(0.0, f"IJEPA_only({best_ij_mode})")
    m_vj, _, _, _, _ = _eval_alpha(1.0, "VJEPA2_v4_only")
    m_dual, d_mu, d_sd, d_thr, d_sc = _eval_alpha(best_alpha, f"DualJEPA_alpha={best_alpha:.1f}")
    _print_row("alpha=0.0 (I-JEPA only)", m_ij)
    _print_row("alpha=1.0 (V-JEPA 2 only)", m_vj)
    _print_row(f"alpha={best_alpha:.1f} (Dual-JEPA WIN)", m_dual)
    print(f"Dual-JEPA probes: {json.dumps(m_dual['probes'], ensure_ascii=False)}", flush=True)

    torch.save({
        "winner_name": m_dual["name"],
        "alpha_vj": best_alpha,
        "vjepa2_ckpt": str(V4_TEACHER_CKPT),
        "ijepa": best_ij_ckpt,
        "ens_real_val_mu": d_mu,
        "ens_real_val_sd": d_sd,
        "threshold": d_thr,
        "disp_scale": d_sc,
        "alpha_sweep": alpha_sweep,
        "metrics": m_dual,
    }, OUT_DUAL_TEACHER)

    # Build Dual-JEPA fold-aligned teacher targets (logits & 384-d concatenated normalized bottlenecks)
    dtz_c = [(best_alpha * vj_zc_folds[fi] + (1.0 - best_alpha) * ij_vec["zc_folds"][fi]).astype(np.float32) for fi in range(3)]
    dtz_a = [(best_alpha * vj_za_folds[fi] + (1.0 - best_alpha) * ij_vec["za_folds"][fi]).astype(np.float32) for fi in range(3)]
    dbn_c = [np.concatenate([vj_bnc_folds[fi], ij_vec["bnc_folds"][fi]], axis=1).astype(np.float32) for fi in range(3)]
    dbn_a = [np.concatenate([vj_bna_folds[fi], ij_vec["bna_folds"][fi]], axis=1).astype(np.float32) for fi in range(3)]
    dual_oof_vec = np.r_[
        ((best_alpha * vj_vec["rva"] + (1.0 - best_alpha) * ij_vec["rva"]) - d_mu) / d_sd,
        ((best_alpha * vj_vec["fva"] + (1.0 - best_alpha) * ij_vec["fva"]) - d_mu) / d_sd,
    ]

    # ---------- PART 3: Browser Student v7 Distillation (Logit KD + Aux Bottleneck Alignment) ----------
    soup8_data = {
        "c": torch.cat([torch.load(SOUP_CACHE / "gi_clean.pt", weights_only=True).float(),
                        torch.load(SOUP_CACHE / "v4_clean.pt", weights_only=True).float()], dim=0),
        "a": torch.cat([torch.load(SOUP_CACHE / "gi_aug.pt", weights_only=True).float(),
                        torch.load(SOUP_CACHE / "v4_aug.pt", weights_only=True).float()], dim=0),
        "ood": {k: d["feats"].float() for k, d in torch.load(SOUP_CACHE / "ood_clean.pt", weights_only=False).items() if k in ood_keys},
        "bl": {k: v.float() for k, v in torch.load(SOUP_CACHE / "v4_blind.pt", weights_only=True).items()},
        "ro": {d: {s: t.float() for s, t in mp.items()} for d, mp in torch.load(SOUP_CACHE / "rob_old.pt", weights_only=True).items()},
        "rn": {d: {s: t.float() for s, t in mp.items()} for d, mp in torch.load(SOUP_CACHE / "rob_v4.pt", weights_only=True).items()},
        "in_dim": 2304, "n_layers": 8, "depth_mode": "L4_L8",
    }

    dn_c_old = torch.load(DINO_OLD / "genimage_clean.pt", map_location="cpu", weights_only=False)
    dn_a_old = torch.load(DINO_OLD / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    dn_ood_raw = torch.load(DINO_OLD / "ood_clean.pt", map_location="cpu", weights_only=False)
    dn_rob_old_raw = torch.load(DINO_OLD / "robust_test.pt", map_location="cpu", weights_only=False)
    dn_c_new = torch.load(DELTA_DIR / "dino_v4_clean.pt", map_location="cpu", weights_only=False)
    dn_a_new = torch.load(DELTA_DIR / "dino_v4_train_aug.pt", map_location="cpu", weights_only=False)
    dn_bl_raw = torch.load(DELTA_DIR / "dino_v4_blind.pt", map_location="cpu", weights_only=False)
    dn_rn_raw = torch.load(DELTA_DIR / "dino_v4_robust.pt", map_location="cpu", weights_only=False)

    dn_ood_aligned = {}
    for k in ood_keys:
        orig_names = dn_ood_raw[k]["names"]
        keep_names = set(ood_names[k])
        keep_idx = [i for i, nm in enumerate(orig_names) if nm in keep_names]
        dn_ood_aligned[k] = dino_select(dn_ood_raw[k]["feats"][keep_idx].float(), "L4_L8_L12")

    dino12_data = {
        "c": dino_select(torch.cat([dn_c_old["feats"].float(), dn_c_new["feats"].float()], dim=0), "L4_L8_L12"),
        "a": dino_select(torch.cat([dn_a_old["feats"].float(), dn_a_new["feats"].float()], dim=0), "L4_L8_L12"),
        "ood": dn_ood_aligned,
        "bl": {k: dino_select(v["feats"].float(), "L4_L8_L12") for k, v in dn_bl_raw.items()},
        "ro": {d: {s: dino_select(v["feats"].float(), "L4_L8_L12") for s, v in mp.items()} for d, mp in dn_rob_old_raw.items()},
        "rn": {d: {s: dino_select(v["feats"].float(), "L4_L8_L12") for s, v in mp.items()} for d, mp in dn_rn_raw.items()},
        "in_dim": 3456, "n_layers": 12, "depth_mode": "L4_L8_L12",
    }

    v5_soup_deltas = torch.load(V5_SOUP_CKPT, map_location="cpu", weights_only=False)["soup_deltas"]

    _print_hdr("Part 3: Browser Student v7 (Dual-JEPA Logit KD + Aux Bottleneck Alignment)")
    student_rows, student_packs = [], []
    for tag, bk_kind, w_kd, w_feat in STUDENT_GRID:
        data = soup8_data if bk_kind == "soup8" else dino12_data
        Xc, Xa = data["c"], data["a"]

        s_states, s_mus, s_sds, s_stats, s_aucs = [], [], [], [], []
        s_rva_l, s_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        s_rte_l, s_oi_l, s_ste_l, s_ute_l = [], [], [], []
        s_bl_l = {k: [] for k in blind_keys}
        s_od_l = {k: [] for k in ood_keys}
        s_ro_l = {d: {s: [] for s in data["ro"][d]} for d in ("jpeg75", "resize512_jpeg80")}
        s_rn_l = {d: {s: [] for s in data["rn"][d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([Xc[idx_rtr], Xa[aug_rtr], Xc[tr_fc], Xa[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            zt_tr = np.r_[dtz_c[fi][idx_rtr], dtz_a[fi][aug_rtr], dtz_c[fi][tr_fc], dtz_a[fi][tr_fa]] if w_kd > 0.0 else None
            bnt_tr = np.concatenate([dbn_c[fi][idx_rtr], dbn_a[fi][aug_rtr], dbn_c[fi][tr_fc], dbn_a[fi][tr_fa]], axis=0) if w_feat > 0.0 else None
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([Xc[idx_rva], Xc[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp_featkd(
                dino_block_l2(X_tr_raw, mu, sd), y_tr, zt_tr, bnt_tr,
                dino_block_l2(X_va_raw, mu, sd), y_va,
                w_bce=1.0, w_kd=w_kd, w_feat=w_feat, lam_sadl=0.1, dev=dev,
                epochs=25, batch_size=256, seed=SEED + fi * 19,
            )
            s_states.append(st); s_mus.append(mu); s_sds.append(sd); s_aucs.append(bauc)

            def _inf_s(Xr):
                lg, _ = _infer_mlp_and_bn(st, dino_block_l2(Xr.float(), mu, sd), dev)
                return lg

            rva_raw = _inf_s(Xc[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            s_stats.append((rmu, rsd))
            s_rva_l.append((rva_raw - rmu) / rsd)
            s_oof_fva[va_mask] = (_inf_s(Xc[va_idx]) - rmu) / rsd
            s_rte_l.append((_inf_s(Xc[idx_rte_gen]) - rmu) / rsd)
            s_oi_l.append((_inf_s(Xc[idx_oi_te]) - rmu) / rsd)
            s_ste_l.append((_inf_s(Xc[idx_ste]) - rmu) / rsd)
            s_ute_l.append((_inf_s(Xc[idx_ute]) - rmu) / rsd)
            for k in blind_keys:
                s_bl_l[k].append((_inf_s(data["bl"][k]) - rmu) / rsd)
            for k in ood_keys:
                s_od_l[k].append((_inf_s(data["ood"][k]) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, fts in data["ro"][deg].items():
                    s_ro_l[deg][sn].append((_inf_s(fts) - rmu) / rsd)
                for sn, fts in data["rn"][deg].items():
                    s_rn_l[deg][sn].append((_inf_s(fts) - rmu) / rsd)

        s_oof_rva = np.mean(s_rva_l, 0)
        sm, smu, ssd, sthr, sscale = _eval_pack(
            f"DINOv2S_v7_{tag}",
            s_oof_rva, s_oof_fva, fva_gens,
            np.mean(s_rte_l, 0), np.mean(s_oi_l, 0), np.mean(s_ste_l, 0), np.mean(s_ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in s_bl_l.items()},
            {k: np.mean(v, 0) for k, v in s_od_l.items()}, ood_names,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_ro_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_rn_l.items()},
        )
        s_oof_vec = np.r_[(s_oof_rva - smu) / ssd, (s_oof_fva - smu) / ssd]
        spear = float(spearmanr(s_oof_vec, dual_oof_vec)[0])
        dscore = 0.65 * sm["oof17_auc"] + 0.35 * spear
        sm["oof17_spearman_vs_dual"] = round(spear, 4)
        sm["distill_score"] = round(dscore, 4)
        sm["backbone_kind"] = bk_kind
        sm["w_kd"] = w_kd
        sm["w_feat"] = w_feat
        sm["fold_val_aucs"] = [round(x, 4) for x in s_aucs]
        _print_row(tag, sm, spear, dscore)
        student_rows.append(sm)
        student_packs.append((tag, dscore, sm, {
            "config": {
                "backbone_kind": bk_kind, "depth_mode": data["depth_mode"], "n_layers": data["n_layers"],
                "in_dim": data["in_dim"], "hidden": 384, "bn_dim": 192,
                "w_bce": 1.0, "w_kd": w_kd, "w_feat": w_feat, "lam_sadl": 0.1,
            },
            "soup_deltas": v5_soup_deltas if bk_kind == "soup8" else None,
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": s_states, "fold_mus": s_mus, "fold_sds": s_sds,
            "fold_real_val_stats": s_stats,
            "ens_real_val_mu": smu, "ens_real_val_sd": ssd,
            "threshold": sthr, "disp_scale": sscale,
            "winner_name": sm["name"],
        }))

    # Strict zero-leakage selection among v7 candidates (rows 2..9)
    v7_cands = [p for p in student_packs if not p[0].startswith("v5_ref")]
    _, best_ds, win_sm, win_ckpt = max(v7_cands, key=lambda p: p[1])
    torch.save(win_ckpt, OUT_STUDENT)
    print(f"\nSTUDENT v7 WINNER (by DScore among v7 rows): {win_sm['name']} | "
          f"OOF17={win_sm['oof17_auc']:.4f} | Spear={win_sm['oof17_spearman_vs_dual']:.4f} | DScore={best_ds:.4f}")

    print("\n=== Student v7 Probe Summary ===")
    for r in student_rows:
        ss = r["probes"]["site_samples"]
        uc = r["probes"]["user_cat"]
        print(
            f"{r['name'].replace('DINOv2S_v7_', ''):34s} | "
            f"rh={ss['real_homework.jpg']['prob']*100:4.1f}% rc={ss['real_camera.jpg']['prob']*100:4.1f}% "
            f"mj={ss['ai_midjourney.jpg']['prob']*100:4.1f}% st={ss['ai_street_diffusion.jpg']['prob']*100:4.1f}% | "
            f"catC={uc['user_cat_clean.png']['prob']*100:4.1f}%({uc['user_cat_clean.png']['pred']}) "
            f"catV={uc['user_cat_video_screenshot.png']['prob']*100:4.1f}%({uc['user_cat_video_screenshot.png']['pred']})",
            flush=True,
        )

    report = {
        "ijepa_ablation": ij_rows,
        "ijepa_winner": best_ij_met,
        "alpha_sweep": alpha_sweep,
        "teacher_comparison": {"ijepa_only": m_ij, "vjepa2_v4_only": m_vj, "dual_jepa_winner": m_dual},
        "student_ablation": student_rows,
        "student_winner": win_sm,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_DUAL_TEACHER}, {OUT_STUDENT}, {OUT_REPORT} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
