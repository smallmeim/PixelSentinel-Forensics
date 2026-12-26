#!/usr/bin/env python
"""v3 Distillation: Distill V-JEPA 2 (L8+L16+Surprise) 3-Fold Teacher into DINOv2-Small Student.

Strict leakage hygiene:
  - Uses exact same 3-Fold LGO split as v2 (SDXL & DALLE2 100% blind).
  - Each fold's student is distilled ONLY from the matching fold's V-JEPA 2 teacher
    (which never saw that fold's 5 held-out generators, SDXL, DALLE2, or OOD sets).
  - Selection & fusion alpha are chosen strictly by 3-fold OOF15 internal-unseen AUC.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from train_eval_jepa import BottleneckMLP, evaluate_model_scores, sadl_inspired_reg, safe_auc, set_seed  # noqa: E402
from train_jepa_lgo import LGO_FOLDS, _auc_pair, apply_norm as vj_apply_norm, infer_fold as vj_infer_fold, select_features as vj_select_features  # noqa: E402

VJEPA_CACHE = Path(r"D:\aigi\jepa_cache")
DINO_CACHE = VJEPA_CACHE / "dinov2_cache"
TEACHER_PATH = VJEPA_CACHE / "stream_a_surp_blockl2_oof.pt"
STREAM_B_PATH = VJEPA_CACHE / "stream_b_oof.pt"
OUT_CKPT = HERE / "best_jepa_v3_student.pt"
OUT_REPORT = HERE / "jepa_v3_distill_report.json"

SEED = 20261208

# (depth_mode, w_bce, w_kd, lam_sadl) — continuous direct-logit KD
GRID: List[Tuple[str, float, float, float]] = [
    ("L4_L8_L12", 0.0, 1.0, 0.1),
    ("L4_L8_L12", 0.15, 1.0, 0.1),
    ("L4_L8_L12", 0.35, 1.0, 0.1),
    ("L4_L8", 0.0, 1.0, 0.1),
    ("L4_L8", 0.15, 1.0, 0.1),
    ("L4_L8_L12", 1.0, 0.0, 0.1),  # no-KD reference
]


def dino_select(feats: torch.Tensor, depth_mode: str) -> torch.Tensor:
    f = feats.float()
    if depth_mode == "L4_L8":
        return f[:, :2304]
    if depth_mode == "L4_L8_L12":
        return f
    raise ValueError(f"Unknown depth_mode: {depth_mode}")


def dino_block_l2(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Z-score then L2-normalize each 384-d sub-block (mean, std, cls per layer)."""
    z = (x - mean) / std
    d = z.shape[1]
    assert d % 384 == 0
    parts = [F.normalize(z[:, i : i + 384], p=2, dim=1, eps=1e-6) for i in range(0, d, 384)]
    return torch.cat(parts, dim=1)


def compute_teacher_soft_scores(dev: torch.device) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Compute fold-aligned V-JEPA 2 teacher real_val-standardized z-scores for clean & aug."""
    teacher = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)
    v_clean = torch.load(VJEPA_CACHE / "genimage_clean.pt", map_location="cpu", weights_only=False)
    v_aug = torch.load(VJEPA_CACHE / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    cfg = teacher["config"]
    Xc = vj_select_features(v_clean["feats"], v_clean["surprise"], cfg["feat_mode"])
    Xa = vj_select_features(v_aug["feats"], v_aug["surprise"], cfg["feat_mode"])

    tz_clean, tz_aug = [], []
    for fi in range(3):
        st = teacher["fold_states"][fi]
        mu = teacher["fold_mus"][fi]
        sd = teacher["fold_sds"][fi]
        rmu, rsd = teacher["fold_real_val_stats"][fi]
        zc = (vj_infer_fold(st, mu, sd, Xc, cfg["feat_mode"], cfg["norm_mode"], dev) - rmu) / max(rsd, 1e-6)
        za = (vj_infer_fold(st, mu, sd, Xa, cfg["feat_mode"], cfg["norm_mode"], dev) - rmu) / max(rsd, 1e-6)
        tz_clean.append(zc.astype(np.float32))
        tz_aug.append(za.astype(np.float32))
    print("Computed fold-aligned V-JEPA 2 teacher soft scores (clean & aug).", flush=True)
    return tz_clean, tz_aug


def train_student_fold(
    X_tr_raw: torch.Tensor,
    y_tr: np.ndarray,
    z_teach_tr: np.ndarray,
    X_va_raw: torch.Tensor,
    y_va: np.ndarray,
    w_bce: float,
    w_kd: float,
    lam_sadl: float,
    dev: torch.device,
    epochs: int = 25,
    batch_size: int = 256,
    seed: int = SEED,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float]:
    set_seed(seed)
    mu = X_tr_raw.mean(dim=0)
    sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
    X_tr = dino_block_l2(X_tr_raw, mu, sd).to(dev)
    X_va = dino_block_l2(X_va_raw, mu, sd).to(dev)
    y_tr_g = torch.from_numpy(y_tr).float().to(dev)
    # Continuous direct-logit target from fold-aligned V-JEPA 2 teacher z-score (clamped to [-6, 10])
    zt_f_g = torch.clamp(torch.from_numpy(z_teach_tr).float().to(dev), -6.0, 10.0)

    model = BottleneckMLP(in_dim=X_tr.shape[1], hidden=384, bn_dim=192, dropout=0.35).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=dev)
        for b0 in range(0, len(X_tr), batch_size):
            bi = perm[b0 : b0 + batch_size]
            xb = X_tr[bi] + 0.02 * torch.randn_like(X_tr[bi])
            yb = y_tr_g[bi]
            opt.zero_grad()
            logit, z = model(xb)
            loss = logit.new_tensor(0.0)
            if w_bce > 0.0:
                loss = loss + w_bce * F.binary_cross_entropy_with_logits(logit, yb)
            if w_kd > 0.0:
                loss = loss + w_kd * F.smooth_l1_loss(logit, zt_f_g[bi])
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
def infer_student_fold(
    state: Dict[str, torch.Tensor],
    mu: torch.Tensor,
    sd: torch.Tensor,
    X_raw: torch.Tensor,
    dev: torch.device,
) -> np.ndarray:
    m = BottleneckMLP(in_dim=X_raw.shape[1], hidden=384, bn_dim=192, dropout=0.35).to(dev)
    m.load_state_dict(state)
    m.eval()
    Xn = dino_block_l2(X_raw, mu, sd)
    outs = []
    for i in range(0, len(Xn), 1024):
        lg, _ = m(Xn[i : i + 1024].to(dev))
        outs.append(lg.cpu().numpy())
    return np.concatenate(outs)


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v3 DINOv2-Small Distillation (3-Fold LGO) on {dev}", flush=True)

    tz_clean, tz_aug = compute_teacher_soft_scores(dev)

    teacher_ckpt = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)
    t_rva = teacher_ckpt["oof_real_val_z"].astype(np.float64)
    t_fva = teacher_ckpt["oof_fake_seen_val_z"].astype(np.float64)
    t_mu, t_sd = float(np.mean(t_rva)), max(float(np.std(t_rva)), 1e-6)
    t_oof_vec = np.concatenate([(t_rva - t_mu) / t_sd, (t_fva - t_mu) / t_sd])

    clean = torch.load(DINO_CACHE / "genimage_clean.pt", map_location="cpu", weights_only=False)
    aug = torch.load(DINO_CACHE / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    ood = torch.load(DINO_CACHE / "ood_clean.pt", map_location="cpu", weights_only=False)
    rob = torch.load(DINO_CACHE / "robust_test.pt", map_location="cpu", weights_only=False)

    splits = np.array(clean["splits"])
    gens = np.array(clean["generators"])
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
    ood_keys = [k for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in ood]
    ood_names = {k: ood[k]["names"] for k in ood_keys}
    g_ste = [str(gens[i]) for i in idx_ste]
    g_ute = [str(gens[i]) for i in idx_ute]

    ablation: List[Dict[str, Any]] = []
    packs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    print(f"\n{'Config':32s} | {'OOF15':>6s} | {'Spear':>6s} | {'DScore':>6s} | {'SDXL':>6s} | {'DALLE2':>6s} | {'UNSEEN':>6s} | {'jpg75':>6s} | {'hwFPR':>6s} | {'hrFPR':>6s} | {'joyTPR':>6s}")
    print("-" * 126)

    for depth_mode, w_bce, w_kd, lam_sadl in GRID:
        X_all = dino_select(clean["feats"], depth_mode)
        X_aug = dino_select(aug["feats"], depth_mode)

        fold_states, fold_mus, fold_sds, fold_stats, fold_aucs = [], [], [], [], []
        rva_z_list = []
        oof_fva_z = np.zeros(len(idx_fva), dtype=np.float64)
        rte_z_list, ste_z_list, ute_z_list = [], [], []
        ood_z_lists = {k: [] for k in ood_keys}
        rob_z_lists = {deg: {sn: [] for sn in dmap} for deg, dmap in rob.items()}

        for fi, held_gens in enumerate(LGO_FOLDS):
            tr_f_c = idx_ftr[~np.isin(gens[idx_ftr], held_gens)]
            tr_f_a = aug_ftr[~np.isin(aug_gens[aug_ftr], held_gens)]
            X_tr_raw = torch.cat([X_all[idx_rtr], X_aug[aug_rtr], X_all[tr_f_c], X_aug[tr_f_a]], dim=0)
            y_tr_f = np.concatenate([
                np.zeros(len(idx_rtr) + len(aug_rtr), np.float32),
                np.ones(len(tr_f_c) + len(tr_f_a), np.float32),
            ])
            zt_f = np.concatenate([
                tz_clean[fi][idx_rtr], tz_aug[fi][aug_rtr], tz_clean[fi][tr_f_c], tz_aug[fi][tr_f_a]
            ])
            va_f_mask = np.isin(gens[idx_fva], held_gens)
            va_f_idx = idx_fva[va_f_mask]
            X_va_raw = torch.cat([X_all[idx_rva], X_all[va_f_idx]], dim=0)
            y_va_f = np.concatenate([np.zeros(len(idx_rva)), np.ones(len(va_f_idx))])

            st, mu, sd, b_auc = train_student_fold(
                X_tr_raw, y_tr_f, zt_f, X_va_raw, y_va_f,
                w_bce=w_bce, w_kd=w_kd, lam_sadl=lam_sadl, dev=dev, epochs=25, batch_size=256, seed=SEED + fi * 17,
            )
            fold_states.append(st); fold_mus.append(mu); fold_sds.append(sd); fold_aucs.append(b_auc)

            rva_raw = infer_student_fold(st, mu, sd, X_all[idx_rva], dev)
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            fold_stats.append((rmu, rsd))
            rva_z_list.append((rva_raw - rmu) / rsd)
            oof_fva_z[va_f_mask] = (infer_student_fold(st, mu, sd, X_all[va_f_idx], dev) - rmu) / rsd
            rte_z_list.append((infer_student_fold(st, mu, sd, X_all[idx_rte], dev) - rmu) / rsd)
            ste_z_list.append((infer_student_fold(st, mu, sd, X_all[idx_ste], dev) - rmu) / rsd)
            ute_z_list.append((infer_student_fold(st, mu, sd, X_all[idx_ute], dev) - rmu) / rsd)
            for k in ood_keys:
                ood_z_lists[k].append((infer_student_fold(st, mu, sd, dino_select(ood[k]["feats"], depth_mode), dev) - rmu) / rsd)
            for deg, dmap in rob.items():
                for sn, d in dmap.items():
                    rob_z_lists[deg][sn].append((infer_student_fold(st, mu, sd, dino_select(d["feats"], depth_mode), dev) - rmu) / rsd)

        oof_rva_z = np.mean(rva_z_list, axis=0)
        oof15 = _auc_pair(oof_fva_z, oof_rva_z)
        s_mu, s_sd = float(np.mean(oof_rva_z)), max(float(np.std(oof_rva_z)), 1e-6)
        s_oof_vec = np.concatenate([(oof_rva_z - s_mu) / s_sd, (oof_fva_z - s_mu) / s_sd])
        oof15_spearman = float(spearmanr(s_oof_vec, t_oof_vec)[0])
        distill_score = 0.65 * oof15 + 0.35 * oof15_spearman

        rte_z = np.mean(rte_z_list, axis=0)
        ste_z = np.mean(ste_z_list, axis=0)
        ute_z = np.mean(ute_z_list, axis=0)
        ood_z = {k: np.mean(v, axis=0) for k, v in ood_z_lists.items()}
        rob_z = {deg: {sn: np.mean(v, axis=0) for sn, v in dmap.items()} for deg, dmap in rob_z_lists.items()}

        thr_q95 = float(np.quantile(oof_rva_z, 0.95))
        gu = gens[idx_ute]
        a_sd = _auc_pair(ute_z[gu == "SDXL"], rte_z)
        a_dl = _auc_pair(ute_z[gu == "DALLE2"], rte_z)
        unseen = 0.5 * (a_sd + a_dl)
        jpg75 = 0.5 * (
            _auc_pair(rob_z["jpeg75"]["SDXL"], rob_z["jpeg75"]["real_test"])
            + _auc_pair(rob_z["jpeg75"]["DALLE2"], rob_z["jpeg75"]["real_test"])
        )
        hw_fpr = float(np.mean(ood_z["handwriting_99"] >= thr_q95))
        hr_fpr = float(np.mean(ood_z["real_highres"] >= thr_q95))
        joy_tpr = float(np.mean(ood_z["joycn_modern_ai"] >= thr_q95))

        name = f"{depth_mode}|bce={w_bce}|kd={w_kd}|s={lam_sadl}"
        print(f"{name:32s} | {oof15:6.4f} | {oof15_spearman:6.4f} | {distill_score:6.4f} | {a_sd:6.4f} | {a_dl:6.4f} | {unseen:6.4f} | {jpg75:6.4f} | {hw_fpr:6.3f} | {hr_fpr:6.3f} | {joy_tpr:6.3f}", flush=True)

        row = {
            "depth_mode": depth_mode, "w_bce": w_bce, "w_kd": w_kd, "lam_sadl": lam_sadl,
            "in_dim": int(X_all.shape[1]),
            "fold_val_aucs": [round(x, 4) for x in fold_aucs],
            "oof15_auc": round(oof15, 4),
            "oof15_spearman": round(oof15_spearman, 4),
            "distill_score": round(distill_score, 4),
            "blind_sdxl_auc": round(a_sd, 4), "blind_dalle2_auc": round(a_dl, 4),
            "blind_unseen_mean_auc": round(unseen, 4), "blind_jpeg75_unseen_auc": round(jpg75, 4),
            "blind_hw_fpr_q95": round(hw_fpr, 4), "blind_hr_fpr_q95": round(hr_fpr, 4),
            "blind_joy_tpr_q95": round(joy_tpr, 4),
        }
        ablation.append(row)
        packs.append((row, {
            "config": {"depth_mode": depth_mode, "n_layers": 8 if depth_mode == "L4_L8" else 12,
                       "w_bce": w_bce, "w_kd": w_kd, "lam_sadl": lam_sadl, "in_dim": int(X_all.shape[1]),
                       "hidden": 384, "bn_dim": 192, "kd_mode": "continuous_smooth_l1_logit"},
            "lgo_folds": LGO_FOLDS,
            "fold_states": fold_states, "fold_mus": fold_mus, "fold_sds": fold_sds,
            "fold_real_val_stats": fold_stats,
            "oof_real_val_z": oof_rva_z.astype(np.float32),
            "oof_fake_seen_val_z": oof_fva_z.astype(np.float32),
            "real_test_z": rte_z.astype(np.float32),
            "fake_seen_test_z": ste_z.astype(np.float32),
            "fake_unseen_test_z": ute_z.astype(np.float32),
            "ood_z": {k: v.astype(np.float32) for k, v in ood_z.items()},
            "rob_z": {deg: {sn: v.astype(np.float32) for sn, v in dmap.items()} for deg, dmap in rob_z.items()},
        }))

    # Zero-leakage selection rule: among w_kd > 0 ONLY, pick max distill_score = 0.65 * OOF15_AUC + 0.35 * OOF15_Spearman
    kd_packs = [p for p in packs if p[0]["w_kd"] > 0.0]
    win_row, win_pack = max(kd_packs, key=lambda p: p[0]["distill_score"])
    pick_note = (
        f"Selected among w_kd > 0 strictly by distill_score = 0.65*OOF15_AUC + 0.35*OOF15_Spearman: "
        f"{win_row['depth_mode']}|bce={win_row['w_bce']}|kd={win_row['w_kd']}|s={win_row['lam_sadl']} "
        f"(OOF15={win_row['oof15_auc']:.4f}, Spearman={win_row['oof15_spearman']:.4f}, distill_score={win_row['distill_score']:.4f})."
    )

    # Evaluate winning student standalone via standard pipeline
    a_mu, a_sd = float(np.mean(win_pack["oof_real_val_z"])), max(float(np.std(win_pack["oof_real_val_z"])), 1e-6)
    def _rs(arr): return (arr.astype(np.float64) - a_mu) / a_sd
    y_oof = np.concatenate([np.zeros(len(win_pack["oof_real_val_z"])), np.ones(len(win_pack["oof_fake_seen_val_z"]))])
    res_win = evaluate_model_scores(
        f"DINOv2S_{win_row['depth_mode']}_bce{win_row['w_bce']}_kd{win_row['w_kd']}_s{win_row['lam_sadl']}_cKD",
        np.concatenate([_rs(win_pack["oof_real_val_z"]), _rs(win_pack["oof_fake_seen_val_z"])]), y_oof,
        _rs(win_pack["real_test_z"]), _rs(win_pack["fake_seen_test_z"]), g_ste,
        _rs(win_pack["fake_unseen_test_z"]), g_ute,
        {k: (_rs(v), ood_names[k]) for k, v in win_pack["ood_z"].items()},
        {deg: {sn: _rs(v) for sn, v in dmap.items()} for deg, dmap in win_pack["rob_z"].items()},
        is_logit=False,
    )

    # Check hypothetical late fusion with existing Stream B (HF SRM+NPR) strictly on OOF15
    fusion_check = None
    if STREAM_B_PATH.exists():
        sb = torch.load(STREAM_B_PATH, map_location="cpu", weights_only=False)
        b_mu, b_sd = float(np.mean(sb["oof_real_val_z"])), max(float(np.std(sb["oof_real_val_z"])), 1e-6)
        def _bs(arr): return (arr.astype(np.float64) - b_mu) / b_sd
        best_al, best_f_oof = 1.0, -1.0
        for al in [round(x * 0.05, 2) for x in range(21)]:
            sv = np.concatenate([
                al * _rs(win_pack["oof_real_val_z"]) + (1 - al) * _bs(sb["oof_real_val_z"]),
                al * _rs(win_pack["oof_fake_seen_val_z"]) + (1 - al) * _bs(sb["oof_fake_seen_val_z"]),
            ])
            av = safe_auc(y_oof, sv)
            if av > best_f_oof:
                best_f_oof, best_al = av, al
        fusion_check = evaluate_model_scores(
            f"Check_Fusion_alpha{best_al:.2f}_with_StreamB",
            np.concatenate([
                best_al * _rs(win_pack["oof_real_val_z"]) + (1 - best_al) * _bs(sb["oof_real_val_z"]),
                best_al * _rs(win_pack["oof_fake_seen_val_z"]) + (1 - best_al) * _bs(sb["oof_fake_seen_val_z"]),
            ]), y_oof,
            best_al * _rs(win_pack["real_test_z"]) + (1 - best_al) * _bs(sb["real_test_z"]),
            best_al * _rs(win_pack["fake_seen_test_z"]) + (1 - best_al) * _bs(sb["fake_seen_test_z"]), g_ste,
            best_al * _rs(win_pack["fake_unseen_test_z"]) + (1 - best_al) * _bs(sb["fake_unseen_test_z"]), g_ute,
            {k: (best_al * _rs(win_pack["ood_z"][k]) + (1 - best_al) * _bs(sb["ood_z"][k]), ood_names[k]) for k in ood_keys},
            {deg: {sn: best_al * _rs(win_pack["rob_z"][deg][sn]) + (1 - best_al) * _bs(sb["rob_z"][deg][sn]) for sn in dmap} for deg, dmap in win_pack["rob_z"].items()},
            is_logit=False,
        )
        print(
            f"\nFusion check w/ existing Stream B (alpha_dino={best_al:.2f}): "
            f"OOF15={fusion_check['val_auc']:.4f} (vs Dino alone {res_win['val_auc']:.4f}) | "
            f"UNSEEN={fusion_check['unseen_mean_auc']:.4f} (vs {res_win['unseen_mean_auc']:.4f}) | "
            f"hwFPR={fusion_check['ood']['handwriting_99']['fpr_at_thr']:.4f} (vs {res_win['ood']['handwriting_99']['fpr_at_thr']:.4f})",
            flush=True,
        )

    win_pack["ens_real_val_mu"] = a_mu
    win_pack["ens_real_val_sd"] = a_sd
    win_pack["threshold"] = float(res_win["threshold"])
    win_pack["disp_scale"] = float(res_win["disp_scale"])
    win_pack["winner_name"] = res_win["name"]
    torch.save(win_pack, OUT_CKPT)

    report = {
        "pick_note": pick_note,
        "ablation": ablation,
        "student_result": res_win,
        "fusion_check_with_stream_b": fusion_check,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWINNER: {res_win['name']} | {pick_note}")
    print(f"  OOF15={res_win['val_auc']:.4f} | seen={res_win['seen_mean_auc']:.4f} | "
          f"UNSEEN={res_win['unseen_mean_auc']:.4f} | rtFPR={res_win['real_test_fpr']:.4f} | "
          f"hwFPR={res_win['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
          f"hrFPR={res_win['ood']['real_highres']['fpr_at_thr']:.4f} | "
          f"jpg75={res_win['robustness']['jpeg75']['unseen_mean_auc']:.4f}")
    print(f"Saved {OUT_CKPT} & {OUT_REPORT} in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
