#!/usr/bin/env python
"""v4 Pipeline: Train V-JEPA 2 Teacher (3-Fold LGO-17) + Continuous-Logit Distill to DINOv2-Small.

Adds modern 2026 generators (QwenImage + GPTImage25) and resolution-matched real photos
(OpenImages_HR + DailyBench_Real512) while keeping SDXL, DALLE2, GPT-Image2, NanoBanana2,
joycn_modern_ai, real_highres, handwriting_99, site_samples, and both user cat photos 100% blind.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
for p in (PARENT, V3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP, calibrate_threshold_on_val, sadl_inspired_reg, set_seed, to_prob_centered  # noqa: E402
from train_jepa_lgo import apply_norm as vj_apply_norm, select_features as vj_select_features  # noqa: E402
from train_distill_v3 import dino_block_l2, dino_select  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DINO_OLD = CACHE_DIR / "dinov2_cache"
DELTA_DIR = CACHE_DIR / "v4_delta"

OUT_TEACHER = HERE / "best_jepa_v4_teacher.pt"
OUT_STUDENT = HERE / "best_jepa_v4_student.pt"
OUT_REPORT = HERE / "jepa_v4_report.json"

SEED = 20261228

# Strict 3-Fold LGO-17 partition (cross-modern-generator OOF validation!)
LGO_FOLDS_17: List[List[str]] = [
    ["ADM", "Midjourney", "BigGAN", "StyleGAN", "VQDM", "QwenImage"],
    ["GLIDE", "SD14", "CycleGAN", "StyleGAN2", "WhichFaceIsReal", "GPTImage25"],
    ["SD15", "Wukong", "GauGAN", "ProGAN", "StarGAN"],
]

# (depth_mode, w_bce, w_kd) — all block_l2, lam_sadl=0.1
STUDENT_GRID: List[Tuple[str, float, float]] = [
    ("L4_L8_L12", 0.0, 1.0),
    ("L4_L8_L12", 0.35, 1.0),
    ("L4_L8_L12", 1.0, 0.75),
    ("L4_L8_L12", 1.0, 0.50),
    ("L4_L8_L12", 1.0, 0.25),
    ("L4_L8", 1.0, 0.50),
    ("L4_L8", 0.35, 1.0),
    ("L4_L8_L12", 1.0, 0.0),  # no-KD reference
]


def _auc_pair(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def _train_fold_mlp(
    X_tr_n: torch.Tensor,
    y_tr: np.ndarray,
    z_teach_tr: np.ndarray | None,
    X_va_n: torch.Tensor,
    y_va: np.ndarray,
    w_bce: float,
    w_kd: float,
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
            if w_kd > 0.0 and zt_g is not None:
                loss = loss + w_kd * F.smooth_l1_loss(logit, zt_g[bi])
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
    return best_state, best_auc


@torch.no_grad()
def _infer_mlp(state: Dict[str, torch.Tensor], X_n: torch.Tensor, dev: torch.device) -> np.ndarray:
    m = BottleneckMLP(in_dim=X_n.shape[1], hidden=384, bn_dim=192, dropout=0.35).to(dev)
    m.load_state_dict(state)
    m.eval()
    outs = []
    for i in range(0, len(X_n), 1024):
        lg, _ = m(X_n[i : i + 1024].to(dev))
        outs.append(lg.cpu().numpy())
    return np.concatenate(outs)


def _eval_pack(
    label: str,
    oof_rva_z: np.ndarray,
    oof_fva_z: np.ndarray,
    fva_gens: np.ndarray,
    rte_gen_z: np.ndarray,
    oi_test_z: np.ndarray,
    ste_z: np.ndarray,
    ute_z: np.ndarray,
    ute_gens: np.ndarray,
    blind_z: Dict[str, np.ndarray],
    ood_z: Dict[str, np.ndarray],
    ood_names: Dict[str, List[str]],
    rob_old_z: Dict[str, Dict[str, np.ndarray]],
    rob_v4_z: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[Dict[str, Any], float, float, float, float]:
    a_mu = float(np.mean(oof_rva_z))
    a_sd = max(float(np.std(oof_rva_z)), 1e-6)
    def _rs(arr): return (arr.astype(np.float64) - a_mu) / a_sd

    rva = _rs(oof_rva_z)
    fva = _rs(oof_fva_z)
    y_oof = np.r_[np.zeros(len(rva)), np.ones(len(fva))]
    s_oof = np.r_[rva, fva]
    thr = calibrate_threshold_on_val(y_oof, s_oof, max_fpr=0.05)
    disp_scale = 1.0

    rte_g = _rs(rte_gen_z)
    oi_te = _rs(oi_test_z)
    ste = _rs(ste_z)
    ute = _rs(ute_z)
    bz = {k: _rs(v) for k, v in blind_z.items()}
    oz = {k: _rs(v) for k, v in ood_z.items()}

    a_sdxl = _auc_pair(ute[ute_gens == "SDXL"], rte_g)
    a_dalle2 = _auc_pair(ute[ute_gens == "DALLE2"], rte_g)
    a_gpt2_oi = _auc_pair(bz["GPT-Image2"], oi_te)
    a_gpt2_rt = _auc_pair(bz["GPT-Image2"], rte_g)
    a_nb2_oi = _auc_pair(bz["NanoBanana2"], oi_te)
    a_nb2_rt = _auc_pair(bz["NanoBanana2"], rte_g)
    a_qwen_oof = _auc_pair(fva[fva_gens == "QwenImage"], rva)
    a_gi25_oof = _auc_pair(fva[fva_gens == "GPTImage25"], rva)

    def _rpair(dmap_old, dmap_v4):
        return {
            "sdxl_vs_real_test": round(_auc_pair(_rs(dmap_old["SDXL"]), _rs(dmap_old["real_test"])), 4),
            "dalle2_vs_real_test": round(_auc_pair(_rs(dmap_old["DALLE2"]), _rs(dmap_old["real_test"])), 4),
            "legacy_unseen_mean": round(0.5 * (
                _auc_pair(_rs(dmap_old["SDXL"]), _rs(dmap_old["real_test"]))
                + _auc_pair(_rs(dmap_old["DALLE2"]), _rs(dmap_old["real_test"]))
            ), 4),
            "gpt_image2_vs_oi_hr": round(_auc_pair(_rs(dmap_v4["GPT-Image2"]), _rs(dmap_v4["OpenImages_HR_test"])), 4),
            "nanobanana2_vs_oi_hr": round(_auc_pair(_rs(dmap_v4["NanoBanana2"]), _rs(dmap_v4["OpenImages_HR_test"])), 4),
            "modern_blind_mean_vs_oi": round(0.5 * (
                _auc_pair(_rs(dmap_v4["GPT-Image2"]), _rs(dmap_v4["OpenImages_HR_test"]))
                + _auc_pair(_rs(dmap_v4["NanoBanana2"]), _rs(dmap_v4["OpenImages_HR_test"]))
            ), 4),
        }

    probes = {}
    for grp in ("site_samples", "user_cat"):
        if grp in oz:
            probs = to_prob_centered(oz[grp], thr, disp_scale)
            probes[grp] = {
                nm: {"z": round(float(sc), 4), "prob": round(float(pr), 4), "pred": "AI" if sc >= thr else "REAL"}
                for nm, sc, pr in zip(ood_names[grp], oz[grp], probs)
            }

    metrics = {
        "name": label,
        "threshold": round(float(thr), 6),
        "disp_scale": disp_scale,
        "oof17_auc": round(_auc_pair(fva, rva), 4),
        "oof_qwenimage_auc": round(a_qwen_oof, 4),
        "oof_gptimage25_auc": round(a_gi25_oof, 4),
        "seen17_vs_all_real_auc": round(_auc_pair(ste, np.r_[rte_g, oi_te]), 4),
        "real_val_fpr": round(float(np.mean(rva >= thr)), 4),
        "real_test_fpr": round(float(np.mean(rte_g >= thr)), 4),
        "openimages_hr_test_fpr": round(float(np.mean(oi_te >= thr)), 4),
        "sdxl_auc": round(a_sdxl, 4),
        "dalle2_auc": round(a_dalle2, 4),
        "legacy_unseen_mean_auc": round(0.5 * (a_sdxl + a_dalle2), 4),
        "gpt_image2_vs_oi_hr_auc": round(a_gpt2_oi, 4),
        "gpt_image2_vs_real_test_auc": round(a_gpt2_rt, 4),
        "gpt_image2_tpr": round(float(np.mean(bz["GPT-Image2"] >= thr)), 4),
        "nanobanana2_vs_oi_hr_auc": round(a_nb2_oi, 4),
        "nanobanana2_vs_real_test_auc": round(a_nb2_rt, 4),
        "nanobanana2_tpr": round(float(np.mean(bz["NanoBanana2"] >= thr)), 4),
        "modern_blind_mean_vs_oi_auc": round(0.5 * (a_gpt2_oi + a_nb2_oi), 4),
        "handwriting_99_fpr": round(float(np.mean(oz["handwriting_99"] >= thr)), 4),
        "real_highres_fpr": round(float(np.mean(oz["real_highres"] >= thr)), 4),
        "joycn_modern_ai_tpr": round(float(np.mean(oz["joycn_modern_ai"] >= thr)), 4),
        "robustness": {deg: _rpair(rob_old_z[deg], rob_v4_z[deg]) for deg in ("jpeg75", "resize512_jpeg80")},
        "probes": probes,
    }
    return metrics, a_mu, a_sd, float(thr), disp_scale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-only", type=str, default="", help="Optional single config 'DEPTH|w_bce|w_kd', e.g. L4_L8_L12|1.0|0.5")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v4 Modern Multi-Generator Pipeline (3-Fold LGO-17) on {dev} ===", flush=True)

    # ---------- Load V-JEPA 2 old + v4 delta ----------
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

    print(f"Combined counts: real_tr={len(idx_rtr)}, fake_tr={len(idx_ftr)}, real_val={len(idx_rva)}, "
          f"fake_val={len(idx_fva)}, real_test(GenImage)={len(idx_rte_gen)}, OpenImages_HR_test={len(idx_oi_te)}, "
          f"seen_test={len(idx_ste)}, legacy_unseen={len(idx_ute)}")

    ood_keys = [k for k in ("handwriting_99", "real_highres", "joycn_modern_ai", "site_samples", "user_cat") if k in vj_ood]
    ood_names = {k: vj_ood[k]["names"] for k in ood_keys}
    blind_keys = list(vj_blind.keys())
    fva_gens = gens[idx_fva]
    ute_gens = gens[idx_ute]

    # ---------- STAGE A: Train or reuse v4 V-JEPA 2 Teacher (L8_L16_surp | block_l2 | s=0.1) ----------
    print("\n--- Stage A: V-JEPA 2 v4 Teacher (L8_L16_surp | block_l2 | s=0.1) ---", flush=True)
    X_vj_c = torch.cat([
        vj_select_features(vj_c_old["feats"], vj_c_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_c_new["feats"], vj_c_new["surprise"], "L8_L16_surp"),
    ], dim=0)
    X_vj_a = torch.cat([
        vj_select_features(vj_a_old["feats"], vj_a_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_a_new["feats"], vj_a_new["surprise"], "L8_L16_surp"),
    ], dim=0)

    tz_clean, tz_aug = [], []
    t_rva_l, t_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)

    if OUT_TEACHER.exists():
        print(f"Reusing existing teacher checkpoint: {OUT_TEACHER}", flush=True)
        tck = torch.load(OUT_TEACHER, map_location="cpu", weights_only=False)
        t_metrics = tck["metrics"]
        t_mu = float(tck["ens_real_val_mu"])
        t_sd = max(float(tck["ens_real_val_sd"]), 1e-6)
        for fi, held in enumerate(LGO_FOLDS_17):
            st = tck["fold_states"][fi]
            mu = tck["fold_mus"][fi]
            sd = tck["fold_sds"][fi]
            rmu, rsd = tck["fold_real_val_stats"][fi]
            zc_all = (_infer_mlp(st, vj_apply_norm(X_vj_c, mu, sd, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
            za_all = (_infer_mlp(st, vj_apply_norm(X_vj_a, mu, sd, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
            tz_clean.append(zc_all.astype(np.float32))
            tz_aug.append(za_all.astype(np.float32))
            va_mask = np.isin(gens[idx_fva], held)
            t_rva_l.append(zc_all[idx_rva])
            t_oof_fva[va_mask] = zc_all[idx_fva[va_mask]]
        t_oof_rva = np.mean(t_rva_l, axis=0)
        t_oof_vec = np.r_[(t_oof_rva - t_mu) / t_sd, (t_oof_fva - t_mu) / t_sd]
        print("Reused Teacher v4 OOF17:", t_metrics["oof17_auc"], flush=True)
    else:
        t_states, t_mus, t_sds, t_stats, t_aucs = [], [], [], [], []
        t_rte_l, t_oi_l, t_ste_l, t_ute_l = [], [], [], []
        t_blind_l = {k: [] for k in blind_keys}
        t_ood_l = {k: [] for k in ood_keys}
        t_rold_l = {d: {s: [] for s in vj_rob_old[d]} for d in ("jpeg75", "resize512_jpeg80")}
        t_rv4_l = {d: {s: [] for s in vj_rob_new[d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([X_vj_c[idx_rtr], X_vj_a[aug_rtr], X_vj_c[tr_fc], X_vj_a[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([X_vj_c[idx_rva], X_vj_c[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp(
                vj_apply_norm(X_tr_raw, mu, sd, "L8_L16_surp", "block_l2"), y_tr, None,
                vj_apply_norm(X_va_raw, mu, sd, "L8_L16_surp", "block_l2"), y_va,
                w_bce=1.0, w_kd=0.0, lam_sadl=0.1, dev=dev, epochs=25, batch_size=256, seed=SEED + fi * 31,
            )
            t_states.append(st); t_mus.append(mu); t_sds.append(sd); t_aucs.append(bauc)

            def _inf_vj(Xr):
                return _infer_mlp(st, vj_apply_norm(Xr, mu, sd, "L8_L16_surp", "block_l2"), dev)

            rva_raw = _inf_vj(X_vj_c[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            t_stats.append((rmu, rsd))
            print(f"  Teacher Fold {fi} held={held}: val_auc={bauc:.4f}", flush=True)

            zc_all = (_inf_vj(X_vj_c) - rmu) / rsd
            za_all = (_inf_vj(X_vj_a) - rmu) / rsd
            tz_clean.append(zc_all.astype(np.float32))
            tz_aug.append(za_all.astype(np.float32))

            t_rva_l.append(zc_all[idx_rva])
            t_oof_fva[va_mask] = zc_all[va_idx]
            t_rte_l.append(zc_all[idx_rte_gen])
            t_oi_l.append(zc_all[idx_oi_te])
            t_ste_l.append(zc_all[idx_ste])
            t_ute_l.append(zc_all[idx_ute])
            for k in blind_keys:
                Xb = vj_select_features(vj_blind[k]["feats"], vj_blind[k]["surprise"], "L8_L16_surp")
                t_blind_l[k].append((_inf_vj(Xb) - rmu) / rsd)
            for k in ood_keys:
                Xo = vj_select_features(vj_ood[k]["feats"], vj_ood[k]["surprise"], "L8_L16_surp")
                t_ood_l[k].append((_inf_vj(Xo) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, d in vj_rob_old[deg].items():
                    Xr = vj_select_features(d["feats"], d["surprise"], "L8_L16_surp")
                    t_rold_l[deg][sn].append((_inf_vj(Xr) - rmu) / rsd)
                for sn, d in vj_rob_new[deg].items():
                    Xr = vj_select_features(d["feats"], d["surprise"], "L8_L16_surp")
                    t_rv4_l[deg][sn].append((_inf_vj(Xr) - rmu) / rsd)

        t_oof_rva = np.mean(t_rva_l, axis=0)
        t_metrics, t_mu, t_sd, t_thr, t_sc = _eval_pack(
            "VJEPA2_v4_Teacher_LGO17",
            t_oof_rva, t_oof_fva, fva_gens,
            np.mean(t_rte_l, 0), np.mean(t_oi_l, 0), np.mean(t_ste_l, 0), np.mean(t_ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in t_blind_l.items()},
            {k: np.mean(v, 0) for k, v in t_ood_l.items()}, ood_names,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in t_rold_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in t_rv4_l.items()},
        )
        print("Teacher v4 metrics:", json.dumps({k: v for k, v in t_metrics.items() if k not in ("robustness", "probes")}, ensure_ascii=False))
        print("Teacher v4 probes:", json.dumps(t_metrics["probes"], ensure_ascii=False))

        t_oof_vec = np.r_[(t_oof_rva - t_mu) / t_sd, (t_oof_fva - t_mu) / t_sd]
        torch.save({
            "config": {"feat_mode": "L8_L16_surp", "norm_mode": "block_l2", "in_dim": 4110, "hidden": 384, "bn_dim": 192, "lam_sadl": 0.1},
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": t_states, "fold_mus": t_mus, "fold_sds": t_sds, "fold_real_val_stats": t_stats,
            "ens_real_val_mu": t_mu, "ens_real_val_sd": t_sd, "threshold": t_thr, "disp_scale": t_sc,
            "metrics": t_metrics,
        }, OUT_TEACHER)
    del X_vj_c, X_vj_a, vj_c_old, vj_a_old, vj_c_new, vj_a_new, vj_ood, vj_blind, vj_rob_old, vj_rob_new

    # ---------- STAGE B: Continuous-Logit Distillation to DINOv2-Small v4 Student ----------
    print("\n--- Stage B: DINOv2-Small v4 Student Distillation (block_l2 | s=0.1) ---", flush=True)
    dn_c_old = torch.load(DINO_OLD / "genimage_clean.pt", map_location="cpu", weights_only=False)
    dn_a_old = torch.load(DINO_OLD / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    dn_ood = torch.load(DINO_OLD / "ood_clean.pt", map_location="cpu", weights_only=False)
    dn_rob_old = torch.load(DINO_OLD / "robust_test.pt", map_location="cpu", weights_only=False)

    dn_c_new = torch.load(DELTA_DIR / "dino_v4_clean.pt", map_location="cpu", weights_only=False)
    dn_a_new = torch.load(DELTA_DIR / "dino_v4_train_aug.pt", map_location="cpu", weights_only=False)
    dn_blind = torch.load(DELTA_DIR / "dino_v4_blind.pt", map_location="cpu", weights_only=False)
    dn_rob_new = torch.load(DELTA_DIR / "dino_v4_robust.pt", map_location="cpu", weights_only=False)

    # Sanity check exact row alignment
    assert list(dn_c_old["splits"]) + list(dn_c_new["splits"]) == list(splits)
    assert list(dn_a_old["splits"]) + list(dn_a_new["splits"]) == list(aug_splits)

    X_dn_c_full = torch.cat([dn_c_old["feats"].float(), dn_c_new["feats"].float()], dim=0)
    X_dn_a_full = torch.cat([dn_a_old["feats"].float(), dn_a_new["feats"].float()], dim=0)

    ablation_rows = []
    packs = []
    print(f"\n{'Config':30s} | {'OOF17':>6s} | {'Spear':>6s} | {'DScore':>6s} | {'QwenO':>6s} | {'GI25O':>6s} | {'GPT2':>6s} | {'NB2':>6s} | {'SDXL':>6s} | {'DL2':>6s} | {'hwFPR':>5s} | {'hrFPR':>5s} | {'oiFPR':>5s} | {'joy':>5s}")
    print("-" * 142)

    active_grid = STUDENT_GRID
    if args.config_only:
        dm_s, wb_s, wk_s = args.config_only.split("|")
        active_grid = [(dm_s.strip(), float(wb_s), float(wk_s))]
        print(f"Running --config-only: {active_grid}", flush=True)

    for depth_mode, w_bce, w_kd in active_grid:
        X_dn_c = dino_select(X_dn_c_full, depth_mode)
        X_dn_a = dino_select(X_dn_a_full, depth_mode)
        in_dim = int(X_dn_c.shape[1])
        n_layers = 8 if depth_mode == "L4_L8" else 12

        s_states, s_mus, s_sds, s_stats, s_aucs = [], [], [], [], []
        s_rva_l, s_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        s_rte_l, s_oi_l, s_ste_l, s_ute_l = [], [], [], []
        s_blind_l = {k: [] for k in blind_keys}
        s_ood_l = {k: [] for k in ood_keys}
        s_rold_l = {d: {s: [] for s in dn_rob_old[d]} for d in ("jpeg75", "resize512_jpeg80")}
        s_rv4_l = {d: {s: [] for s in dn_rob_new[d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([X_dn_c[idx_rtr], X_dn_a[aug_rtr], X_dn_c[tr_fc], X_dn_a[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            zt_tr = np.r_[tz_clean[fi][idx_rtr], tz_aug[fi][aug_rtr], tz_clean[fi][tr_fc], tz_aug[fi][tr_fa]]
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([X_dn_c[idx_rva], X_dn_c[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp(
                dino_block_l2(X_tr_raw, mu, sd), y_tr, zt_tr,
                dino_block_l2(X_va_raw, mu, sd), y_va,
                w_bce=w_bce, w_kd=w_kd, lam_sadl=0.1, dev=dev, epochs=25, batch_size=256, seed=SEED + 100 + fi * 17,
            )
            s_states.append(st); s_mus.append(mu); s_sds.append(sd); s_aucs.append(bauc)

            def _inf_dn(Xr):
                return _infer_mlp(st, dino_block_l2(Xr, mu, sd), dev)

            rva_raw = _inf_dn(X_dn_c[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            s_stats.append((rmu, rsd))
            s_rva_l.append((rva_raw - rmu) / rsd)
            s_oof_fva[va_mask] = (_inf_dn(X_dn_c[va_idx]) - rmu) / rsd
            s_rte_l.append((_inf_dn(X_dn_c[idx_rte_gen]) - rmu) / rsd)
            s_oi_l.append((_inf_dn(X_dn_c[idx_oi_te]) - rmu) / rsd)
            s_ste_l.append((_inf_dn(X_dn_c[idx_ste]) - rmu) / rsd)
            s_ute_l.append((_inf_dn(X_dn_c[idx_ute]) - rmu) / rsd)
            for k in blind_keys:
                s_blind_l[k].append((_inf_dn(dino_select(dn_blind[k]["feats"], depth_mode)) - rmu) / rsd)
            for k in ood_keys:
                s_ood_l[k].append((_inf_dn(dino_select(dn_ood[k]["feats"], depth_mode)) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, d in dn_rob_old[deg].items():
                    s_rold_l[deg][sn].append((_inf_dn(dino_select(d["feats"], depth_mode)) - rmu) / rsd)
                for sn, d in dn_rob_new[deg].items():
                    s_rv4_l[deg][sn].append((_inf_dn(dino_select(d["feats"], depth_mode)) - rmu) / rsd)

        s_oof_rva = np.mean(s_rva_l, 0)
        cfg_name = f"{depth_mode}|bce={w_bce}|kd={w_kd}"
        s_met, s_mu, s_sd, s_thr, s_sc = _eval_pack(
            f"DINOv2S_v4_LGO17_{cfg_name}",
            s_oof_rva, s_oof_fva, fva_gens,
            np.mean(s_rte_l, 0), np.mean(s_oi_l, 0), np.mean(s_ste_l, 0), np.mean(s_ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in s_blind_l.items()},
            {k: np.mean(v, 0) for k, v in s_ood_l.items()}, ood_names,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_rold_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_rv4_l.items()},
        )
        s_oof_vec = np.r_[(s_oof_rva - s_mu) / s_sd, (s_oof_fva - s_mu) / s_sd]
        spear = float(spearmanr(s_oof_vec, t_oof_vec)[0])
        dscore = 0.65 * s_met["oof17_auc"] + 0.35 * spear
        s_met["depth_mode"] = depth_mode
        s_met["oof17_spearman"] = round(spear, 4)
        s_met["distill_score"] = round(dscore, 4)
        s_met["w_bce"] = w_bce
        s_met["w_kd"] = w_kd
        s_met["fold_val_aucs"] = [round(x, 4) for x in s_aucs]

        print(f"{cfg_name:30s} | {s_met['oof17_auc']:6.4f} | {spear:6.4f} | {dscore:6.4f} | "
              f"{s_met['oof_qwenimage_auc']:6.4f} | {s_met['oof_gptimage25_auc']:6.4f} | "
              f"{s_met['gpt_image2_vs_oi_hr_auc']:6.4f} | {s_met['nanobanana2_vs_oi_hr_auc']:6.4f} | "
              f"{s_met['sdxl_auc']:6.4f} | {s_met['dalle2_auc']:6.4f} | "
              f"{s_met['handwriting_99_fpr']:5.3f} | {s_met['real_highres_fpr']:5.3f} | "
              f"{s_met['openimages_hr_test_fpr']:5.3f} | {s_met['joycn_modern_ai_tpr']:5.3f}", flush=True)

        ablation_rows.append(s_met)
        packs.append((w_kd, dscore, s_met, {
            "config": {"depth_mode": depth_mode, "n_layers": n_layers, "w_bce": w_bce, "w_kd": w_kd,
                       "lam_sadl": 0.1, "in_dim": in_dim, "hidden": 384, "bn_dim": 192, "kd_mode": "continuous_smooth_l1_logit"},
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": s_states, "fold_mus": s_mus, "fold_sds": s_sds,
            "fold_real_val_stats": s_stats,
            "ens_real_val_mu": s_mu, "ens_real_val_sd": s_sd,
            "threshold": s_thr, "disp_scale": s_sc,
            "winner_name": s_met["name"],
        }))

    # Zero-leakage anchored-KD selection rule: among w_bce >= 1.0 and w_kd > 0, pick max distill_score
    kd_packs = [p for p in packs if p[0] > 0.0 and p[2]["w_bce"] >= 1.0]
    if not kd_packs:
        kd_packs = [p for p in packs if p[0] > 0.0]
    _, best_ds, win_met, win_ckpt = max(kd_packs, key=lambda p: p[1])
    pick_note = (
        f"Selected among anchored-KD configs (w_bce >= 1.0, w_kd > 0) strictly by "
        f"distill_score = 0.65*OOF17_AUC + 0.35*OOF17_Spearman: {win_met['name']} "
        f"(OOF17={win_met['oof17_auc']:.4f}, Spearman={win_met['oof17_spearman']:.4f}, distill_score={best_ds:.4f})."
    )
    torch.save(win_ckpt, OUT_STUDENT)

    if args.config_only and OUT_REPORT.exists():
        prev = json.loads(OUT_REPORT.read_text(encoding="utf-8"))
        prev_abl = prev.get("student_ablation", ablation_rows)
        report = {
            "pick_note": pick_note,
            "lgo_folds_17": LGO_FOLDS_17,
            "teacher_v4": t_metrics,
            "student_ablation": prev_abl,
            "student_v4_winner": win_met,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
    else:
        report = {
            "pick_note": pick_note,
            "lgo_folds_17": LGO_FOLDS_17,
            "teacher_v4": t_metrics,
            "student_ablation": ablation_rows,
            "student_v4_winner": win_met,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWINNER: {win_met['name']} | {pick_note}")
    print("Student v4 probes:", json.dumps(win_met["probes"], ensure_ascii=False))
    print(f"Saved {OUT_TEACHER}, {OUT_STUDENT}, {OUT_REPORT} in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
