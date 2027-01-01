#!/usr/bin/env python
"""v6 Step 3: Extract 14-d Patch-JEPA surprise caches + LeJEPA-SIGReg Teacher & Student ablations.

Zero network downloads (100% offline).
  Part 1: Extract resumable 14-d true masked Patch-JEPA surprise caches under D:/aigi/jepa_cache/v6_surp_cache/
          aligned 1:1 with v5_soup_cache/ (same path lists & exact augmentation seeds).
          Also prints Spearman correlation vs V-JEPA 2 surprise & standalone 14-d surprise LGO-17 AUC.
  Part 2: Local GPU V-JEPA 2 ViT-L Teacher ablation (v4 sadl=0.1 ref vs LeJEPA-SIGReg all/real).
  Part 3: Browser Student v6 ablation (11 configs: v5 ref vs SIGReg vs +Patch-JEPA Surprise vs +KD).

Saves:
  v6_lejepa/best_jepa_v6_teacher.pt
  v6_lejepa/best_jepa_v6_student.pt
  v6_lejepa/jepa_v6_report.json
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (HERE, PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP, sadl_inspired_reg, set_seed  # noqa: E402
from train_jepa_lgo import apply_norm as vj_apply_norm, select_features as vj_select_features  # noqa: E402
from train_v4_pipeline import LGO_FOLDS_17, _eval_pack, _infer_mlp  # noqa: E402
from extract_dinov2 import MEAN as DINO_MEAN, SIZE as DINO_SIZE, STD as DINO_STD  # noqa: E402
from extract_v4_features import V4Dataset  # noqa: E402
from lejepa_modules import (  # noqa: E402
    SURP_DIM,
    SURPRISE_NAMES,
    PatchJEPAPredictor,
    TrueMaskDinoJEPA,
    dino_surp_block_l2,
    sigreg_loss_mode,
)

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DELTA_DIR = CACHE_DIR / "v4_delta"
SOUP_CACHE = CACHE_DIR / "v5_soup_cache"
SURP_CACHE = CACHE_DIR / "v6_surp_cache"
PRED_CKPT = HERE / "patch_jepa_predictor.pt"
V4_TEACHER_CKPT = V4_DIR / "best_jepa_v4_teacher.pt"
V5_SOUP_CKPT = PARENT / "v5_lora" / "best_jepa_v5_soup.pt"

OUT_TEACHER = HERE / "best_jepa_v6_teacher.pt"
OUT_STUDENT = HERE / "best_jepa_v6_student.pt"
OUT_REPORT = HERE / "jepa_v6_report.json"

SEED = 20261229

TEACHER_GRID: List[Tuple[str, str, float]] = [
    ("v4_ref|sadl=0.1", "sadl", 0.10),
    ("sigreg_all=0.02", "sigreg_all", 0.02),
    ("sigreg_all=0.05", "sigreg_all", 0.05),
    ("sigreg_all=0.10", "sigreg_all", 0.10),
    ("sigreg_real=0.02", "sigreg_real", 0.02),
    ("sigreg_real=0.05", "sigreg_real", 0.05),
    ("sigreg_real=0.10", "sigreg_real", 0.10),
]

# (tag, use_surp, reg_mode, lam_reg, w_kd)
STUDENT_GRID: List[Tuple[str, bool, str, float, float]] = [
    ("v5_ref|L4_L8|sadl=0.1|kd=0.0", False, "sadl", 0.10, 0.0),
    ("L4_L8|sigreg_all=0.05|kd=0.0", False, "sigreg_all", 0.05, 0.0),
    ("L4_L8|sigreg_real=0.05|kd=0.0", False, "sigreg_real", 0.05, 0.0),
    ("L4_L8_surp|sadl=0.1|kd=0.0", True, "sadl", 0.10, 0.0),
    ("L4_L8_surp|sigreg_all=0.02|kd=0.0", True, "sigreg_all", 0.02, 0.0),
    ("L4_L8_surp|sigreg_all=0.05|kd=0.0", True, "sigreg_all", 0.05, 0.0),
    ("L4_L8_surp|sigreg_all=0.10|kd=0.0", True, "sigreg_all", 0.10, 0.0),
    ("L4_L8_surp|sigreg_real=0.02|kd=0.0", True, "sigreg_real", 0.02, 0.0),
    ("L4_L8_surp|sigreg_real=0.05|kd=0.0", True, "sigreg_real", 0.05, 0.0),
    ("L4_L8_surp|sigreg_real=0.10|kd=0.0", True, "sigreg_real", 0.10, 0.0),
    ("L4_L8_surp|sigreg_real=0.05|kd=0.5", True, "sigreg_real", 0.05, 0.5),
]


def _train_fold_mlp_reg(
    X_tr_n: torch.Tensor,
    y_tr: np.ndarray,
    z_teach_tr: Optional[np.ndarray],
    X_va_n: torch.Tensor,
    y_va: np.ndarray,
    w_bce: float,
    w_kd: float,
    reg_mode: str,
    lam_reg: float,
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
            opt.zero_grad(set_to_none=True)
            logit, z = model(xb)
            loss = logit.new_tensor(0.0)
            if w_bce > 0.0:
                loss = loss + w_bce * F.binary_cross_entropy_with_logits(logit, yb)
            if w_kd > 0.0 and zt_g is not None:
                loss = loss + w_kd * F.smooth_l1_loss(logit, zt_g[bi])
            if lam_reg > 0.0:
                if reg_mode == "sadl":
                    loss = loss + lam_reg * sadl_inspired_reg(z)
                else:
                    loss = loss + lam_reg * sigreg_loss_mode(z, yb, reg_mode, n_slices=256)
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
def extract_surp_list(
    model: TrueMaskDinoJEPA,
    paths: List[str],
    mode: str,
    bs: int,
    workers: int,
    label: str,
    seed: int = SEED,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    ds = V4Dataset(paths, size=DINO_SIZE, mean=DINO_MEAN, std=DINO_STD, mode=mode, is_video=False, seed=seed)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=(workers > 0))
    n = len(paths)
    out = torch.empty((n, SURP_DIM), dtype=torch.float32)
    t0 = time.perf_counter()
    done = 0
    for x, idxs in dl:
        x = x.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            _, surp, _ = model.forward_feats_and_surprise(x)
        sc = surp.float().cpu()
        if not torch.isfinite(sc).all():
            raise RuntimeError(f"Non-finite Patch-JEPA surprise in {label}")
        out[idxs] = sc
        done += x.shape[0]
        if done % (bs * 25) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [SURP:{label}] {done}/{n} ({done/max(dt,1e-3):.1f} img/s, {dt:.1f}s)", flush=True)
    return out


def _print_header(title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Config':36s} | {'OOF17':>6s} | {'Spear':>6s} | {'DScore':>6s} | {'QwenO':>6s} | {'GI25O':>6s} | {'GPT2':>6s} | {'NB2':>6s} | {'SDXL':>6s} | {'DL2':>6s} | {'hwFPR':>5s} | {'oiFPR':>5s} | {'rtFPR':>5s} | {'joy':>5s}")
    print("-" * 152)


def _print_row(tag: str, m: Dict[str, Any], spear: float = 0.0, dscore: float = 0.0) -> None:
    print(
        f"{tag:36s} | {m['oof17_auc']:6.4f} | {spear:6.4f} | {dscore:6.4f} | "
        f"{m['oof_qwenimage_auc']:6.4f} | {m['oof_gptimage25_auc']:6.4f} | "
        f"{m['gpt_image2_vs_oi_hr_auc']:6.4f} | {m['nanobanana2_vs_oi_hr_auc']:6.4f} | "
        f"{m['sdxl_auc']:6.4f} | {m['dalle2_auc']:6.4f} | "
        f"{m['handwriting_99_fpr']:5.3f} | {m['openimages_hr_test_fpr']:5.3f} | "
        f"{m['real_test_fpr']:5.3f} | {m['joycn_modern_ai_tpr']:5.3f}",
        flush=True,
    )


def main() -> int:
    t0 = time.perf_counter()
    SURP_CACHE.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v6 Route A: Patch-JEPA Surprise + LeJEPA-SIGReg Pipeline on {dev} ===", flush=True)

    # Load reference manifests
    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_a_old = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    vj_ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    vj_rob_old = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)
    vj_a_new = torch.load(DELTA_DIR / "vjepa2_v4_train_aug.pt", map_location="cpu", weights_only=False)
    vj_blind = torch.load(DELTA_DIR / "vjepa2_v4_blind.pt", map_location="cpu", weights_only=False)
    vj_rob_new = torch.load(DELTA_DIR / "vjepa2_v4_robust.pt", map_location="cpu", weights_only=False)

    # ---------- PART 1: Extract resumable 14-d Patch-JEPA surprise caches ----------
    p_co = SURP_CACHE / "gi_clean.pt"
    p_ao = SURP_CACHE / "gi_aug.pt"
    p_cn = SURP_CACHE / "v4_clean.pt"
    p_an = SURP_CACHE / "v4_aug.pt"
    p_od = SURP_CACHE / "ood_clean.pt"
    p_bl = SURP_CACHE / "v4_blind.pt"
    p_ro = SURP_CACHE / "rob_old.pt"
    p_rn = SURP_CACHE / "rob_v4.pt"

    if not all(p.exists() for p in (p_co, p_ao, p_cn, p_an, p_od, p_bl, p_ro, p_rn)):
        pck = torch.load(PRED_CKPT, map_location="cpu", weights_only=False)
        pred = PatchJEPAPredictor(**pck["config"])
        pred.load_state_dict(pck["state_dict"])
        model = TrueMaskDinoJEPA(predictor=pred).to(dev).eval()
        print(f"Loaded trained PatchJEPAPredictor (best_val_cos_sim={pck['best_val_cos_sim']})", flush=True)

        if not p_co.exists():
            torch.save(extract_surp_list(model, list(vj_c_old["paths"]), "center", 96, 4, "gi_clean"), p_co)
        if not p_ao.exists():
            old_aug_paths = [vj_c_old["paths"][int(i)] for i in vj_a_old["clean_indices"]]
            torch.save(extract_surp_list(model, old_aug_paths, "v4_aug", 96, 4, "gi_aug", seed=20261208 + 101), p_ao)
        if not p_cn.exists():
            torch.save(extract_surp_list(model, list(vj_c_new["paths"]), "center", 96, 4, "v4_clean"), p_cn)
        if not p_an.exists():
            torch.save(extract_surp_list(model, list(vj_a_new["paths"]), "v4_aug", 96, 4, "v4_aug", seed=20261228 + 313), p_an)
        if not p_od.exists():
            ood_s = {}
            for k, d in vj_ood.items():
                if not isinstance(d, dict) or "paths" not in d:
                    continue
                valid_idx = [i for i, pp in enumerate(d["paths"]) if Path(pp).exists()]
                vpaths = [d["paths"][i] for i in valid_idx]
                vnames = [d["names"][i] for i in valid_idx]
                fts = extract_surp_list(model, vpaths, "center", min(96, max(1, len(vpaths))), 0 if len(vpaths) < 32 else 2, f"ood_{k}")
                ood_s[k] = {"feats": fts, "names": vnames}
            torch.save(ood_s, p_od)
        if not p_bl.exists():
            bl_s = {k: extract_surp_list(model, list(d["paths"]), "center", 96, 4, f"blind_{k}") for k, d in vj_blind.items()}
            torch.save(bl_s, p_bl)
        if not p_ro.exists():
            ro_s = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                ro_s[deg] = {sn: extract_surp_list(model, list(d["paths"]), deg, 96, 2, f"ro_{deg}_{sn}") for sn, d in vj_rob_old[deg].items()}
            torch.save(ro_s, p_ro)
        if not p_rn.exists():
            rn_s = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                rn_s[deg] = {sn: extract_surp_list(model, list(d["paths"]), deg, 96, 2, f"rn_{deg}_{sn}") for sn, d in vj_rob_new[deg].items()}
            torch.save(rn_s, p_rn)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("All v6_surp_cache files exist, loading directly.", flush=True)

    # Index arrays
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

    # Surprise diagnostic: correlation with V-JEPA 2 surprise on val set
    S_c = torch.cat([torch.load(p_co, weights_only=True).float(), torch.load(p_cn, weights_only=True).float()], dim=0)
    S_a = torch.cat([torch.load(p_ao, weights_only=True).float(), torch.load(p_an, weights_only=True).float()], dim=0)
    VJ_S_c = torch.cat([vj_c_old["surprise"].float(), vj_c_new["surprise"].float()], dim=0)
    val_all = np.r_[idx_rva, idx_fva]
    surp_corr = {}
    for ci, name in ((0, "cos_mean"), (6, "cos_spatial_grad"), (7, "l2_mean")):
        r = float(spearmanr(S_c[val_all, ci].numpy(), VJ_S_c[val_all, ci].numpy())[0])
        surp_corr[name] = round(r, 4)
    y_val_all = np.r_[np.zeros(len(idx_rva)), np.ones(len(idx_fva))]
    # Check standalone 14-d surprise LGO-17 AUC (raw simple logistic MLP)
    surp_oof_fva = np.zeros(len(idx_fva), dtype=np.float64)
    for fi, held in enumerate(LGO_FOLDS_17):
        tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
        Xtr = torch.cat([S_c[idx_rtr], S_c[tr_fc]], dim=0)
        ytr = np.r_[np.zeros(len(idx_rtr), np.float32), np.ones(len(tr_fc), np.float32)]
        va_mask = np.isin(gens[idx_fva], held)
        Xva = torch.cat([S_c[idx_rva], S_c[idx_fva[va_mask]]], dim=0)
        yva = np.r_[np.zeros(len(idx_rva)), np.ones(int(va_mask.sum()))]
        mu, sd = Xtr.mean(0), Xtr.std(0, unbiased=False).clamp_min(1e-6)
        st, _ = _train_fold_mlp_reg((Xtr - mu) / sd, ytr, None, (Xva - mu) / sd, yva, 1.0, 0.0, "sigreg_real", 0.05, dev, epochs=15, seed=SEED + fi)
        surp_oof_fva[va_mask] = _infer_mlp(st, (S_c[idx_fva[va_mask]] - mu) / sd, dev)
        if fi == 0:
            rva_tmp = _infer_mlp(st, (S_c[idx_rva] - mu) / sd, dev)
        else:
            rva_tmp = rva_tmp + _infer_mlp(st, (S_c[idx_rva] - mu) / sd, dev)
    surp_only_oof_auc = float(roc_auc_score(y_val_all, np.r_[rva_tmp / 3.0, surp_oof_fva]))
    print(f"\nPatch-JEPA 14-d Surprise Diagnostics: corr_with_vjepa2={surp_corr} | standalone_14d_OOF17_AUC={surp_only_oof_auc:.4f}", flush=True)

    # ---------- PART 2: Local GPU V-JEPA 2 Teacher LeJEPA-SIGReg Ablation ----------
    X_vj_c = torch.cat([
        vj_select_features(vj_c_old["feats"], vj_c_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_c_new["feats"], vj_c_new["surprise"], "L8_L16_surp"),
    ], dim=0)
    X_vj_a = torch.cat([
        vj_select_features(vj_a_old["feats"], vj_a_old["surprise"], "L8_L16_surp"),
        vj_select_features(vj_a_new["feats"], vj_a_new["surprise"], "L8_L16_surp"),
    ], dim=0)
    ood_names_vj = {k: vj_ood[k]["names"] for k in ood_keys}

    _print_header("Part 2: Local GPU V-JEPA 2 ViT-L Teacher (SADL vs LeJEPA-SIGReg)")
    teacher_rows, teacher_packs = [], []
    for tag, reg_mode, lam_reg in TEACHER_GRID:
        t_states, t_mus, t_sds, t_stats, t_aucs = [], [], [], [], []
        t_rva_l, t_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        t_rte_l, t_oi_l, t_ste_l, t_ute_l = [], [], [], []
        t_blind_l = {k: [] for k in blind_keys}
        t_ood_l = {k: [] for k in ood_keys}
        t_rold_l = {d: {s: [] for s in vj_rob_old[d]} for d in ("jpeg75", "resize512_jpeg80")}
        t_rv4_l = {d: {s: [] for s in vj_rob_new[d]} for d in ("jpeg75", "resize512_jpeg80")}
        tz_clean_f, tz_aug_f = [], []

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
            st, bauc = _train_fold_mlp_reg(
                vj_apply_norm(X_tr_raw, mu, sd, "L8_L16_surp", "block_l2"), y_tr, None,
                vj_apply_norm(X_va_raw, mu, sd, "L8_L16_surp", "block_l2"), y_va,
                w_bce=1.0, w_kd=0.0, reg_mode=reg_mode, lam_reg=lam_reg, dev=dev, epochs=25, batch_size=256,
                seed=SEED + fi * 19,
            )
            t_states.append(st); t_mus.append(mu); t_sds.append(sd); t_aucs.append(bauc)

            def _inf_vj(Xr):
                return _infer_mlp(st, vj_apply_norm(Xr, mu, sd, "L8_L16_surp", "block_l2"), dev)

            rva_raw = _inf_vj(X_vj_c[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            t_stats.append((rmu, rsd))
            zc_all = (_inf_vj(X_vj_c) - rmu) / rsd
            za_all = (_inf_vj(X_vj_a) - rmu) / rsd
            tz_clean_f.append(zc_all.astype(np.float32))
            tz_aug_f.append(za_all.astype(np.float32))
            t_rva_l.append(zc_all[idx_rva])
            t_oof_fva[va_mask] = zc_all[va_idx]
            t_rte_l.append(zc_all[idx_rte_gen])
            t_oi_l.append(zc_all[idx_oi_te])
            t_ste_l.append(zc_all[idx_ste])
            t_ute_l.append(zc_all[idx_ute])
            for k in blind_keys:
                t_blind_l[k].append((_inf_vj(vj_select_features(vj_blind[k]["feats"], vj_blind[k]["surprise"], "L8_L16_surp")) - rmu) / rsd)
            for k in ood_keys:
                t_ood_l[k].append((_inf_vj(vj_select_features(vj_ood[k]["feats"], vj_ood[k]["surprise"], "L8_L16_surp")) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, d in vj_rob_old[deg].items():
                    t_rold_l[deg][sn].append((_inf_vj(vj_select_features(d["feats"], d["surprise"], "L8_L16_surp")) - rmu) / rsd)
                for sn, d in vj_rob_new[deg].items():
                    t_rv4_l[deg][sn].append((_inf_vj(vj_select_features(d["feats"], d["surprise"], "L8_L16_surp")) - rmu) / rsd)

        t_oof_rva = np.mean(t_rva_l, 0)
        tm, tmu, tsd, tthr, tscale = _eval_pack(
            f"VJEPA2_v6_{tag}",
            t_oof_rva, t_oof_fva, fva_gens,
            np.mean(t_rte_l, 0), np.mean(t_oi_l, 0), np.mean(t_ste_l, 0), np.mean(t_ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in t_blind_l.items()},
            {k: np.mean(v, 0) for k, v in t_ood_l.items()}, ood_names_vj,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in t_rold_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in t_rv4_l.items()},
        )
        tm["reg_mode"] = reg_mode
        tm["lam_reg"] = lam_reg
        tm["fold_val_aucs"] = [round(x, 4) for x in t_aucs]
        _print_row(tag, tm)
        teacher_rows.append(tm)
        teacher_packs.append((tm["oof17_auc"], tm, tz_clean_f, tz_aug_f, (t_oof_rva - tmu) / tsd, (t_oof_fva - tmu) / tsd, {
            "config": {"feat_mode": "L8_L16_surp", "norm_mode": "block_l2", "in_dim": 4110, "hidden": 384, "bn_dim": 192,
                       "reg_mode": reg_mode, "lam_reg": lam_reg},
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": t_states, "fold_mus": t_mus, "fold_sds": t_sds,
            "fold_real_val_stats": t_stats,
            "ens_real_val_mu": tmu, "ens_real_val_sd": tsd,
            "threshold": tthr, "disp_scale": tscale,
            "winner_name": tm["name"],
            "metrics": tm,
        }))

    # Select winning teacher strictly by OOF17_AUC (zero blind/test peeking)
    _, best_tm, best_tz_c, best_tz_a, best_t_rva, best_t_fva, best_t_ckpt = max(teacher_packs, key=lambda p: p[0])
    torch.save(best_t_ckpt, OUT_TEACHER)
    best_t_oof_vec = np.r_[best_t_rva, best_t_fva]
    # Also load original v4 teacher reference vector for Spearman continuity
    v4_t_oof_vec = np.r_[teacher_packs[0][4], teacher_packs[0][5]]
    print(f"TEACHER WINNER (by OOF17): {best_tm['name']} | OOF17={best_tm['oof17_auc']:.4f} | "
          f"catC={best_tm['probes']['user_cat']['user_cat_clean.png']['prob']*100:.1f}% {best_tm['probes']['user_cat']['user_cat_clean.png']['pred']}", flush=True)
    del X_vj_c, X_vj_a

    # ---------- PART 3: Browser Student v6 Ablation (W_soup + Patch-JEPA Surprise + LeJEPA-SIGReg) ----------
    X_fc = torch.cat([torch.load(SOUP_CACHE / "gi_clean.pt", weights_only=True).float(),
                      torch.load(SOUP_CACHE / "v4_clean.pt", weights_only=True).float()], dim=0)
    X_fa = torch.cat([torch.load(SOUP_CACHE / "gi_aug.pt", weights_only=True).float(),
                      torch.load(SOUP_CACHE / "v4_aug.pt", weights_only=True).float()], dim=0)
    ood_f = torch.load(SOUP_CACHE / "ood_clean.pt", weights_only=False)
    ood_s = torch.load(p_od, weights_only=False)
    ood_names = {k: ood_f[k]["names"] for k in ood_keys}
    bl_f = torch.load(SOUP_CACHE / "v4_blind.pt", weights_only=True)
    bl_s = torch.load(p_bl, weights_only=True)
    ro_f = torch.load(SOUP_CACHE / "rob_old.pt", weights_only=True)
    ro_s = torch.load(p_ro, weights_only=True)
    rn_f = torch.load(SOUP_CACHE / "rob_v4.pt", weights_only=True)
    rn_s = torch.load(p_rn, weights_only=True)

    # Concatenate 2304 + 14 = 2318
    X_sc_2318 = torch.cat([X_fc, S_c], dim=1)
    X_sa_2318 = torch.cat([X_fa, S_a], dim=1)
    ood_2318 = {k: torch.cat([ood_f[k]["feats"].float(), ood_s[k]["feats"].float()], dim=1) for k in ood_keys}
    bl_2318 = {k: torch.cat([bl_f[k].float(), bl_s[k].float()], dim=1) for k in blind_keys}
    ro_2318 = {d: {sn: torch.cat([ro_f[d][sn].float(), ro_s[d][sn].float()], dim=1) for sn in ro_f[d]} for d in ("jpeg75", "resize512_jpeg80")}
    rn_2318 = {d: {sn: torch.cat([rn_f[d][sn].float(), rn_s[d][sn].float()], dim=1) for sn in rn_f[d]} for d in ("jpeg75", "resize512_jpeg80")}

    v5_soup_deltas = torch.load(V5_SOUP_CKPT, map_location="cpu", weights_only=False)["soup_deltas"]
    pred_state = torch.load(PRED_CKPT, map_location="cpu", weights_only=False)

    _print_header("Part 3: Browser Student v6 (W_soup + Patch-JEPA Surprise + LeJEPA-SIGReg)")
    student_rows, student_packs = [], []
    for tag, use_surp, reg_mode, lam_reg, w_kd in STUDENT_GRID:
        Xc = X_sc_2318 if use_surp else X_fc
        Xa = X_sa_2318 if use_surp else X_fa
        ood_d = ood_2318 if use_surp else {k: ood_f[k]["feats"].float() for k in ood_keys}
        bl_d = bl_2318 if use_surp else {k: bl_f[k].float() for k in blind_keys}
        ro_d = ro_2318 if use_surp else {d: {sn: ro_f[d][sn].float() for sn in ro_f[d]} for d in ("jpeg75", "resize512_jpeg80")}
        rn_d = rn_2318 if use_surp else {d: {sn: rn_f[d][sn].float() for sn in rn_f[d]} for d in ("jpeg75", "resize512_jpeg80")}
        in_dim = 2318 if use_surp else 2304

        s_states, s_mus, s_sds, s_stats, s_aucs = [], [], [], [], []
        s_rva_l, s_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        s_rte_l, s_oi_l, s_ste_l, s_ute_l = [], [], [], []
        s_blind_l = {k: [] for k in blind_keys}
        s_ood_l = {k: [] for k in ood_keys}
        s_rold_l = {d: {s: [] for s in ro_d[d]} for d in ("jpeg75", "resize512_jpeg80")}
        s_rv4_l = {d: {s: [] for s in rn_d[d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([Xc[idx_rtr], Xa[aug_rtr], Xc[tr_fc], Xa[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            zt_tr = np.r_[best_tz_c[fi][idx_rtr], best_tz_a[fi][aug_rtr], best_tz_c[fi][tr_fc], best_tz_a[fi][tr_fa]] if w_kd > 0.0 else None
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([Xc[idx_rva], Xc[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp_reg(
                dino_surp_block_l2(X_tr_raw, mu, sd), y_tr, zt_tr,
                dino_surp_block_l2(X_va_raw, mu, sd), y_va,
                w_bce=1.0, w_kd=w_kd, reg_mode=reg_mode, lam_reg=lam_reg, dev=dev,
                epochs=25, batch_size=256, seed=SEED + fi * 19,
            )
            s_states.append(st); s_mus.append(mu); s_sds.append(sd); s_aucs.append(bauc)

            def _inf(Xr):
                return _infer_mlp(st, dino_surp_block_l2(Xr.float(), mu, sd), dev)

            rva_raw = _inf(Xc[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            s_stats.append((rmu, rsd))
            s_rva_l.append((rva_raw - rmu) / rsd)
            s_oof_fva[va_mask] = (_inf(Xc[va_idx]) - rmu) / rsd
            s_rte_l.append((_inf(Xc[idx_rte_gen]) - rmu) / rsd)
            s_oi_l.append((_inf(Xc[idx_oi_te]) - rmu) / rsd)
            s_ste_l.append((_inf(Xc[idx_ste]) - rmu) / rsd)
            s_ute_l.append((_inf(Xc[idx_ute]) - rmu) / rsd)
            for k in blind_keys:
                s_blind_l[k].append((_inf(bl_d[k]) - rmu) / rsd)
            for k in ood_keys:
                s_ood_l[k].append((_inf(ood_d[k]) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, fts in ro_d[deg].items():
                    s_rold_l[deg][sn].append((_inf(fts) - rmu) / rsd)
                for sn, fts in rn_d[deg].items():
                    s_rv4_l[deg][sn].append((_inf(fts) - rmu) / rsd)

        s_oof_rva = np.mean(s_rva_l, 0)
        sm, smu, ssd, sthr, sscale = _eval_pack(
            f"DINOv2S_v6_{tag}",
            s_oof_rva, s_oof_fva, fva_gens,
            np.mean(s_rte_l, 0), np.mean(s_oi_l, 0), np.mean(s_ste_l, 0), np.mean(s_ute_l, 0), ute_gens,
            {k: np.mean(v, 0) for k, v in s_blind_l.items()},
            {k: np.mean(v, 0) for k, v in s_ood_l.items()}, ood_names,
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_rold_l.items()},
            {d: {s: np.mean(v, 0) for s, v in mp.items()} for d, mp in s_rv4_l.items()},
        )
        s_oof_vec = np.r_[(s_oof_rva - smu) / ssd, (s_oof_fva - smu) / ssd]
        spear = float(spearmanr(s_oof_vec, best_t_oof_vec)[0])
        spear_v4 = float(spearmanr(s_oof_vec, v4_t_oof_vec)[0])
        dscore = 0.65 * sm["oof17_auc"] + 0.35 * spear
        sm["oof17_spearman"] = round(spear, 4)
        sm["oof17_spearman_vs_v4_teacher"] = round(spear_v4, 4)
        sm["distill_score"] = round(dscore, 4)
        sm["use_surp"] = use_surp
        sm["reg_mode"] = reg_mode
        sm["lam_reg"] = lam_reg
        sm["w_kd"] = w_kd
        sm["fold_val_aucs"] = [round(x, 4) for x in s_aucs]

        _print_row(tag, sm, spear, dscore)
        student_rows.append(sm)
        student_packs.append((tag, dscore, sm, {
            "config": {
                "depth_mode": "L4_L8", "n_layers": 8, "use_surp": use_surp, "in_dim": in_dim,
                "hidden": 384, "bn_dim": 192, "reg_mode": reg_mode, "lam_reg": lam_reg,
                "w_bce": 1.0, "w_kd": w_kd,
            },
            "soup_deltas": v5_soup_deltas,
            "predictor_config": pred_state["config"] if use_surp else None,
            "predictor_state": pred_state["state_dict"] if use_surp else None,
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": s_states, "fold_mus": s_mus, "fold_sds": s_sds,
            "fold_real_val_stats": s_stats,
            "ens_real_val_mu": smu, "ens_real_val_sd": ssd,
            "threshold": sthr, "disp_scale": sscale,
            "winner_name": sm["name"],
        }))

    # Strict zero-leakage selection among v6 candidates (exclude v5_ref row 0)
    v6_cands = [p for p in student_packs if not p[0].startswith("v5_ref")]
    _, best_ds, win_sm, win_ckpt = max(v6_cands, key=lambda p: p[1])
    torch.save(win_ckpt, OUT_STUDENT)
    print(f"\nSTUDENT v6 WINNER (by DScore among v6 rows): {win_sm['name']} | "
          f"OOF17={win_sm['oof17_auc']:.4f} | Spear={win_sm['oof17_spearman']:.4f} | DScore={best_ds:.4f}")
    print("Student v6 probes:", json.dumps(win_sm["probes"], ensure_ascii=False))

    # Print probe summary for all 11 student rows
    print("\n=== Student v6 Probe Summary ===")
    for r in student_rows:
        ss = r["probes"]["site_samples"]
        uc = r["probes"]["user_cat"]
        print(
            f"{r['name'].replace('DINOv2S_v6_', ''):36s} | "
            f"rh={ss['real_homework.jpg']['prob']*100:4.1f}% rc={ss['real_camera.jpg']['prob']*100:4.1f}% "
            f"mj={ss['ai_midjourney.jpg']['prob']*100:4.1f}% st={ss['ai_street_diffusion.jpg']['prob']*100:4.1f}% | "
            f"catC={uc['user_cat_clean.png']['prob']*100:4.1f}%({uc['user_cat_clean.png']['pred']}) "
            f"catV={uc['user_cat_video_screenshot.png']['prob']*100:4.1f}%({uc['user_cat_video_screenshot.png']['pred']})",
            flush=True,
        )

    report = {
        "surprise_diagnostics": {
            "corr_with_vjepa2_val": surp_corr,
            "standalone_14d_oof17_auc": round(surp_only_oof_auc, 4),
        },
        "teacher_ablation": teacher_rows,
        "teacher_winner": best_tm,
        "student_ablation": student_rows,
        "student_winner": win_sm,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_TEACHER}, {OUT_STUDENT}, {OUT_REPORT} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
