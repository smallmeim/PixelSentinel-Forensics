#!/usr/bin/env python
"""v5 Step 2: Merge 3-Fold LoRA into Model Soup (W_soup), extract L4_L8 features, fit & evaluate.

Zero network downloads (100% offline).
  1. Loads fold_{0,1,2}_lora.pt, averages deltas into W_soup, merges directly into standard
     nn.Linear weights of truncated 8-layer DINOv2-Small (zero LoRA overhead at inference!).
  2. Extracts & caches L4_L8 (2304-d) features for all clean/aug/ood/blind/robust sets under
     D:/aigi/jepa_cache/v5_soup_cache/ (resumable, ~4-5 min on CUDA).
  3. Runs anchored-KD sweep (w_bce=1.0, w_kd in {0.25, 0.50, 0.75, 1.0, 0.0}) on W_soup
     features with strict zero-leakage selection rule (0.65*OOF17_AUC + 0.35*OOF17_Spearman).
  4. Saves v5_lora/best_jepa_v5_soup.pt & v5_lora/jepa_v5_report.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP  # noqa: E402
from train_jepa_lgo import apply_norm as vj_apply_norm, select_features as vj_select_features  # noqa: E402
from train_distill_v3 import dino_block_l2  # noqa: E402
from train_v4_pipeline import LGO_FOLDS_17, _eval_pack, _infer_mlp, _train_fold_mlp  # noqa: E402
from extract_dinov2 import LOCAL_DIR as DINO_DIR, MEAN as DINO_MEAN, SIZE as DINO_SIZE, STD as DINO_STD  # noqa: E402
from extract_v4_features import V4Dataset  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DELTA_DIR = CACHE_DIR / "v4_delta"
SOUP_CACHE = CACHE_DIR / "v5_soup_cache"
TEACHER_PATH = V4_DIR / "best_jepa_v4_teacher.pt"
OUT_CKPT = HERE / "best_jepa_v5_soup.pt"
OUT_REPORT = HERE / "jepa_v5_report.json"

SEED = 20261229
N_LAYERS = 8
EXTRACT_LAYERS = (4, 8)
IN_DIM = 2304
ANCHOR_GRID = [
    (1.0, 0.25),
    (1.0, 0.50),
    (1.0, 0.75),
    (1.0, 1.0),
    (1.0, 0.0),  # no-KD reference
]


class MergedDino8(nn.Module):
    """Standard 8-layer DINOv2-Small with LoRA deltas permanently merged into nn.Linear."""

    def __init__(self, deltas: Dict[str, torch.Tensor] | None = None, dino_dir: Path = DINO_DIR):
        super().__init__()
        full = Dinov2Model.from_pretrained(str(dino_dir), dtype=torch.float32, local_files_only=True)
        self.embeddings = full.embeddings
        self.layers = nn.ModuleList(list(full.encoder.layer[:N_LAYERS]))
        if deltas:
            with torch.no_grad():
                for key, d in deltas.items():
                    parts = key.split(".")
                    li = int(parts[1])
                    pname = parts[3]
                    lin = getattr(self.layers[li].attention, pname)
                    lin.weight.add_(d.to(device=lin.weight.device, dtype=lin.weight.dtype))
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embeddings(x)
        parts = []
        for idx, layer in enumerate(self.layers, start=1):
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            if idx in EXTRACT_LAYERS:
                hf = h.float()
                patch = hf[:, 1:, :]
                cls = hf[:, 0, :]
                parts.extend([patch.mean(dim=1), patch.std(dim=1, unbiased=False), cls])
        return torch.cat(parts, dim=1)


@torch.no_grad()
def extract_soup_list(model: MergedDino8, paths: List[str], mode: str, bs: int, workers: int, label: str, seed: int = SEED) -> torch.Tensor:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ds = V4Dataset(paths, size=DINO_SIZE, mean=DINO_MEAN, std=DINO_STD, mode=mode, is_video=False, seed=seed)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=(workers > 0))
    n = len(paths)
    out = torch.empty((n, IN_DIM), dtype=torch.float16)
    t0 = time.perf_counter()
    done = 0
    for x, idxs in dl:
        x = x.to(dev, dtype=dtype, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            f = model(x)
        fc = f.to(torch.float16).cpu()
        if not torch.isfinite(fc).all():
            raise RuntimeError(f"Non-finite W_soup feature in {label}")
        out[idxs] = fc
        done += x.shape[0]
        if done % (bs * 25) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [SOUP:{label}] {done}/{n} ({done/max(dt,1e-3):.1f} img/s, {dt:.1f}s)", flush=True)
    return out


def _map_old_mode(mode: str) -> str:
    return "v4_aug" if mode == "aug" else mode


def main() -> int:
    t0 = time.perf_counter()
    SOUP_CACHE.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== v5 Step 2: Model Soup (W_soup) & Zero-Leakage Eval on {dev} ===", flush=True)

    # 1. Load 3 fold LoRA checkpoints & average deltas
    fcks = [torch.load(HERE / f"fold_{fi}_lora.pt", map_location="cpu", weights_only=False) for fi in range(3)]
    for fc in fcks:
        print(f"  Fold {fc['fold']}: LP={fc['lp_warmup_val_auc']:.4f} | ep0={fc['epoch0_val_auc']:.4f} -> best={fc['best_val_auc']:.4f} (ep {fc['best_epoch']})", flush=True)

    keys = sorted(fcks[0]["lora_deltas"].keys())
    soup_deltas: Dict[str, torch.Tensor] = {}
    for k in keys:
        soup_deltas[k] = ((fcks[0]["lora_deltas"][k].float() + fcks[1]["lora_deltas"][k].float() + fcks[2]["lora_deltas"][k].float()) / 3.0).contiguous()

    # Reference manifests/caches for exact path alignment
    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_a_old = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    vj_ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    vj_rob_old = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)
    vj_a_new = torch.load(DELTA_DIR / "vjepa2_v4_train_aug.pt", map_location="cpu", weights_only=False)
    vj_blind = torch.load(DELTA_DIR / "vjepa2_v4_blind.pt", map_location="cpu", weights_only=False)
    vj_rob_new = torch.load(DELTA_DIR / "vjepa2_v4_robust.pt", map_location="cpu", weights_only=False)

    # 2. Extract W_soup L4_L8 features (resumable)
    p_co = SOUP_CACHE / "gi_clean.pt"
    p_ao = SOUP_CACHE / "gi_aug.pt"
    p_cn = SOUP_CACHE / "v4_clean.pt"
    p_an = SOUP_CACHE / "v4_aug.pt"
    p_od = SOUP_CACHE / "ood_clean.pt"
    p_bl = SOUP_CACHE / "v4_blind.pt"
    p_ro = SOUP_CACHE / "rob_old.pt"
    p_rn = SOUP_CACHE / "rob_v4.pt"

    if not all(p.exists() for p in (p_co, p_ao, p_cn, p_an, p_od, p_bl, p_ro, p_rn)):
        soup_model = MergedDino8(soup_deltas, DINO_DIR).to(dev)
        if not p_co.exists():
            torch.save(extract_soup_list(soup_model, list(vj_c_old["paths"]), "center", 192, 4, "gi_clean"), p_co)
        if not p_ao.exists():
            old_aug_paths = [vj_c_old["paths"][int(i)] for i in vj_a_old["clean_indices"]]
            torch.save(extract_soup_list(soup_model, old_aug_paths, "v4_aug", 192, 4, "gi_aug", seed=20261208 + 101), p_ao)
        if not p_cn.exists():
            torch.save(extract_soup_list(soup_model, list(vj_c_new["paths"]), "center", 192, 4, "v4_clean"), p_cn)
        if not p_an.exists():
            torch.save(extract_soup_list(soup_model, list(vj_a_new["paths"]), "v4_aug", 192, 4, "v4_aug", seed=20261228 + 313), p_an)
        if not p_od.exists():
            ood_f = {}
            for k, d in vj_ood.items():
                if not isinstance(d, dict) or "paths" not in d:
                    continue
                valid_idx = [i for i, pp in enumerate(d["paths"]) if Path(pp).exists()]
                vpaths = [d["paths"][i] for i in valid_idx]
                vnames = [d["names"][i] for i in valid_idx]
                if len(vpaths) < len(d["paths"]):
                    print(f"  [SOUP:ood_{k}] skipped {len(d['paths'])-len(vpaths)} deleted file(s); extracting {len(vpaths)}", flush=True)
                fts = extract_soup_list(soup_model, vpaths, "center", min(192, max(1, len(vpaths))), 0 if len(vpaths) < 32 else 2, f"ood_{k}")
                ood_f[k] = {"feats": fts, "names": vnames}
            torch.save(ood_f, p_od)
        if not p_bl.exists():
            bl_f = {k: extract_soup_list(soup_model, list(d["paths"]), "center", 192, 4, f"blind_{k}") for k, d in vj_blind.items()}
            torch.save(bl_f, p_bl)
        if not p_ro.exists():
            ro_f = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                ro_f[deg] = {sn: extract_soup_list(soup_model, list(d["paths"]), deg, 192, 2, f"ro_{deg}_{sn}") for sn, d in vj_rob_old[deg].items()}
            torch.save(ro_f, p_ro)
        if not p_rn.exists():
            rn_f = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                rn_f[deg] = {sn: extract_soup_list(soup_model, list(d["paths"]), deg, 192, 2, f"rn_{deg}_{sn}") for sn, d in vj_rob_new[deg].items()}
            torch.save(rn_f, p_rn)
        del soup_model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("All W_soup caches exist, loading directly.", flush=True)

    # 3. Load teacher targets (fold-aligned)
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
    ood_names = {k: vj_ood[k]["names"] for k in ood_keys}
    blind_keys = list(vj_blind.keys())

    tck = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)
    t_mu = float(tck["ens_real_val_mu"])
    t_sd = max(float(tck["ens_real_val_sd"]), 1e-6)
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
    for fi, held in enumerate(LGO_FOLDS_17):
        st, mu_t, sd_t = tck["fold_states"][fi], tck["fold_mus"][fi], tck["fold_sds"][fi]
        rmu, rsd = tck["fold_real_val_stats"][fi]
        zc = (_infer_mlp(st, vj_apply_norm(X_vj_c, mu_t, sd_t, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
        za = (_infer_mlp(st, vj_apply_norm(X_vj_a, mu_t, sd_t, "L8_L16_surp", "block_l2"), dev) - rmu) / max(rsd, 1e-6)
        tz_clean.append(zc.astype(np.float32))
        tz_aug.append(za.astype(np.float32))
        va_mask = np.isin(gens[idx_fva], held)
        t_rva_l.append(zc[idx_rva])
        t_oof_fva[va_mask] = zc[idx_fva[va_mask]]
    t_oof_vec = np.r_[(np.mean(t_rva_l, 0) - t_mu) / t_sd, (t_oof_fva - t_mu) / t_sd]
    del X_vj_c, X_vj_a, vj_c_old, vj_a_old, vj_c_new, vj_a_new

    # 4. Load W_soup caches & run anchored-KD sweep
    X_sc = torch.cat([torch.load(p_co, weights_only=True).float(), torch.load(p_cn, weights_only=True).float()], dim=0)
    X_sa = torch.cat([torch.load(p_ao, weights_only=True).float(), torch.load(p_an, weights_only=True).float()], dim=0)
    ood_f = torch.load(p_od, weights_only=False)
    ood_names = {k: ood_f[k]["names"] for k in ood_keys}
    bl_f = torch.load(p_bl, weights_only=True)
    ro_f = torch.load(p_ro, weights_only=True)
    rn_f = torch.load(p_rn, weights_only=True)

    print(f"\n{'Config':24s} | {'OOF17':>6s} | {'Spear':>6s} | {'DScore':>6s} | {'QwenO':>6s} | {'GI25O':>6s} | {'GPT2':>6s} | {'NB2':>6s} | {'SDXL':>6s} | {'DL2':>6s} | {'hwFPR':>5s} | {'oiFPR':>5s} | {'rtFPR':>5s} | {'joy':>5s}")
    print("-" * 140)
    ablation_rows = []
    packs = []

    for w_bce, w_kd in ANCHOR_GRID:
        s_states, s_mus, s_sds, s_stats, s_aucs = [], [], [], [], []
        s_rva_l, s_oof_fva = [], np.zeros(len(idx_fva), dtype=np.float64)
        s_rte_l, s_oi_l, s_ste_l, s_ute_l = [], [], [], []
        s_blind_l = {k: [] for k in blind_keys}
        s_ood_l = {k: [] for k in ood_keys}
        s_rold_l = {d: {s: [] for s in ro_f[d]} for d in ("jpeg75", "resize512_jpeg80")}
        s_rv4_l = {d: {s: [] for s in rn_f[d]} for d in ("jpeg75", "resize512_jpeg80")}

        for fi, held in enumerate(LGO_FOLDS_17):
            tr_fc = idx_ftr[~np.isin(gens[idx_ftr], held)]
            tr_fa = aug_ftr[~np.isin(aug_gens[aug_ftr], held)]
            X_tr_raw = torch.cat([X_sc[idx_rtr], X_sa[aug_rtr], X_sc[tr_fc], X_sa[tr_fa]], dim=0)
            y_tr = np.r_[np.zeros(len(idx_rtr) + len(aug_rtr), np.float32), np.ones(len(tr_fc) + len(tr_fa), np.float32)]
            zt_tr = np.r_[tz_clean[fi][idx_rtr], tz_aug[fi][aug_rtr], tz_clean[fi][tr_fc], tz_aug[fi][tr_fa]]
            va_mask = np.isin(gens[idx_fva], held)
            va_idx = idx_fva[va_mask]
            X_va_raw = torch.cat([X_sc[idx_rva], X_sc[va_idx]], dim=0)
            y_va = np.r_[np.zeros(len(idx_rva)), np.ones(len(va_idx))]

            mu = X_tr_raw.mean(dim=0)
            sd = X_tr_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            st, bauc = _train_fold_mlp(
                dino_block_l2(X_tr_raw, mu, sd), y_tr, zt_tr,
                dino_block_l2(X_va_raw, mu, sd), y_va,
                w_bce=w_bce, w_kd=w_kd, lam_sadl=0.1, dev=dev, epochs=25, batch_size=256, seed=SEED + fi * 19,
            )
            s_states.append(st); s_mus.append(mu); s_sds.append(sd); s_aucs.append(bauc)

            def _inf(Xr):
                return _infer_mlp(st, dino_block_l2(Xr.float(), mu, sd), dev)

            rva_raw = _inf(X_sc[idx_rva])
            rmu, rsd = float(np.mean(rva_raw)), max(float(np.std(rva_raw)), 1e-6)
            s_stats.append((rmu, rsd))
            s_rva_l.append((rva_raw - rmu) / rsd)
            s_oof_fva[va_mask] = (_inf(X_sc[va_idx]) - rmu) / rsd
            s_rte_l.append((_inf(X_sc[idx_rte_gen]) - rmu) / rsd)
            s_oi_l.append((_inf(X_sc[idx_oi_te]) - rmu) / rsd)
            s_ste_l.append((_inf(X_sc[idx_ste]) - rmu) / rsd)
            s_ute_l.append((_inf(X_sc[idx_ute]) - rmu) / rsd)
            for k in blind_keys:
                s_blind_l[k].append((_inf(bl_f[k]) - rmu) / rsd)
            for k in ood_keys:
                s_ood_l[k].append((_inf(ood_f[k]["feats"]) - rmu) / rsd)
            for deg in ("jpeg75", "resize512_jpeg80"):
                for sn, fts in ro_f[deg].items():
                    s_rold_l[deg][sn].append((_inf(fts) - rmu) / rsd)
                for sn, fts in rn_f[deg].items():
                    s_rv4_l[deg][sn].append((_inf(fts) - rmu) / rsd)

        s_oof_rva = np.mean(s_rva_l, 0)
        cfg_name = f"L4_L8_soup|bce={w_bce}|kd={w_kd}"
        s_met, s_mu, s_sd, s_thr, s_sc = _eval_pack(
            f"DINOv2S_v5_{cfg_name}",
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
        s_met["oof17_spearman"] = round(spear, 4)
        s_met["distill_score"] = round(dscore, 4)
        s_met["w_bce"] = w_bce
        s_met["w_kd"] = w_kd
        s_met["fold_val_aucs"] = [round(x, 4) for x in s_aucs]

        print(f"{cfg_name:24s} | {s_met['oof17_auc']:6.4f} | {spear:6.4f} | {dscore:6.4f} | "
              f"{s_met['oof_qwenimage_auc']:6.4f} | {s_met['oof_gptimage25_auc']:6.4f} | "
              f"{s_met['gpt_image2_vs_oi_hr_auc']:6.4f} | {s_met['nanobanana2_vs_oi_hr_auc']:6.4f} | "
              f"{s_met['sdxl_auc']:6.4f} | {s_met['dalle2_auc']:6.4f} | "
              f"{s_met['handwriting_99_fpr']:5.3f} | {s_met['openimages_hr_test_fpr']:5.3f} | "
              f"{s_met['real_test_fpr']:5.3f} | {s_met['joycn_modern_ai_tpr']:5.3f}", flush=True)

        ablation_rows.append(s_met)
        packs.append((w_kd, dscore, s_met, {
            "config": {"depth_mode": "L4_L8", "n_layers": N_LAYERS, "w_bce": w_bce, "w_kd": w_kd,
                       "lam_sadl": 0.1, "in_dim": IN_DIM, "hidden": 384, "bn_dim": 192,
                       "kd_mode": "lpft_lora_soup_continuous_smooth_l1_logit"},
            "soup_deltas": soup_deltas,
            "lgo_folds": LGO_FOLDS_17,
            "fold_states": s_states, "fold_mus": s_mus, "fold_sds": s_sds,
            "fold_real_val_stats": s_stats,
            "ens_real_val_mu": s_mu, "ens_real_val_sd": s_sd,
            "threshold": s_thr, "disp_scale": s_sc,
            "winner_name": s_met["name"],
        }))

    # Strict zero-leakage selection rule: W_soup backbone ALREADY absorbed V-JEPA 2 continuous
    # distillation (w_kd=0.5) during Step 1 LP-FT LoRA fine-tuning, so all BCE-anchored heads
    # (w_bce >= 1.0, including w_kd=0.0 to avoid double-distillation) are JEPA-distilled.
    # Pick strictly by distill_score = 0.65*OOF17_AUC + 0.35*OOF17_Spearman.
    eligible_packs = [p for p in packs if p[2]["w_bce"] >= 1.0]
    _, best_ds, win_met, win_ckpt = max(eligible_packs, key=lambda p: p[1])
    pick_note = (
        f"Because W_soup backbone already absorbed V-JEPA 2 continuous distillation (w_kd=0.5) "
        f"during Step 1 LP-FT LoRA fine-tuning, selected among all BCE-anchored W_soup heads "
        f"(w_bce >= 1.0, allowing head w_kd=0.0 to avoid double-distillation) strictly by "
        f"distill_score = 0.65*OOF17_AUC + 0.35*OOF17_Spearman: {win_met['name']} "
        f"(OOF17={win_met['oof17_auc']:.4f}, Spearman={win_met['oof17_spearman']:.4f}, distill_score={best_ds:.4f})."
    )
    torch.save(win_ckpt, OUT_CKPT)

    fold_summary = [
        {k: fc[k] for k in ("fold", "held_out", "lp_warmup_val_auc", "epoch0_val_auc", "best_val_auc", "best_epoch", "elapsed_s")}
        for fc in fcks
    ]
    report = {
        "pick_note": pick_note,
        "lora_folds": fold_summary,
        "soup_ablation": ablation_rows,
        "v5_soup_winner": win_met,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWINNER: {win_met['name']} | {pick_note}")
    print("v5 Soup probes:", json.dumps(win_met["probes"], ensure_ascii=False))
    print(f"Saved {OUT_CKPT} & {OUT_REPORT} in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
