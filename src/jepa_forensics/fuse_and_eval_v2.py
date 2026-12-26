#!/usr/bin/env python
"""Step 3 (v2): Decoupled OOF Late Fusion & Evaluation for Stream A (V-JEPA 2) + Stream B (HF SRM+NPR).

Strictly selects convex fusion weight alpha in [0, 1] and decision threshold thr
on 3-fold OOF internal-unseen predictions (15 seen generators vs real_val).
SDXL, DALLE2, and all OOD sets remain 100% blind.

Saves:
  - jepa_forensics/best_jepa_v2_dual.pt
  - jepa_forensics/jepa_v2_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_eval_jepa import calibrate_threshold_on_val, evaluate_model_scores, safe_auc  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
OUT_CKPT = HERE / "best_jepa_v2_dual.pt"
OUT_REPORT = HERE / "jepa_v2_report.json"


def _restd(arr: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (arr.astype(np.float64) - mu) / max(sd, 1e-6)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-a", default=str(CACHE_DIR / "stream_a_blockl2_oof.pt"))
    ap.add_argument("--stream-b", default=str(CACHE_DIR / "stream_b_oof.pt"))
    ap.add_argument("--out-ckpt", default=str(OUT_CKPT))
    ap.add_argument("--out-report", default=str(OUT_REPORT))
    ap.add_argument("--no-save-ckpt", action="store_true")
    args = ap.parse_args()

    clean = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    sa = torch.load(args.stream_a, map_location="cpu", weights_only=False)
    sb = torch.load(args.stream_b, map_location="cpu", weights_only=False)

    splits = np.array(clean["splits"])
    gens = np.array(clean["generators"])
    idx_rtr = np.where(splits == "real_train")[0]
    idx_ste = np.where(splits == "fake_seen_test")[0]
    idx_ute = np.where(splits == "fake_unseen_test")[0]
    g_ste = [str(gens[i]) for i in idx_ste]
    g_ute = [str(gens[i]) for i in idx_ute]
    ood_names = {k: ood[k]["names"] for k in sa["ood_z"]}

    # Re-standardize each stream's ensemble scores using ONLY its real_val mean & std
    a_mu, a_sd = float(np.mean(sa["oof_real_val_z"])), max(float(np.std(sa["oof_real_val_z"])), 1e-6)
    b_mu, b_sd = float(np.mean(sb["oof_real_val_z"])), max(float(np.std(sb["oof_real_val_z"])), 1e-6)

    def _norm_pack(p: Dict[str, Any], mu: float, sd: float) -> Dict[str, Any]:
        return {
            "rva": _restd(p["oof_real_val_z"], mu, sd),
            "fva": _restd(p["oof_fake_seen_val_z"], mu, sd),
            "rte": _restd(p["real_test_z"], mu, sd),
            "ste": _restd(p["fake_seen_test_z"], mu, sd),
            "ute": _restd(p["fake_unseen_test_z"], mu, sd),
            "ood": {k: _restd(v, mu, sd) for k, v in p["ood_z"].items()},
            "rob": {deg: {sn: _restd(v, mu, sd) for sn, v in dmap.items()} for deg, dmap in p["rob_z"].items()},
        }

    A = _norm_pack(sa, a_mu, a_sd)
    B = _norm_pack(sb, b_mu, b_sd)
    y_oof = np.concatenate([np.zeros(len(A["rva"])), np.ones(len(A["fva"]))])

    # Sweep alpha STRICTLY maximizing 3-fold OOF internal-unseen AUC
    alpha_grid = [round(x * 0.05, 2) for x in range(21)]
    alpha_rows = []
    best_alpha, best_oof = 0.5, -1.0
    for al in alpha_grid:
        s_va = np.concatenate([al * A["rva"] + (1.0 - al) * B["rva"], al * A["fva"] + (1.0 - al) * B["fva"]])
        auc_oof = safe_auc(y_oof, s_va)
        alpha_rows.append({"alpha_jepa": al, "oof_unseen_auc": round(auc_oof, 5)})
        if auc_oof > best_oof:
            best_oof = auc_oof
            best_alpha = al

    print(f"Selected alpha_jepa={best_alpha:.2f} strictly by 3-fold OOF15 AUC={best_oof:.4f}\n", flush=True)

    def _eval_blend(label: str, al: float) -> Dict[str, Any]:
        s_va = np.concatenate([al * A["rva"] + (1.0 - al) * B["rva"], al * A["fva"] + (1.0 - al) * B["fva"]])
        s_rte = al * A["rte"] + (1.0 - al) * B["rte"]
        s_ste = al * A["ste"] + (1.0 - al) * B["ste"]
        s_ute = al * A["ute"] + (1.0 - al) * B["ute"]
        ood_s = {k: (al * A["ood"][k] + (1.0 - al) * B["ood"][k], ood_names[k]) for k in A["ood"]}
        rob_s = {
            deg: {sn: al * A["rob"][deg][sn] + (1.0 - al) * B["rob"][deg][sn] for sn in A["rob"][deg]}
            for deg in A["rob"]
        }
        return evaluate_model_scores(
            label, s_va, y_oof, s_rte, s_ste, g_ste, s_ute, g_ute, ood_s, rob_s, is_logit=False
        )

    res_a = _eval_blend("StreamA_VJEPA2_LGO3", 1.0)
    res_b = _eval_blend("StreamB_HF_SRM_NPR_LGO3", 0.0)
    res_f = _eval_blend(f"DualLateFusion_alpha{best_alpha:.2f}", best_alpha)

    # Also log fixed balanced 0.50 reference row (never chosen over OOF-optimal alpha)
    res_50 = _eval_blend("DualLateFusion_fixed0.50_ref", 0.50)

    for rr in (res_a, res_b, res_f, res_50):
        sd = rr["per_generator"]["SDXL"]["auc_vs_real"]
        dl = rr["per_generator"]["DALLE2"]["auc_vs_real"]
        j75 = rr["robustness"]["jpeg75"]
        r512 = rr["robustness"]["resize512_jpeg80"]
        print(
            f"{rr['name']:28s} | OOF15={rr['val_auc']:.4f} | seen={rr['seen_mean_auc']:.4f} | "
            f"UNSEEN={rr['unseen_mean_auc']:.4f} (SDXL={sd:.4f}, DALLE2={dl:.4f}) | "
            f"rtFPR={rr['real_test_fpr']:.4f} | hwFPR={rr['ood']['handwriting_99']['fpr_at_thr']:.4f} | "
            f"hrFPR={rr['ood']['real_highres']['fpr_at_thr']:.4f} | joyTPR={rr['ood']['joycn_modern_ai']['tpr_at_thr']:.4f} | "
            f"jpg75={j75['unseen_mean_auc']:.4f} ({j75['sdxl_auc']:.3f}/{j75['dalle2_auc']:.3f}) | "
            f"512q80={r512['unseen_mean_auc']:.4f}",
            flush=True,
        )

    # Fit surprise_stats on real_train for CLI reporting
    S_all = clean["surprise"].float()
    sm = S_all[idx_rtr].mean(dim=0)
    ss = S_all[idx_rtr].std(dim=0, unbiased=False).clamp_min(1e-6)
    lw_s = LedoitWolf().fit(((S_all[idx_rtr] - sm) / ss).numpy())

    ckpt = {
        "winner_arch": "dual_lgo_v2",
        "winner_name": res_f["name"],
        "alpha_jepa": float(best_alpha),
        "threshold": float(res_f["threshold"]),
        "disp_scale": float(res_f["disp_scale"]),
        "stream_a": {
            "config": sa["config"],
            "fold_states": sa["fold_states"],
            "fold_mus": sa["fold_mus"],
            "fold_sds": sa["fold_sds"],
            "fold_real_val_stats": sa["fold_real_val_stats"],
            "ens_real_val_mu": a_mu,
            "ens_real_val_sd": a_sd,
        },
        "stream_b": {
            "config": sb["config"],
            "fold_states": sb["fold_states"],
            "fold_real_val_stats": sb["fold_real_val_stats"],
            "ens_real_val_mu": b_mu,
            "ens_real_val_sd": b_sd,
        },
        "surprise_stats": {
            "mean": sm.cpu(),
            "std": ss.cpu(),
            "location": torch.from_numpy(lw_s.location_.astype(np.float32)),
            "precision": torch.from_numpy(lw_s.precision_.astype(np.float32)),
        },
        "metrics_summary": {
            "oof15_auc": res_f["val_auc"],
            "seen_mean_auc": res_f["seen_mean_auc"],
            "unseen_mean_auc": res_f["unseen_mean_auc"],
            "real_test_fpr": res_f["real_test_fpr"],
            "handwriting_99_fpr": res_f["ood"]["handwriting_99"]["fpr_at_thr"],
        },
    }
    out_ckpt = Path(args.out_ckpt)
    out_report = Path(args.out_report)
    if not args.no_save_ckpt:
        torch.save(ckpt, out_ckpt)

    report = {
        "version": "v2_decoupled_lgo3",
        "stream_a_path": args.stream_a,
        "stream_b_path": args.stream_b,
        "lgo_folds": sa["lgo_folds"],
        "stream_a_config": sa["config"],
        "stream_a_ablation": sa.get("ablation"),
        "stream_b_config": sb["config"],
        "stream_b_fold_val_aucs": sb["fold_val_aucs"],
        "alpha_sweep_oof15": alpha_rows,
        "selected_alpha_jepa": best_alpha,
        "results": {
            "stream_a": res_a,
            "stream_b": res_b,
            "dual_fusion_oof_selected": res_f,
            "dual_fusion_fixed_050_ref": res_50,
        },
    }
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.no_save_ckpt:
        print(f"\nSaved {out_ckpt} ({out_ckpt.stat().st_size/1e6:.2f} MB) and {out_report}")
    else:
        print(f"\nSaved {out_report} (checkpoint skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
