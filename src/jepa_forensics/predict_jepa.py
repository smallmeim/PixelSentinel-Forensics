#!/usr/bin/env python
"""Standalone CLI inference for V-JEPA 2 forensic detector (v2 Dual-Stream LGO + v1 compat).

Usage:
  D:\\aigi\\venv\\Scripts\\python.exe predict_jepa.py img1.jpg img2.png ...
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vjepa2_extractor as VE  # noqa: E402
from train_eval_jepa import BottleneckMLP, DualStreamMoEJEPA, _resize_short  # noqa: E402
from train_hf_lgo import StandaloneHFNet  # noqa: E402
from train_jepa_lgo import apply_norm, select_features  # noqa: E402

DEFAULT_V2_CKPT = HERE / "best_jepa_v2_dual.pt"
DEFAULT_V1_CKPT = HERE / "best_jepa_forensic.pt"


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def main() -> int:
    ap = argparse.ArgumentParser(description="Score images using trained V-JEPA 2 forensic model.")
    ap.add_argument("images", nargs="+", help="One or more image file paths")
    ap.add_argument("--ckpt", default=None, help="Checkpoint path (defaults to v2 dual if present)")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else (DEFAULT_V2_CKPT if DEFAULT_V2_CKPT.exists() else DEFAULT_V1_CKPT)
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["winner_arch"]
    thr = float(ckpt["threshold"])
    scale = float(ckpt.get("disp_scale", 1.0))
    ss = ckpt.get("surprise_stats")

    vjepa, mean, std, size = VE.load_vjepa2(VE.MODEL_ID, device=str(dev))
    masks = VE.build_checkerboard_masks(grid=size // 16, block=4, device=dev)

    if arch == "dual_lgo_v2":
        sa = ckpt["stream_a"]
        sb = ckpt["stream_b"]
        alpha = float(ckpt["alpha_jepa"])
        cfg_a = sa["config"]
        models_a = []
        for st in sa["fold_states"]:
            m = BottleneckMLP(in_dim=int(cfg_a["in_dim"]), hidden=512, bn_dim=256, dropout=0.35).to(dev)
            m.load_state_dict(st)
            m.eval()
            models_a.append(m)
        models_b = []
        for st in sb["fold_states"]:
            m = StandaloneHFNet(emb_dim=int(sb["config"]["emb_dim"])).to(dev)
            m.load_state_dict(st)
            m.eval()
            models_b.append(m)
        print(f"Loaded {ckpt['winner_name']} (arch=dual_lgo_v2, alpha_jepa={alpha:.2f}, thr={thr:.4f}) on {dev}\n")
        print(f"{'Image':32s} | {'Verdict':6s} | {'AI Prob':>7s} | {'Fused z':>8s} | {'JEPA z':>7s} | {'HF z':>7s} | {'SurpD2':>7s} | {'ms':>6s}")
        print("-" * 102)
    else:
        feat_mean = ckpt["feat_mean"].to(dev)
        feat_std = ckpt["feat_std"].to(dev)
        in_dim = int(feat_mean.numel())
        if arch == "linear":
            head = nn.Linear(in_dim, 1).to(dev)
        elif arch == "mlp":
            head = BottleneckMLP(in_dim=in_dim, hidden=512, bn_dim=256, dropout=0.35).to(dev)
        elif arch == "moe_jepa":
            head = DualStreamMoEJEPA(jepa_dim=in_dim, emb_dim=256, n_experts=4, bn_dim=128).to(dev)
        else:
            raise ValueError(f"Unknown architecture: {arch}")
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        print(f"Loaded {ckpt['winner_name']} (arch={arch}, thr={thr:.4f}) on {dev}\n")
        print(f"{'Image':32s} | {'Verdict':6s} | {'AI Prob':>7s} | {'Logit':>8s} | {'JEPA':>7s} | {'HF':>7s} | {'SurpD2':>7s} | {'ms':>6s}")
        print("-" * 102)

    for img_path in args.images:
        p = Path(img_path)
        t0 = time.perf_counter()
        with Image.open(p) as im:
            im = im.convert("RGB")
            pv = VE.preprocess_pil_to_video_tensor(im, size=size, mean=mean, std=std, mode="center").unsqueeze(0)
            im_c = _resize_short(im, size)
            w, h = im_c.size
            im_c = im_c.crop(((w - size) // 2, (h - size) // 2, (w - size) // 2 + size, (h - size) // 2 + size))
            rgb = torch.from_numpy(np.asarray(im_c, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)

        feats, surp, _ = VE.extract_batch(vjepa, pv, masks)

        with torch.no_grad():
            if arch == "dual_lgo_v2":
                xa_raw = select_features(feats, surp, cfg_a["feat_mode"]).to(dev)
                za_folds = []
                for m, mu, sd, (rmu, rsd) in zip(models_a, sa["fold_mus"], sa["fold_sds"], sa["fold_real_val_stats"]):
                    xa = apply_norm(xa_raw, mu.to(dev), sd.to(dev), cfg_a["feat_mode"], cfg_a["norm_mode"])
                    lg, _ = m(xa)
                    za_folds.append((float(lg.item()) - rmu) / max(rsd, 1e-6))
                z_a = (float(np.mean(za_folds)) - float(sa["ens_real_val_mu"])) / max(float(sa["ens_real_val_sd"]), 1e-6)

                zb_folds = []
                for m, (rmu, rsd) in zip(models_b, sb["fold_real_val_stats"]):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        lg, _ = m(rgb)
                    zb_folds.append((float(lg.float().item()) - rmu) / max(rsd, 1e-6))
                z_b = (float(np.mean(zb_folds)) - float(sb["ens_real_val_mu"])) / max(float(sb["ens_real_val_sd"]), 1e-6)

                score = alpha * z_a + (1.0 - alpha) * z_b
                l_j, l_h = z_a, z_b
            else:
                x = (torch.cat([feats.float(), surp.float()], dim=1).to(dev) - feat_mean) / feat_std
                if arch == "linear":
                    score = float(head(x).squeeze(-1).item())
                    l_j, l_h = score, float("nan")
                elif arch == "mlp":
                    lg, _ = head(x)
                    score = float(lg.item())
                    l_j, l_h = score, float("nan")
                else:
                    lg, lj, lh, _, _ = head(x, rgb)
                    score, l_j, l_h = float(lg.item()), float(lj.item()), float(lh.item())

        surp_d2 = float("nan")
        if ss is not None:
            z = ((surp.float().cpu() - ss["mean"]) / ss["std"] - ss["location"]).numpy()
            prec = ss["precision"].numpy()
            surp_d2 = float(np.sum((z @ prec) * z, axis=1)[0])

        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        prob = _sigmoid((score - thr) / max(scale, 1e-6))
        verdict = "AI" if score >= thr else "REAL"
        j_str = f"{l_j:7.3f}"
        h_str = f"{l_h:7.3f}" if math.isfinite(l_h) else "    N/A"
        s_str = f"{surp_d2:7.2f}" if math.isfinite(surp_d2) else "    N/A"
        print(f"{p.name:32s} | {verdict:6s} | {prob*100:6.1f}% | {score:8.3f} | {j_str} | {h_str} | {s_str} | {ms:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
