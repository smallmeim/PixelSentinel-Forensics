#!/usr/bin/env python
"""Export Stream B (StandaloneHFNet 3-Fold LGO Ensemble) to browser-ready ONNX.

Input : image_rgb [B, 3, 256, 256] float32 in [0, 1] (short-side 256 + center crop 256)
Output: hf_z      [B, 1]           float32 (real_val-standardized z-score; higher = more AI)

Produces a single self-contained .onnx file (opset 17, zero external data sidecar)
plus hf_forensic_lgo3_meta.json, and verifies PyTorch vs ONNX Runtime CPU parity.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_hf_lgo import StandaloneHFNet, _pil_eval_crop  # noqa: E402

STREAM_B_PATH = Path(r"D:\aigi\jepa_cache\stream_b_oof.pt")
REPORT_V2_PATH = HERE / "jepa_v2_report.json"
OUT_ONNX = HERE / "hf_forensic_lgo3.onnx"
OUT_META = HERE / "hf_forensic_lgo3_meta.json"

TEST_IMAGES = [
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_homework.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_midjourney.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_ecommerce.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_camera.jpg"),
]


class HFEnsembleONNX(nn.Module):
    """Wraps 3 LGO folds of StandaloneHFNet + real_val standardization into one ONNX graph."""

    def __init__(
        self,
        fold_states: List[dict],
        fold_stats: List[Tuple[float, float]],
        ens_mu: float,
        ens_sd: float,
        emb_dim: int = 256,
    ):
        super().__init__()
        self.models = nn.ModuleList()
        mus, sds = [], []
        for st, (rmu, rsd) in zip(fold_states, fold_stats):
            m = StandaloneHFNet(emb_dim=emb_dim)
            m.load_state_dict(st)
            m.eval()
            self.models.append(m)
            mus.append(float(rmu))
            sds.append(max(float(rsd), 1e-6))
        self.register_buffer("fold_mus", torch.tensor(mus, dtype=torch.float32))
        self.register_buffer("fold_sds", torch.tensor(sds, dtype=torch.float32))
        self.register_buffer("ens_mu", torch.tensor(float(ens_mu), dtype=torch.float32))
        self.register_buffer("ens_sd", torch.tensor(max(float(ens_sd), 1e-6), dtype=torch.float32))

    def forward(self, image_rgb: torch.Tensor) -> torch.Tensor:
        z_sum = None
        for idx, m in enumerate(self.models):
            logit, _ = m(image_rgb)
            zf = (logit - self.fold_mus[idx]) / self.fold_sds[idx]
            z_sum = zf if z_sum is None else (z_sum + zf)
        mean_z = z_sum / float(len(self.models))
        out_z = (mean_z - self.ens_mu) / self.ens_sd
        return out_z.unsqueeze(1)


def main() -> int:
    sb = torch.load(STREAM_B_PATH, map_location="cpu", weights_only=False)
    ens_mu = float(np.mean(sb["oof_real_val_z"]))
    ens_sd = max(float(np.std(sb["oof_real_val_z"])), 1e-6)
    emb_dim = int(sb["config"]["emb_dim"])

    model = HFEnsembleONNX(sb["fold_states"], sb["fold_real_val_stats"], ens_mu, ens_sd, emb_dim=emb_dim)
    model.eval()

    dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32)
    print(f"Exporting {OUT_ONNX} (opset 17, dynamo=False)...", flush=True)
    torch.onnx.export(
        model,
        dummy,
        str(OUT_ONNX),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image_rgb"],
        output_names=["hf_z"],
        dynamic_axes={"image_rgb": {0: "batch"}, "hf_z": {0: "batch"}},
        dynamo=False,
    )

    sidecar = Path(str(OUT_ONNX) + ".data")
    assert not sidecar.exists(), f"Unexpected external data sidecar created: {sidecar}"

    # Verify via ONNX Runtime CPU
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(OUT_ONNX), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    latencies = []
    sample_scores = {}
    for p in TEST_IMAGES:
        if not p.exists():
            continue
        arr = _pil_eval_crop(str(p), mode="center", size=256).astype(np.float32) / 255.0
        x_np = arr.transpose(2, 0, 1)[None].copy()
        with torch.no_grad():
            pt_z = float(model(torch.from_numpy(x_np)).item())
        t0 = time.perf_counter()
        ort_z = float(sess.run(None, {"image_rgb": x_np})[0].ravel()[0])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        diff = abs(pt_z - ort_z)
        max_diff = max(max_diff, diff)
        sample_scores[p.name] = {"pt_z": round(pt_z, 5), "ort_z": round(ort_z, 5), "diff": round(diff, 7), "cpu_ms": round(lat_ms, 1)}
        print(f"  {p.name:20s}: pt={pt_z:+.4f}, ort={ort_z:+.4f}, diff={diff:.2e}, cpu={lat_ms:.1f}ms")

    assert max_diff < 1e-3, f"PyTorch vs ORT mismatch too large: {max_diff}"

    # Pull calibrated threshold & metrics from jepa_v2_report.json
    thr, disp_scale, metrics = 1.65, 1.0, {}
    if REPORT_V2_PATH.exists():
        rep = json.loads(REPORT_V2_PATH.read_text(encoding="utf-8"))
        sb_res = rep["results"]["stream_b"]
        thr = float(sb_res["threshold"])
        disp_scale = float(sb_res["disp_scale"])
        metrics = {
            "oof15_auc": sb_res["val_auc"],
            "seen_mean_auc": sb_res["seen_mean_auc"],
            "unseen_mean_auc": sb_res["unseen_mean_auc"],
            "sdxl_auc": sb_res["per_generator"]["SDXL"]["auc_vs_real"],
            "dalle2_auc": sb_res["per_generator"]["DALLE2"]["auc_vs_real"],
            "real_test_fpr": sb_res["real_test_fpr"],
            "handwriting_99_fpr": sb_res["ood"]["handwriting_99"]["fpr_at_thr"],
            "real_highres_fpr": sb_res["ood"]["real_highres"]["fpr_at_thr"],
            "joycn_modern_ai_tpr": sb_res["ood"]["joycn_modern_ai"]["tpr_at_thr"],
            "jpeg75_dalle2_auc": sb_res["robustness"]["jpeg75"]["dalle2_auc"],
        }

    size_mb = OUT_ONNX.stat().st_size / (1024 * 1024)
    meta = {
        "model_file": OUT_ONNX.name,
        "architecture": "StandaloneHFNet x3 (3-Fold LGO Ensemble: 30xSRM + NPR + Laplacian + SE + Rich/Poor Contrast)",
        "opset": 17,
        "size_mb": round(size_mb, 3),
        "input": {"name": "image_rgb", "shape": ["batch", 3, 256, 256], "dtype": "float32", "range": "[0, 1]", "preprocess": "aspect-ratio-preserving short-side resize to 256 + center crop 256 (NO stretching, NO mean/std norm)"},
        "output": {"name": "hf_z", "shape": ["batch", 1], "dtype": "float32", "semantics": "real_val-standardized z-score; higher = more likely AI"},
        "calibration": {
            "threshold": round(thr, 6),
            "disp_scale": round(disp_scale, 6),
            "prob_formula": "1 / (1 + exp(-clamp((hf_z - threshold) / disp_scale, -20, 20)))",
            "calibration_split": "3-fold OOF internal-unseen generators vs real_val (target real_val FPR <= 5%)",
        },
        "verified_metrics": metrics,
        "onnx_verify": {
            "max_abs_diff_vs_pytorch": float(max_diff),
            "mean_cpu_ms": round(float(np.mean(latencies)), 1) if latencies else None,
            "samples": sample_scores,
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {OUT_ONNX} ({size_mb:.2f} MB), max_diff={max_diff:.2e}, mean_cpu={meta['onnx_verify']['mean_cpu_ms']}ms")
    print(f"Saved metadata: {OUT_META}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
