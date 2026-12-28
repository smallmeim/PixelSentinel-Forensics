#!/usr/bin/env python
"""Export winning v4 DINOv2-Small (V-JEPA 2 v4 distilled) 3-Fold LGO-17 model to browser ONNX.

Uses fidelity-gated FP16-storage weights (>=1024 elems) + pure FP32 compute (opset 17 Cast),
matching onnxruntime-web 1.20.1 WASM cleanly with near-zero drift and zero flips.

Outputs:
  ../truthlens_jepa_v4.onnx       (single self-contained file, zero .data sidecar)
  ../truthlens_jepa_v4_meta.json
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import roc_auc_score
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
for p in (PARENT, V3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from extract_dinov2 import LOCAL_DIR, SIZE  # noqa: E402
from export_v3_onnx import PROBES, TruthLensJEPAv3ONNX, _load_rgb_01, _make_session, convert_weights_to_fp16_storage  # noqa: E402

STUDENT_CKPT = HERE / "best_jepa_v4_student.pt"
REPORT_PATH = HERE / "jepa_v4_report.json"
OLD_SPLIT_PATH = PARENT / "split_manifest.json"
V4_SPLIT_PATH = HERE / "split_manifest_v4.json"
OUT_FP32_TMP = Path(r"D:\aigi\jepa_cache\truthlens_jepa_v4_fp32.onnx")
OUT_ONNX = PARENT / "truthlens_jepa_v4.onnx"
OUT_META = PARENT / "truthlens_jepa_v4_meta.json"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def main() -> int:
    ckpt = torch.load(STUDENT_CKPT, map_location="cpu", weights_only=False)
    print(f"Loaded v4 student: {ckpt['winner_name']} (n_layers={ckpt['config']['n_layers']}, in_dim={ckpt['config']['in_dim']})", flush=True)

    model = TruthLensJEPAv3ONNX(ckpt, dino_dir=LOCAL_DIR).eval()

    # 1. Verify truncated feature extraction vs HF Dinov2Model
    ref_dino = Dinov2Model.from_pretrained(str(LOCAL_DIR), dtype=torch.float32, local_files_only=True).eval()
    probe_x = torch.from_numpy(_load_rgb_01(PROBES[0]))
    with torch.no_grad():
        f_trunc = model._extract_feat(probe_x)
        xn = (probe_x - model.img_mean) / model.img_std
        hs = ref_dino(pixel_values=xn, output_hidden_states=True).hidden_states
        ref_parts = []
        for li in model.extract_layers:
            hl = hs[li]
            ref_parts.extend([hl[:, 1:, :].mean(1), hl[:, 1:, :].std(1, unbiased=False), hl[:, 0, :]])
        f_ref = torch.cat(ref_parts, dim=1)
        f_diff = float((f_trunc - f_ref).abs().max().item())
    print(f"Feature parity (truncated vs HF Dinov2Model): max_abs_diff={f_diff:.2e}", flush=True)
    assert f_diff < 1e-4, f"Feature mismatch: {f_diff}"
    del ref_dino

    # 2. Export FP32 ONNX (opset 17, dynamo=False)
    OUT_FP32_TMP.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, SIZE, SIZE, dtype=torch.float32)
    print(f"Exporting FP32 ONNX -> {OUT_FP32_TMP}...", flush=True)
    torch.onnx.export(
        model,
        dummy,
        str(OUT_FP32_TMP),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image_rgb"],
        output_names=["world_z"],
        dynamic_axes={"image_rgb": {0: "batch"}, "world_z": {0: "batch"}},
        dynamo=False,
    )
    fp32_mb = OUT_FP32_TMP.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX size: {fp32_mb:.2f} MB", flush=True)

    # 3. Convert large weights (>=1024 elems) to FP16 storage + opset-17 Cast to FP32
    n_conv = convert_weights_to_fp16_storage(OUT_FP32_TMP, OUT_ONNX, min_numel=1024)
    sidecar = Path(str(OUT_ONNX) + ".data")
    assert not sidecar.exists(), f"Unexpected external data sidecar: {sidecar}"
    onnx.checker.check_model(str(OUT_ONNX))
    final_mb = OUT_ONNX.stat().st_size / (1024 * 1024)
    print(f"Saved {OUT_ONNX} ({final_mb:.2f} MB, converted {n_conv} weights -> FP16 storage); onnx.checker PASSED.", flush=True)

    # 4. Parity check on 50 deterministic real_val + 7 probes
    sess_fp32 = _make_session(OUT_FP32_TMP)
    sess_final = _make_session(OUT_ONNX)
    thr = float(ckpt["threshold"])
    scale = float(ckpt["disp_scale"])

    old_sp = json.loads(OLD_SPLIT_PATH.read_text(encoding="utf-8"))
    v4_sp = json.loads(V4_SPLIT_PATH.read_text(encoding="utf-8"))
    all_rval = [r["path"] for r in old_sp["genimage"] if r["split"] == "real_val"] + [
        r["path"] for r in v4_sp["v4_new"] if r["split"] == "real_val"
    ]
    rng_v = random.Random(20261228)
    val50 = rng_v.sample(all_rval, 50)
    v_diffs = []
    for ps in val50:
        x = _load_rgb_01(Path(ps))
        zf = float(sess_fp32.run(None, {"image_rgb": x})[0].ravel()[0])
        zq = float(sess_final.run(None, {"image_rgb": x})[0].ravel()[0])
        v_diffs.append(abs(zf - zq))
    print(f"real_val(50) FP32 vs Final-ONNX: max_abs_diff={max(v_diffs):.5f}, mean_abs_diff={np.mean(v_diffs):.5f}", flush=True)

    probe_out = {}
    pt_fp32_diffs, fp32_final_diffs, lats = [], [], []
    flips = 0
    _ = sess_final.run(None, {"image_rgb": _load_rgb_01(PROBES[0])})
    print(f"\n{'Probe':30s} | {'PyTorch':>8s} | {'FP32':>8s} | {'Final':>8s} | {'Prob':>6s} | {'Pred':>4s} | {'ms':>6s}")
    print("-" * 88)
    for p in PROBES:
        if not p.exists():
            continue
        x = _load_rgb_01(p)
        with torch.no_grad():
            zp = float(model(torch.from_numpy(x)).item())
        zf = float(sess_fp32.run(None, {"image_rgb": x})[0].ravel()[0])
        t0 = time.perf_counter()
        zq = float(sess_final.run(None, {"image_rgb": x})[0].ravel()[0])
        ms = (time.perf_counter() - t0) * 1000.0
        pt_fp32_diffs.append(abs(zp - zf))
        fp32_final_diffs.append(abs(zf - zq))
        lats.append(ms)
        if (zq >= thr) != (zf >= thr):
            flips += 1
        prob = _sigmoid((zq - thr) / max(scale, 1e-6))
        pred = "AI" if zq >= thr else "REAL"
        probe_out[p.name] = {
            "pt_z": round(zp, 4), "fp32_onnx_z": round(zf, 4), "final_onnx_z": round(zq, 4),
            "prob": round(prob, 4), "pred": pred, "cpu_ms": round(ms, 1),
        }
        print(f"{p.name:30s} | {zp:+8.3f} | {zf:+8.3f} | {zq:+8.3f} | {prob*100:5.1f}% | {pred:>4s} | {ms:6.1f}")
    print(f"PT vs FP32 max={max(pt_fp32_diffs):.2e} | FP32 vs Final max={max(fp32_final_diffs):.5f} | Flips={flips} | Mean CPU ms={np.mean(lats):.1f}")
    assert flips == 0, f"Detected {flips} probe flips!"

    # 5. End-to-end benchmark through ACTUAL truthlens_jepa_v4.onnx
    print("\nRunning end-to-end FINAL v4 ONNX benchmark (200 each + full OOD)...", flush=True)
    rng = random.Random(20261228)
    real_te = rng.sample([r["path"] for r in old_sp["genimage"] if r["split"] == "real_test"], 200)
    oi_te = rng.sample([r["path"] for r in v4_sp["v4_new"] if r["generator"] == "OpenImages_HR" and r["split"] == "real_test"], 200)
    sdxl_te = rng.sample([r["path"] for r in old_sp["genimage"] if r["generator"] == "SDXL"], 200)
    dalle_te = rng.sample([r["path"] for r in old_sp["genimage"] if r["generator"] == "DALLE2"], 200)
    gpt2_te = rng.sample([r["path"] for r in v4_sp["v4_blind"]["GPT-Image2"]], min(200, len(v4_sp["v4_blind"]["GPT-Image2"])))
    nb2_te = rng.sample([r["path"] for r in v4_sp["v4_blind"]["NanoBanana2"]], min(200, len(v4_sp["v4_blind"]["NanoBanana2"])))
    hw_te = [r["path"] for r in old_sp["ood"]["handwriting_99"]]
    hr_te = [r["path"] for r in old_sp["ood"]["real_highres"]]
    joy_te = [r["path"] for r in old_sp["ood"]["joycn_modern_ai"]]

    def _run_ps(ps: List[str]) -> np.ndarray:
        return np.asarray([float(sess_final.run(None, {"image_rgb": _load_rgb_01(Path(s))})[0].ravel()[0]) for s in ps], dtype=np.float64)

    sr = _run_ps(real_te)
    soi = _run_ps(oi_te)
    ss = _run_ps(sdxl_te)
    sd = _run_ps(dalle_te)
    sg2 = _run_ps(gpt2_te)
    snb = _run_ps(nb2_te)
    shw = _run_ps(hw_te)
    shr = _run_ps(hr_te)
    sjoy = _run_ps(joy_te)

    def _auc(pos, neg):
        return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))

    quant_metrics = {
        "sdxl_auc_200": round(_auc(ss, sr), 4),
        "dalle2_auc_200": round(_auc(sd, sr), 4),
        "legacy_unseen_mean_auc_200": round(0.5 * (_auc(ss, sr) + _auc(sd, sr)), 4),
        "gpt_image2_vs_oi_hr_auc_200": round(_auc(sg2, soi), 4),
        "gpt_image2_vs_real_test_auc_200": round(_auc(sg2, sr), 4),
        "gpt_image2_tpr_200": round(float(np.mean(sg2 >= thr)), 4),
        "nanobanana2_vs_oi_hr_auc_200": round(_auc(snb, soi), 4),
        "nanobanana2_vs_real_test_auc_200": round(_auc(snb, sr), 4),
        "nanobanana2_tpr_200": round(float(np.mean(snb >= thr)), 4),
        "modern_blind_mean_vs_oi_auc_200": round(0.5 * (_auc(sg2, soi) + _auc(snb, soi)), 4),
        "real_test_fpr_200": round(float(np.mean(sr >= thr)), 4),
        "openimages_hr_test_fpr_200": round(float(np.mean(soi >= thr)), 4),
        "handwriting_99_fpr": round(float(np.mean(shw >= thr)), 4),
        "real_highres_fpr": round(float(np.mean(shr >= thr)), 4),
        "joycn_modern_ai_tpr": round(float(np.mean(sjoy >= thr)), 4),
    }
    print("FINAL v4 ONNX Verified Metrics:", json.dumps(quant_metrics, ensure_ascii=False))

    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    meta = {
        "model_file": OUT_ONNX.name,
        "model_name": ckpt["winner_name"],
        "teacher": "V-JEPA 2 ViT-L (L8+L16+MaskedSurprise, 3-Fold LGO-17, GenImage + QwenImage + GPT-Image-2.5 + OpenImages_HR)",
        "student_backbone": f"facebook/dinov2-small (Apache 2.0, truncated {ckpt['config']['n_layers']} layers) + 3-Fold block_l2 SADL-KD MLP",
        "quantization": "FP16-storage weights (>=1024 elems) + pure FP32 compute (opset 17 Cast)",
        "compression_winner": "fp16_weights_fp32_compute",
        "opset": 17,
        "size_mb": round(final_mb, 2),
        "fp32_size_mb": round(fp32_mb, 2),
        "input": {
            "name": "image_rgb",
            "shape": ["batch", 3, 224, 224],
            "dtype": "float32",
            "range": "[0, 1]",
            "preprocess": "aspect-ratio-preserving short-side resize to 224 + center crop 224 (NO stretching; ImageNet norm baked inside graph)",
        },
        "output": {
            "name": "world_z",
            "shape": ["batch", 1],
            "dtype": "float32",
            "semantics": "combined real_val-standardized z-score; higher = more likely AI",
        },
        "calibration": {
            "threshold": round(thr, 6),
            "disp_scale": round(scale, 6),
            "prob_formula": "1 / (1 + Math.exp(-Math.max(-20, Math.min(20, (world_z - threshold) / disp_scale))))",
            "calibration_split": "3-Fold OOF internal-unseen 17 generators vs combined real_val (GenImage + OpenImages_HR + DailyBench_Real512, FPR <= 5%)",
        },
        "teacher_v4_full_metrics": rep["teacher_v4"],
        "fp32_full_metrics": rep["student_v4_winner"],
        "onnx_verified": {
            **quant_metrics,
            "real_val50_max_abs_diff": round(float(max(v_diffs)), 5),
            "real_val50_mean_abs_diff": round(float(np.mean(v_diffs)), 5),
            "max_abs_diff_pt_vs_fp32": float(max(pt_fp32_diffs)),
            "max_abs_diff_fp32_vs_final": round(float(max(fp32_final_diffs)), 5),
            "probe_flips_vs_fp32": flips,
            "mean_cpu_ms": round(float(np.mean(lats)), 1),
            "probes": probe_out,
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_ONNX} ({final_mb:.2f} MB) and {OUT_META}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
