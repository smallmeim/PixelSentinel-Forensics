#!/usr/bin/env python
"""Export winning v5 DINOv2-Small L4_L8 (LP-FT LoRA Model Soup + V-JEPA 2 KD) to browser ONNX.

Single self-contained ~34 MB file (FP16-storage weights >=1024 elems + opset-17 Cast to FP32 compute,
zero LoRA ops at inference time, zero .data sidecar).

Outputs:
  ../truthlens_jepa_v5.onnx
  ../truthlens_jepa_v5_meta.json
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
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_eval_jepa import BottleneckMLP  # noqa: E402
from extract_dinov2 import LOCAL_DIR, MEAN, SIZE, STD  # noqa: E402
from export_v3_onnx import PROBES, _load_rgb_01, _make_session, convert_weights_to_fp16_storage  # noqa: E402

CKPT_PATH = HERE / "best_jepa_v5_soup.pt"
REPORT_PATH = HERE / "jepa_v5_report.json"
OLD_SPLIT_PATH = PARENT / "split_manifest.json"
V4_SPLIT_PATH = V4_DIR / "split_manifest_v4.json"
OUT_FP32_TMP = Path(r"D:\aigi\jepa_cache\truthlens_jepa_v5_fp32.onnx")
OUT_ONNX = PARENT / "truthlens_jepa_v5.onnx"
OUT_META = PARENT / "truthlens_jepa_v5_meta.json"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class TruthLensJEPAv5ONNX(nn.Module):
    """Merged 8-layer DINOv2-Small (W_soup) + 3-Fold block_l2 SADL-KD MLP ensemble."""

    def __init__(self, ckpt: Dict, dino_dir: Path = LOCAL_DIR):
        super().__init__()
        cfg = ckpt["config"]
        self.n_layers = int(cfg["n_layers"])
        assert self.n_layers == 8
        self.extract_layers = (4, 8)
        self.in_dim = int(cfg["in_dim"])
        hidden = int(cfg["hidden"])
        bn_dim = int(cfg["bn_dim"])

        full = Dinov2Model.from_pretrained(str(dino_dir), dtype=torch.float32, local_files_only=True)
        full.eval()
        self.embeddings = full.embeddings
        self.layers = nn.ModuleList(list(full.encoder.layer[: self.n_layers]))
        # Permanently merge Model Soup LoRA deltas into standard nn.Linear weights
        with torch.no_grad():
            for key, d in ckpt["soup_deltas"].items():
                parts = key.split(".")
                li = int(parts[1])
                pname = parts[3]
                lin = getattr(self.layers[li].attention, pname)
                lin.weight.add_(d.to(device=lin.weight.device, dtype=lin.weight.dtype))

        self.register_buffer("img_mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

        self.heads = nn.ModuleList()
        self.fold_mus = nn.ParameterList()
        self.fold_sds = nn.ParameterList()
        rmus, rsds = [], []
        for fi in range(3):
            h = BottleneckMLP(in_dim=self.in_dim, hidden=hidden, bn_dim=bn_dim, dropout=0.0)
            h.load_state_dict(ckpt["fold_states"][fi])
            h.eval()
            self.heads.append(h)
            self.fold_mus.append(nn.Parameter(ckpt["fold_mus"][fi].float(), requires_grad=False))
            self.fold_sds.append(nn.Parameter(ckpt["fold_sds"][fi].float(), requires_grad=False))
            rmu, rsd = ckpt["fold_real_val_stats"][fi]
            rmus.append(float(rmu))
            rsds.append(max(float(rsd), 1e-6))

        self.register_buffer("r_mus", torch.tensor(rmus, dtype=torch.float32))
        self.register_buffer("r_sds", torch.tensor(rsds, dtype=torch.float32))
        self.register_buffer("ens_mu", torch.tensor(float(ckpt["ens_real_val_mu"]), dtype=torch.float32))
        self.register_buffer("ens_sd", torch.tensor(max(float(ckpt["ens_real_val_sd"]), 1e-6), dtype=torch.float32))

    def _extract_feat(self, image_rgb: torch.Tensor) -> torch.Tensor:
        x = (image_rgb - self.img_mean) / self.img_std
        h = self.embeddings(x)
        parts: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers, start=1):
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            if idx in self.extract_layers:
                cls = h[:, 0, :]
                patch = h[:, 1:, :]
                mean = patch.mean(dim=1)
                var = ((patch - mean.unsqueeze(1)) ** 2).mean(dim=1)
                std = torch.sqrt(var + 1e-12)
                parts.extend([mean, std, cls])
        return torch.cat(parts, dim=1)

    def _block_l2(self, raw_f: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        z = (raw_f - mu) / sd
        n_blocks = self.in_dim // 384
        zb = z.view(z.shape[0], n_blocks, 384)
        zn = zb / torch.sqrt((zb * zb).sum(dim=2, keepdim=True) + 1e-12)
        return zn.view(z.shape[0], self.in_dim)

    def forward(self, image_rgb: torch.Tensor) -> torch.Tensor:
        raw_f = self._extract_feat(image_rgb)
        z_sum = None
        for fi in range(3):
            xf = self._block_l2(raw_f, self.fold_mus[fi], self.fold_sds[fi])
            lg, _ = self.heads[fi](xf)
            zf = (lg - self.r_mus[fi]) / self.r_sds[fi]
            z_sum = zf if z_sum is None else (z_sum + zf)
        mean_z = z_sum / 3.0
        out_z = (mean_z - self.ens_mu) / self.ens_sd
        return out_z.unsqueeze(1)


def main() -> int:
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    print(f"Loaded v5 Model Soup: {ckpt['winner_name']} (n_layers={ckpt['config']['n_layers']}, in_dim={ckpt['config']['in_dim']})", flush=True)

    model = TruthLensJEPAv5ONNX(ckpt, dino_dir=LOCAL_DIR).eval()

    # 1. Verify merged truncated forward vs HF Dinov2Model with identical merged weights
    ref_dino = Dinov2Model.from_pretrained(str(LOCAL_DIR), dtype=torch.float32, local_files_only=True).eval()
    with torch.no_grad():
        for key, d in ckpt["soup_deltas"].items():
            parts = key.split(".")
            lin = getattr(ref_dino.encoder.layer[int(parts[1])].attention, parts[3])
            lin.weight.add_(d.to(device=lin.weight.device, dtype=lin.weight.dtype))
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
    print(f"Feature parity (merged truncated vs HF Dinov2Model): max_abs_diff={f_diff:.2e}", flush=True)
    assert f_diff < 1e-4, f"Feature mismatch: {f_diff}"
    del ref_dino

    # 2. Export FP32 ONNX (opset 17, dynamo=False)
    OUT_FP32_TMP.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, SIZE, SIZE, dtype=torch.float32)
    print(f"Exporting FP32 ONNX -> {OUT_FP32_TMP}...", flush=True)
    torch.onnx.export(
        model, dummy, str(OUT_FP32_TMP),
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["image_rgb"], output_names=["world_z"],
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

    # 4. Parity check on 50 deterministic real_val + probes
    sess_fp32 = _make_session(OUT_FP32_TMP)
    sess_final = _make_session(OUT_ONNX)
    thr = float(ckpt["threshold"])
    scale = float(ckpt["disp_scale"])

    old_sp = json.loads(OLD_SPLIT_PATH.read_text(encoding="utf-8"))
    v4_sp = json.loads(V4_SPLIT_PATH.read_text(encoding="utf-8"))
    all_rval = [r["path"] for r in old_sp["genimage"] if r["split"] == "real_val"] + [
        r["path"] for r in v4_sp["v4_new"] if r["split"] == "real_val"
    ]
    val50 = random.Random(20261229).sample(all_rval, 50)
    v_diffs = [
        abs(float(sess_fp32.run(None, {"image_rgb": x})[0].ravel()[0]) - float(sess_final.run(None, {"image_rgb": x})[0].ravel()[0]))
        for x in (_load_rgb_01(Path(ps)) for ps in val50)
    ]
    print(f"real_val(50) FP32 vs Final-ONNX: max_abs_diff={max(v_diffs):.5f}, mean_abs_diff={np.mean(v_diffs):.5f}", flush=True)

    probe_out = {}
    pt_fp32_diffs, fp32_final_diffs, lats, flips = [], [], [], 0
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

    # 5. End-to-end 1,478-image benchmark through ACTUAL truthlens_jepa_v5.onnx
    print("\nRunning end-to-end FINAL v5 ONNX benchmark (200 each + full OOD)...", flush=True)
    rng = random.Random(20261228)  # exact same sample subset as v4 for apples-to-apples comparison!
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

    sr, soi, ss, sd = _run_ps(real_te), _run_ps(oi_te), _run_ps(sdxl_te), _run_ps(dalle_te)
    sg2, snb, shw, shr, sjoy = _run_ps(gpt2_te), _run_ps(nb2_te), _run_ps(hw_te), _run_ps(hr_te), _run_ps(joy_te)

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
    print("FINAL v5 ONNX Verified Metrics:", json.dumps(quant_metrics, ensure_ascii=False))

    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    meta = {
        "model_file": OUT_ONNX.name,
        "model_name": ckpt["winner_name"],
        "teacher": "V-JEPA 2 ViT-L (L8+L16+MaskedSurprise, 3-Fold LGO-17, GenImage + QwenImage + GPT-Image-2.5 + OpenImages_HR)",
        "student_backbone": "facebook/dinov2-small (Apache 2.0, truncated 8 layers L4+L8, LP-FT LoRA r=8 Model Soup merged) + 3-Fold block_l2 SADL-KD MLP",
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
        "lora_folds": rep["lora_folds"],
        "fp32_full_metrics": rep["v5_soup_winner"],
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
