#!/usr/bin/env python
"""Export winning v3 DINOv2-Small (V-JEPA 2 distilled) 3-Fold LGO model to browser ONNX.

Runs a strict zero-leakage fidelity comparison across 4 compression candidates against FP32 ONNX:
  1. int8_pc_all_qint8:              per-channel QInt8 MatMul+Gemm (excluding dynamic attn MatMul)
  2. int8_pc_backbone_qint8_fp16head: per-channel QInt8 backbone MatMul + FP16-storage MLP/Conv (FP32 compute)
  3. int8_pc_backbone_quint8_fp16head: per-channel QUInt8 backbone MatMul + FP16-storage MLP/Conv (FP32 compute)
  4. fp16_weights_fp32_compute:       FP16-storage weights (>=1024 elems) + pure FP32 compute (opset 17 Cast)

Selection rule (strictly on FP32 fidelity using 50 real_val images + 7 probes, zero test peeking):
  - Among the 3 INT8 candidates, keep those with val_max_diff <= 0.35 AND val_mean_diff <= 0.12 AND probe_flips == 0.
  - If any pass, pick lowest val_mean_diff (tie-break: smallest size_mb).
  - Otherwise, fall back to fp16_weights_fp32_compute.

Outputs:
  ../truthlens_jepa_v3.onnx       (single self-contained file, zero .data sidecar)
  ../truthlens_jepa_v3_meta.json
"""

from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from train_eval_jepa import BottleneckMLP  # noqa: E402
from extract_dinov2 import LOCAL_DIR, MEAN, SIZE, STD, _resize_short  # noqa: E402

STUDENT_CKPT = HERE / "best_jepa_v3_student.pt"
SPLIT_PATH = PARENT / "split_manifest.json"
CACHE_DIR = Path(r"D:\aigi\jepa_cache")
OUT_FP32_TMP = CACHE_DIR / "truthlens_jepa_v3_fp32.onnx"
OUT_ONNX = PARENT / "truthlens_jepa_v3.onnx"
OUT_META = PARENT / "truthlens_jepa_v3_meta.json"

PROBES = [
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_homework.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_camera.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_midjourney.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_ecommerce.jpg"),
    Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_street_diffusion.jpg"),
    Path(r"D:\aigi\datasets\user_cat_clean.png"),
    Path(r"D:\aigi\datasets\user_cat_video_screenshot.png"),
]


class TruthLensJEPAv3ONNX(nn.Module):
    """Unified truncated DINOv2-Small + 3-fold block_l2 SADL-KD MLP ensemble."""

    def __init__(self, ckpt: Dict, dino_dir: Path = LOCAL_DIR):
        super().__init__()
        cfg = ckpt["config"]
        self.n_layers = int(cfg["n_layers"])
        self.extract_layers = (4, 8) if self.n_layers == 8 else (4, 8, 12)
        self.in_dim = int(cfg["in_dim"])
        hidden = int(cfg["hidden"])
        bn_dim = int(cfg["bn_dim"])

        full = Dinov2Model.from_pretrained(str(dino_dir), dtype=torch.float32, local_files_only=True)
        full.eval()
        self.embeddings = full.embeddings
        self.layers = nn.ModuleList(list(full.encoder.layer[: self.n_layers]))
        # NOTE: In HF Dinov2Model, hidden_states[12] is layer[11] output BEFORE model.layernorm.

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


def _load_rgb_01(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = _resize_short(im.convert("RGB"), SIZE)
        w, h = im.size
        im = im.crop(((w - SIZE) // 2, (h - SIZE) // 2, (w - SIZE) // 2 + SIZE, (h - SIZE) // 2 + SIZE))
        return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _detect_dynamic_matmuls(onnx_path: Path) -> List[str]:
    m = onnx.load(str(onnx_path))
    init_names = {t.name for t in m.graph.initializer}
    return [n.name for n in m.graph.node if n.op_type == "MatMul" and not any(i in init_names for i in n.input)]


def convert_weights_to_fp16_storage(src_path: Path, dst_path: Path, min_numel: int = 1024) -> int:
    """Store large FP32 initializers as FLOAT16 with prepended opset-17 Cast-to-FP32 nodes.

    All compute stays strictly in FP32 for 100% onnxruntime-web WASM compatibility and near-zero drift.
    """
    m = onnx.load(str(src_path))
    new_inits = []
    cast_nodes = []
    converted_names = set()
    n_conv = 0

    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_numel and np.isfinite(arr).all() and float(np.max(np.abs(arr))) < 65000.0:
                fp16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_fp16_{n_conv}",
                    )
                )
                converted_names.add(init.name)
                n_conv += 1
                continue
        new_inits.append(init)

    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)

    if converted_names:
        kept_inputs = [inp for inp in m.graph.input if inp.name not in converted_names]
        del m.graph.input[:]
        m.graph.input.extend(kept_inputs)
        old_nodes = list(m.graph.node)
        del m.graph.node[:]
        m.graph.node.extend(cast_nodes + old_nodes)

    onnx.save(m, str(dst_path))
    return n_conv


def _make_session(onnx_path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def main() -> int:
    ckpt = torch.load(STUDENT_CKPT, map_location="cpu", weights_only=False)
    print(f"Loaded student: {ckpt['winner_name']} (n_layers={ckpt['config']['n_layers']}, in_dim={ckpt['config']['in_dim']})", flush=True)

    model = TruthLensJEPAv3ONNX(ckpt, dino_dir=LOCAL_DIR).eval()

    # 1. Verify truncated feature extraction matches HF Dinov2Model(output_hidden_states=True)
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

    # 2. Reuse existing FP32 ONNX if present, else export
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_FP32_TMP.exists() and OUT_FP32_TMP.stat().st_size > 10 * 1024 * 1024:
        print(f"Reusing existing FP32 ONNX: {OUT_FP32_TMP}", flush=True)
    else:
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

    # Verify PT vs FP32 ONNX on probes
    sess_fp32 = _make_session(OUT_FP32_TMP)
    thr = float(ckpt["threshold"])
    scale = float(ckpt["disp_scale"])
    probe_xs = [(p, _load_rgb_01(p)) for p in PROBES if p.exists()]
    pt_probe_z: Dict[str, float] = {}
    fp32_probe_z: Dict[str, float] = {}
    fp32_diffs = []
    for p, x in probe_xs:
        with torch.no_grad():
            zp = float(model(torch.from_numpy(x)).item())
        zf = float(sess_fp32.run(None, {"image_rgb": x})[0].ravel()[0])
        pt_probe_z[p.name] = zp
        fp32_probe_z[p.name] = zf
        fp32_diffs.append(abs(zp - zf))
    print(f"PT vs FP32-ONNX max_abs_diff on probes: {max(fp32_diffs):.2e}", flush=True)

    # 3. Detect dynamic activation x activation attention MatMuls
    mm_dyn = _detect_dynamic_matmuls(OUT_FP32_TMP)
    print(f"Detected {len(mm_dyn)} dynamic attention MatMul nodes (excluded from INT8 quantization).", flush=True)

    # 4. Build 4 compression candidates in CACHE_DIR
    sp = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    rng_val = random.Random(20261208)
    real_val_50 = rng_val.sample([r["path"] for r in sp["genimage"] if r["split"] == "real_val"], 50)
    val_xs = [_load_rgb_01(Path(ps)) for ps in real_val_50]
    fp32_val_z = np.array([float(sess_fp32.run(None, {"image_rgb": x})[0].ravel()[0]) for x in val_xs], dtype=np.float64)

    cand_defs: List[Tuple[str, str, Path]] = []
    temp_files: List[Path] = []

    p1 = CACHE_DIR / "cand_int8_pc_all_qint8.onnx"
    quantize_dynamic(
        model_input=str(OUT_FP32_TMP),
        model_output=str(p1),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=mm_dyn,
        extra_options={"MatMulConstBOnly": True},
    )
    cand_defs.append(("int8_pc_all_qint8", "INT8 dynamic per-channel QInt8 (MatMul+Gemm, excl. dynamic attn MatMul)", p1))
    temp_files.append(p1)

    p2_raw = CACHE_DIR / "cand_int8_pc_bb_qint8_raw.onnx"
    p2 = CACHE_DIR / "cand_int8_pc_backbone_qint8_fp16head.onnx"
    quantize_dynamic(
        model_input=str(OUT_FP32_TMP),
        model_output=str(p2_raw),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=mm_dyn,
        extra_options={"MatMulConstBOnly": True},
    )
    n2 = convert_weights_to_fp16_storage(p2_raw, p2, min_numel=1024)
    print(f"cand int8_pc_backbone_qint8_fp16head: converted {n2} remaining FP32 weights -> FP16 storage", flush=True)
    cand_defs.append(("int8_pc_backbone_qint8_fp16head", "INT8 dynamic per-channel QInt8 backbone MatMul + FP16-storage MLP/Conv (FP32 compute)", p2))
    temp_files.extend([p2_raw, p2])

    p3_raw = CACHE_DIR / "cand_int8_pc_bb_quint8_raw.onnx"
    p3 = CACHE_DIR / "cand_int8_pc_backbone_quint8_fp16head.onnx"
    quantize_dynamic(
        model_input=str(OUT_FP32_TMP),
        model_output=str(p3_raw),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        per_channel=True,
        nodes_to_exclude=mm_dyn,
        extra_options={"MatMulConstBOnly": True},
    )
    n3 = convert_weights_to_fp16_storage(p3_raw, p3, min_numel=1024)
    print(f"cand int8_pc_backbone_quint8_fp16head: converted {n3} remaining FP32 weights -> FP16 storage", flush=True)
    cand_defs.append(("int8_pc_backbone_quint8_fp16head", "INT8 dynamic per-channel QUInt8 backbone MatMul + FP16-storage MLP/Conv (FP32 compute)", p3))
    temp_files.extend([p3_raw, p3])

    p4 = CACHE_DIR / "cand_fp16_weights_fp32_compute.onnx"
    n4 = convert_weights_to_fp16_storage(OUT_FP32_TMP, p4, min_numel=1024)
    print(f"cand fp16_weights_fp32_compute: converted {n4} FP32 weights -> FP16 storage", flush=True)
    cand_defs.append(("fp16_weights_fp32_compute", "FP16-storage weights (>=1024 elems) + pure FP32 compute (opset 17 Cast)", p4))
    temp_files.append(p4)

    # 5. Evaluate all 4 candidates strictly on fidelity to FP32 ONNX (50 real_val + 7 probes)
    print(f"\n{'Candidate':35s} | {'SizeMB':>6s} | {'valMax':>7s} | {'valMean':>7s} | {'prbMax':>7s} | {'Flips':>5s} | {'CPUms':>6s}")
    print("-" * 92)
    cand_rows: List[Dict[str, Any]] = []
    for cname, cdesc, cpath in cand_defs:
        sess_c = _make_session(cpath)
        size_mb = cpath.stat().st_size / (1024 * 1024)
        # Warmup
        _ = sess_c.run(None, {"image_rgb": probe_xs[0][1]})
        val_z = np.array([float(sess_c.run(None, {"image_rgb": x})[0].ravel()[0]) for x in val_xs], dtype=np.float64)
        val_diffs = np.abs(val_z - fp32_val_z)
        val_max = float(np.max(val_diffs))
        val_mean = float(np.mean(val_diffs))

        prb_diffs = []
        flips = 0
        lats = []
        for p, x in probe_xs:
            t0 = time.perf_counter()
            zc = float(sess_c.run(None, {"image_rgb": x})[0].ravel()[0])
            lats.append((time.perf_counter() - t0) * 1000.0)
            zf = fp32_probe_z[p.name]
            prb_diffs.append(abs(zc - zf))
            if (zc >= thr) != (zf >= thr):
                flips += 1
        prb_max = float(max(prb_diffs))
        cpu_ms = float(np.mean(lats))
        print(f"{cname:35s} | {size_mb:6.2f} | {val_max:7.4f} | {val_mean:7.4f} | {prb_max:7.4f} | {flips:5d} | {cpu_ms:6.1f}", flush=True)
        cand_rows.append({
            "name": cname,
            "description": cdesc,
            "path": str(cpath),
            "size_mb": round(size_mb, 2),
            "val50_max_abs_diff": round(val_max, 5),
            "val50_mean_abs_diff": round(val_mean, 5),
            "probe_max_abs_diff": round(prb_max, 5),
            "probe_flips": flips,
            "mean_cpu_ms": round(cpu_ms, 1),
        })
        del sess_c

    # 6. Deterministic selection rule
    int8_passing = [
        r for r in cand_rows
        if r["name"] != "fp16_weights_fp32_compute"
        and r["val50_max_abs_diff"] <= 0.35
        and r["val50_mean_abs_diff"] <= 0.12
        and r["probe_flips"] == 0
    ]
    if int8_passing:
        winner = min(int8_passing, key=lambda r: (r["val50_mean_abs_diff"], r["size_mb"]))
        select_reason = f"INT8 candidate '{winner['name']}' passed strict fidelity gates (valMax<=0.35, valMean<=0.12, flips=0)."
    else:
        winner = next(r for r in cand_rows if r["name"] == "fp16_weights_fp32_compute")
        select_reason = "No INT8 candidate met strict fidelity gates (valMax<=0.35, valMean<=0.12, flips=0); selected fp16_weights_fp32_compute."

    print(f"\nSELECTED COMPRESSION: {winner['name']} ({winner['size_mb']:.2f} MB) — {select_reason}", flush=True)
    shutil.copy2(winner["path"], OUT_ONNX)
    sidecar = Path(str(OUT_ONNX) + ".data")
    assert not sidecar.exists(), f"Unexpected external data sidecar: {sidecar}"
    onnx.checker.check_model(str(OUT_ONNX))
    print("onnx.checker.check_model PASSED (zero .data sidecar).", flush=True)

    # Clean up temporary candidate files (keep OUT_FP32_TMP)
    for tf in temp_files:
        if tf.exists():
            tf.unlink()

    # 7. Final probe table & 878-image verification through the ACTUAL final OUT_ONNX
    sess_final = _make_session(OUT_ONNX)
    _ = sess_final.run(None, {"image_rgb": probe_xs[0][1]})
    print(f"\n{'Probe':30s} | {'PyTorch':>8s} | {'FP32':>8s} | {'Final':>8s} | {'Prob':>6s} | {'Pred':>4s} | {'ms':>6s}")
    print("-" * 88)
    probe_out = {}
    final_diffs, final_lats = [], []
    final_flips = 0
    for p, x in probe_xs:
        zp = pt_probe_z[p.name]
        zf = fp32_probe_z[p.name]
        t0 = time.perf_counter()
        zq = float(sess_final.run(None, {"image_rgb": x})[0].ravel()[0])
        ms = (time.perf_counter() - t0) * 1000.0
        final_diffs.append(abs(zf - zq))
        final_lats.append(ms)
        if (zq >= thr) != (zf >= thr):
            final_flips += 1
        prob = _sigmoid((zq - thr) / max(scale, 1e-6))
        pred = "AI" if zq >= thr else "REAL"
        probe_out[p.name] = {
            "pt_z": round(zp, 4),
            "fp32_onnx_z": round(zf, 4),
            "final_onnx_z": round(zq, 4),
            "prob": round(prob, 4),
            "pred": pred,
            "cpu_ms": round(ms, 1),
        }
        print(f"{p.name:30s} | {zp:+8.3f} | {zf:+8.3f} | {zq:+8.3f} | {prob*100:5.1f}% | {pred:>4s} | {ms:6.1f}")
    print(f"Max diff PT vs FP32-ONNX: {max(fp32_diffs):.2e} | Max diff FP32 vs Final-ONNX: {max(final_diffs):.5f} | Flips: {final_flips} | Mean CPU ms: {np.mean(final_lats):.1f}")

    print("\nRunning end-to-end FINAL ONNX benchmark (200 real_test, 200 SDXL, 200 DALLE2, 100 hw99, 64 hr, 114 joycn)...", flush=True)
    rng = random.Random(20261208)
    real_te = rng.sample([r["path"] for r in sp["genimage"] if r["split"] == "real_test"], 200)
    sdxl_te = rng.sample([r["path"] for r in sp["genimage"] if r["generator"] == "SDXL"], 200)
    dalle_te = rng.sample([r["path"] for r in sp["genimage"] if r["generator"] == "DALLE2"], 200)
    hw_te = [r["path"] for r in sp["ood"]["handwriting_99"]]
    hr_te = [r["path"] for r in sp["ood"]["real_highres"]]
    joy_te = [r["path"] for r in sp["ood"]["joycn_modern_ai"]]

    def _run_paths(ps: List[str]) -> np.ndarray:
        vals = []
        for p_s in ps:
            vals.append(float(sess_final.run(None, {"image_rgb": _load_rgb_01(Path(p_s))})[0].ravel()[0]))
        return np.asarray(vals, dtype=np.float64)

    sr = _run_paths(real_te)
    ss = _run_paths(sdxl_te)
    sd = _run_paths(dalle_te)
    shw = _run_paths(hw_te)
    shr = _run_paths(hr_te)
    sjoy = _run_paths(joy_te)

    def _auc(pos, neg):
        return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))

    quant_metrics = {
        "sdxl_auc_200": round(_auc(ss, sr), 4),
        "dalle2_auc_200": round(_auc(sd, sr), 4),
        "unseen_mean_auc_200": round(0.5 * (_auc(ss, sr) + _auc(sd, sr)), 4),
        "real_test_fpr_200": round(float(np.mean(sr >= thr)), 4),
        "handwriting_99_fpr": round(float(np.mean(shw >= thr)), 4),
        "real_highres_fpr": round(float(np.mean(shr >= thr)), 4),
        "joycn_modern_ai_tpr": round(float(np.mean(sjoy >= thr)), 4),
    }
    print("FINAL ONNX Verified Metrics:", json.dumps(quant_metrics, ensure_ascii=False))

    final_mb = OUT_ONNX.stat().st_size / (1024 * 1024)
    cand_summary = [{k: v for k, v in r.items() if k != "path"} for r in cand_rows]

    rep = json.loads((HERE / "jepa_v3_distill_report.json").read_text(encoding="utf-8"))
    meta = {
        "model_file": OUT_ONNX.name,
        "model_name": ckpt["winner_name"],
        "teacher": "V-JEPA 2 ViT-L (L8+L16+MaskedSurprise, 3-Fold LGO, 0.8527 Unseen AUC)",
        "student_backbone": f"facebook/dinov2-small (Apache 2.0, truncated {ckpt['config']['n_layers']} layers) + 3-Fold block_l2 SADL-KD MLP",
        "quantization": winner["description"],
        "compression_winner": winner["name"],
        "compression_reason": select_reason,
        "compression_candidates": cand_summary,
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
            "semantics": "real_val-standardized z-score; higher = more likely AI",
        },
        "calibration": {
            "threshold": round(thr, 6),
            "disp_scale": round(scale, 6),
            "prob_formula": "1 / (1 + Math.exp(-Math.max(-20, Math.min(20, (world_z - threshold) / disp_scale))))",
            "calibration_split": "3-Fold OOF internal-unseen generators vs real_val (target real_val FPR <= 5%)",
        },
        "fp32_full_metrics": {
            "oof15_auc": rep["student_result"]["val_auc"],
            "seen_mean_auc": rep["student_result"]["seen_mean_auc"],
            "unseen_mean_auc": rep["student_result"]["unseen_mean_auc"],
            "sdxl_auc": rep["student_result"]["per_generator"]["SDXL"]["auc_vs_real"],
            "dalle2_auc": rep["student_result"]["per_generator"]["DALLE2"]["auc_vs_real"],
            "real_test_fpr": rep["student_result"]["real_test_fpr"],
            "handwriting_99_fpr": rep["student_result"]["ood"]["handwriting_99"]["fpr_at_thr"],
            "real_highres_fpr": rep["student_result"]["ood"]["real_highres"]["fpr_at_thr"],
            "joycn_modern_ai_tpr": rep["student_result"]["ood"]["joycn_modern_ai"]["tpr_at_thr"],
            "jpeg75_unseen_auc": rep["student_result"]["robustness"]["jpeg75"]["unseen_mean_auc"],
            "resize512_jpeg80_unseen_auc": rep["student_result"]["robustness"]["resize512_jpeg80"]["unseen_mean_auc"],
        },
        "onnx_verified": {
            **quant_metrics,
            "max_abs_diff_pt_vs_fp32": float(max(fp32_diffs)),
            "max_abs_diff_fp32_vs_final": round(float(max(final_diffs)), 5),
            "probe_flips_vs_fp32": final_flips,
            "mean_cpu_ms": round(float(np.mean(final_lats)), 1),
            "probes": probe_out,
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_ONNX} ({final_mb:.2f} MB) and {OUT_META}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
