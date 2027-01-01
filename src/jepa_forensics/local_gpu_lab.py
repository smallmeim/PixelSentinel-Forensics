#!/usr/bin/env python
"""100% Offline Local GPU Comparison Workbench: V-JEPA 2 v4 Teacher vs truthlens_jepa_v5.onnx.

Runs side-by-side inference on any image:
  1. Local Full GPU Teacher: Meta V-JEPA 2 ViT-L (1.3 GB, bfloat16 on CUDA)
     + 14-d masked checkerboard prediction surprise + live 16x16 surprise heatmap
     + 3-Fold LGO-17 BottleneckMLP (v4_modern/best_jepa_v4_teacher.pt)
  2. Deployed Browser Student: truthlens_jepa_v5.onnx (34.24 MB, FP16-storage / FP32 compute)

Usage:
  Self-test:   D:\\aigi\\venv\\Scripts\\python.exe local_gpu_lab.py --self-test
  Web server:  D:\\aigi\\venv\\Scripts\\python.exe local_gpu_lab.py --host 127.0.0.1 --port 8789
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import IJepaModel

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vjepa2_extractor as VE  # noqa: E402
from train_eval_jepa import BottleneckMLP, _resize_short  # noqa: E402
from train_jepa_lgo import apply_norm, select_features  # noqa: E402

TEACHER_CKPT = HERE / "v4_modern" / "best_jepa_v4_teacher.pt"
DUAL_TEACHER_CKPT = HERE / "v7_ijepa" / "best_jepa_v7_dual_teacher.pt"
IJEPA_MODEL_DIR = Path(r"D:\aigi\jepa_cache\ijepa_vith14_1k")
IJEPA_LAYERS = (16, 24, 32)
STUDENT_V7_ONNX = HERE / "truthlens_jepa_v7.onnx"
STUDENT_V7_META = HERE / "truthlens_jepa_v7_meta.json"
STUDENT_V5_ONNX = HERE / "truthlens_jepa_v5.onnx"
STUDENT_V5_META = HERE / "truthlens_jepa_v5_meta.json"
STUDENT_SIZE = 224

SAMPLE_DEFS: List[Tuple[str, str, str, Path]] = [
    ("real_homework.jpg", "实拍作业", "REAL", Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_homework.jpg")),
    ("real_camera.jpg", "实拍相机", "REAL", Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\real_camera.jpg")),
    ("ai_midjourney.jpg", "AI · Midjourney", "AI", Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_midjourney.jpg")),
    ("ai_street_diffusion.jpg", "AI · 街景扩散", "AI", Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples\ai_street_diffusion.jpg")),
    ("user_cat_clean.png", "实拍猫图(干净)", "REAL", Path(r"D:\aigi\datasets\user_cat_clean.png")),
    ("user_cat_video_screenshot.png", "实拍猫图(视频截图)", "REAL", Path(r"D:\aigi\datasets\user_cat_video_screenshot.png")),
]
SAMPLE_MAP: Dict[str, Tuple[str, str, Path]] = {
    name: (label, expected, path) for name, label, expected, path in SAMPLE_DEFS if path.exists()
}
MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
MAX_BODY_BYTES = 40 * 1024 * 1024


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _center_crop_square(im: Image.Image, size: int) -> Image.Image:
    im_r = _resize_short(im, size)
    w, h = im_r.size
    x0, y0 = (w - size) // 2, (h - size) // 2
    return im_r.crop((x0, y0, x0 + size, y0 + size))


def _pil_to_student_input(im: Image.Image, size: int = STUDENT_SIZE) -> np.ndarray:
    im_c = _center_crop_square(im, size)
    arr = np.asarray(im_c, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...].copy()


def _pil_to_b64_jpeg(im: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_vjepa_with_map(
    model: Any,
    pixel_values_videos: torch.Tensor,
    masks: List[Tuple[torch.Tensor, torch.Tensor]],
    layer_indices: Tuple[int, ...] = VE.LAYER_INDICES,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Single-image/batch Pass 1 + Pass 2 matching vjepa2_extractor.extract_batch, keeping cos_map."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pv = pixel_values_videos.to(device=dev, dtype=dtype, non_blocking=True)
    bsz = pv.shape[0]

    with torch.no_grad():
        out1 = model(pixel_values_videos=pv, skip_predictor=True, output_hidden_states=True)
        hs = out1.hidden_states
        valid_layers = [min(li, len(hs) - 1) for li in layer_indices]
        parts = []
        for li in valid_layers:
            h = hs[li].float()
            parts.append(h.mean(dim=1))
            parts.append(h.std(dim=1, unbiased=False))
        feats_f16 = torch.cat(parts, dim=1).to(torch.float16)

        z_raw = out1.last_hidden_state.float()
        z_ln = F.layer_norm(z_raw, (z_raw.shape[-1],), eps=1e-6)
        z_ln_n = F.normalize(z_ln, dim=-1)

        n_tokens = z_raw.shape[1]
        cos_map_flat = torch.zeros(bsz, n_tokens, dtype=torch.float32, device=dev)
        l2_map_flat = torch.zeros(bsz, n_tokens, dtype=torch.float32, device=dev)

        for ctx_1d, tgt_1d in masks:
            ctx_b = ctx_1d.unsqueeze(0).expand(bsz, -1).contiguous()
            tgt_b = tgt_1d.unsqueeze(0).expand(bsz, -1).contiguous()
            out2 = model(
                pixel_values_videos=pv,
                context_mask=[ctx_b],
                target_mask=[tgt_b],
                skip_predictor=False,
            )
            pred = out2.predictor_output.last_hidden_state.float()
            pred_ln = F.layer_norm(pred, (pred.shape[-1],), eps=1e-6)
            pred_ln_n = F.normalize(pred_ln, dim=-1)

            tgt_ln = z_ln.index_select(1, tgt_1d)
            tgt_ln_n = z_ln_n.index_select(1, tgt_1d)

            cos_ln = (pred_ln_n * tgt_ln_n).sum(dim=-1)
            cos_dist = (1.0 - cos_ln).clamp(0.0, 2.0)
            l2_dist = torch.norm(pred_ln - tgt_ln, p=2, dim=-1)

            cos_map_flat[:, tgt_1d] = cos_dist
            l2_map_flat[:, tgt_1d] = l2_dist

        g = int(round(n_tokens ** 0.5))
        cos_map = cos_map_flat.reshape(bsz, g, g)
        l2_map = l2_map_flat.reshape(bsz, g, g)
        surp_f32 = VE._compute_surprise_stats(cos_map, l2_map)
        return feats_f16, surp_f32, cos_map[0].detach().cpu().numpy().astype(np.float32)


def _block_l2_generic(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, block_dim: int = 1280) -> torch.Tensor:
    z = (x - mu) / sd
    D = z.shape[1]
    nb = D // block_dim
    zb = z.view(z.shape[0], nb, block_dim)
    zn = F.normalize(zb, p=2, dim=2, eps=1e-6)
    return zn.view(z.shape[0], D)


class LocalDualLabEngine:
    def __init__(self, student_tag: str = "auto") -> None:
        self.lock = threading.Lock()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "CPU"
        self.use_dual = DUAL_TEACHER_CKPT.exists() and (IJEPA_MODEL_DIR / "config.json").exists()

        print(f"Loading V-JEPA 2 ViT-L teacher from local cache on {self.dev} ({self.gpu_name})...", flush=True)
        self.vjepa, self.mean, self.std, self.vjepa_size = VE.load_vjepa2(VE.MODEL_ID, device=str(self.dev))
        self.masks = VE.build_checkerboard_masks(grid=self.vjepa_size // 16, block=4, device=self.dev)

        tck = torch.load(TEACHER_CKPT, map_location="cpu", weights_only=False)
        tcfg = tck["config"]
        self.t_feat_mode = str(tcfg["feat_mode"])
        self.t_norm_mode = str(tcfg["norm_mode"])
        self.t_in_dim = int(tcfg["in_dim"])
        self.t_hidden = int(tcfg["hidden"])
        self.t_bn_dim = int(tcfg["bn_dim"])
        self.t_mus = [x.to(self.dev) for x in tck["fold_mus"]]
        self.t_sds = [x.to(self.dev) for x in tck["fold_sds"]]
        self.t_rstats = [(float(a), max(float(b), 1e-6)) for a, b in tck["fold_real_val_stats"]]
        self.t_ens_mu = float(tck["ens_real_val_mu"])
        self.t_ens_sd = max(float(tck["ens_real_val_sd"]), 1e-6)
        self.t_thr = float(tck["threshold"])
        self.t_scale = max(float(tck.get("disp_scale", 1.0)), 1e-6)
        self.t_heads: List[BottleneckMLP] = []
        for st in tck["fold_states"]:
            h = BottleneckMLP(in_dim=self.t_in_dim, hidden=self.t_hidden, bn_dim=self.t_bn_dim, dropout=0.0).to(self.dev)
            h.load_state_dict(st)
            h.eval()
            self.t_heads.append(h)

        # Optional Dual-JEPA upgrade: Meta native Image-JEPA (ViT-H/14)
        self.ijepa = None
        self.ij_heads: List[BottleneckMLP] = []
        self.alpha_vj = 1.0
        if self.use_dual:
            print(f"Loading I-JEPA ViT-H/14 from {IJEPA_MODEL_DIR}...", flush=True)
            ij_dtype = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
            self.ijepa = IJepaModel.from_pretrained(str(IJEPA_MODEL_DIR), dtype=ij_dtype, local_files_only=True).to(self.dev).eval()
            pp_path = IJEPA_MODEL_DIR / "preprocessor_config.json"
            pp_cfg = json.loads(pp_path.read_text(encoding="utf-8")) if pp_path.exists() else {}
            self.ij_mean = tuple(float(x) for x in pp_cfg.get("image_mean", (0.5, 0.5, 0.5)))
            self.ij_std = tuple(float(x) for x in pp_cfg.get("image_std", (0.5, 0.5, 0.5)))
            sz = pp_cfg.get("size", 224)
            self.ij_size = int(sz.get("height", 224)) if isinstance(sz, dict) else int(sz)

            dck = torch.load(DUAL_TEACHER_CKPT, map_location="cpu", weights_only=False)
            self.alpha_vj = float(dck["alpha_vj"])
            self.t_ens_mu = float(dck["ens_real_val_mu"])
            self.t_ens_sd = max(float(dck["ens_real_val_sd"]), 1e-6)
            self.t_thr = float(dck["threshold"])
            self.t_scale = max(float(dck.get("disp_scale", 1.0)), 1e-6)

            ij_ck = dck["ijepa"]
            self.ij_slices = ij_ck["slices"]
            self.ij_in_dim = int(ij_ck["in_dim"])
            self.ij_mus = [x.to(self.dev) for x in ij_ck["fold_mus"]]
            self.ij_sds = [x.to(self.dev) for x in ij_ck["fold_sds"]]
            self.ij_rstats = [(float(a), max(float(b), 1e-6)) for a, b in ij_ck["fold_real_val_stats"]]
            for st in ij_ck["fold_states"]:
                h = BottleneckMLP(in_dim=self.ij_in_dim, hidden=384, bn_dim=192, dropout=0.0).to(self.dev)
                h.load_state_dict(st)
                h.eval()
                self.ij_heads.append(h)
            self.t_name = f"Dual-JEPA ({self.alpha_vj:.1f}*V-JEPA2 + {1-self.alpha_vj:.1f}*I-JEPA ViT-H/14)"
        else:
            self.t_name = "V-JEPA 2 ViT-L (v4 Teacher, L8+L16+Surprise)"

        if student_tag == "v5" or (student_tag == "auto" and not STUDENT_V7_ONNX.exists()):
            s_onnx, s_meta = STUDENT_V5_ONNX, STUDENT_V5_META
        else:
            s_onnx, s_meta = STUDENT_V7_ONNX, STUDENT_V7_META

        print(f"Loading student ONNX from {s_onnx}...", flush=True)
        meta = json.loads(s_meta.read_text(encoding="utf-8"))
        self.s_name = str(meta["model_file"])
        self.s_size_mb = float(meta["size_mb"])
        self.s_thr = float(meta["calibration"]["threshold"])
        self.s_scale = max(float(meta["calibration"]["disp_scale"]), 1e-6)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s_sess = ort.InferenceSession(str(s_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.s_in_name = self.s_sess.get_inputs()[0].name

        print(
            f"Engines ready: teacher='{self.t_name}' thr={self.t_thr:.4f}, "
            f"student={self.s_name} ({self.s_size_mb:.2f} MB) thr={self.s_thr:.4f}",
            flush=True,
        )

    def warmup(self) -> None:
        dummy = Image.new("RGB", (256, 256), (128, 128, 128))
        buf = io.BytesIO()
        dummy.save(buf, format="JPEG", quality=85)
        self.analyze_bytes(buf.getvalue(), filename="warmup.jpg")

    def analyze_bytes(self, img_bytes: bytes, filename: str = "upload.jpg") -> Dict[str, Any]:
        with self.lock:
            t_total0 = time.perf_counter()
            with Image.open(io.BytesIO(img_bytes)) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                orig_w, orig_h = im.size
                pv = VE.preprocess_pil_to_video_tensor(
                    im, size=self.vjepa_size, mean=self.mean, std=self.std, mode="center"
                ).unsqueeze(0)
                crop_256 = _center_crop_square(im, self.vjepa_size)
                student_x = _pil_to_student_input(im, STUDENT_SIZE)
                ij_x = None
                if self.ijepa is not None:
                    imc_ij = _center_crop_square(im, self.ij_size)
                    arr_ij = np.asarray(imc_ij, dtype=np.float32) / 255.0
                    m_ij = np.asarray(self.ij_mean, dtype=np.float32).reshape(3, 1, 1)
                    s_ij = np.asarray(self.ij_std, dtype=np.float32).reshape(3, 1, 1)
                    ij_x = torch.from_numpy((np.transpose(arr_ij, (2, 0, 1)) - m_ij) / s_ij).unsqueeze(0)

            # 1. Local full GPU Teacher (V-JEPA 2 ViT-L + optional I-JEPA ViT-H/14 Dual-JEPA)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            feats_f16, surp_f32, cos_map = _extract_vjepa_with_map(self.vjepa, pv, self.masks)
            with torch.no_grad():
                xa_raw = select_features(feats_f16, surp_f32, self.t_feat_mode).to(self.dev)
                vj_folds = []
                for h, mu, sd, (rmu, rsd) in zip(self.t_heads, self.t_mus, self.t_sds, self.t_rstats):
                    xa = apply_norm(xa_raw, mu, sd, self.t_feat_mode, self.t_norm_mode)
                    lg, _ = h(xa)
                    vj_folds.append((float(lg.item()) - rmu) / rsd)
                vj_mean_z = float(np.mean(vj_folds))

                ij_mean_z = None
                if self.ijepa is not None and ij_x is not None:
                    ij_dtype = next(self.ijepa.parameters()).dtype
                    res_ij = self.ijepa(pixel_values=ij_x.to(self.dev, dtype=ij_dtype), output_hidden_states=True)
                    parts_ij = []
                    for li in IJEPA_LAYERS:
                        hl = res_ij.hidden_states[li].float()
                        parts_ij.extend([hl.mean(dim=1), hl.std(dim=1, unbiased=False)])
                    ij_full = torch.cat(parts_ij, dim=1)
                    ij_sel = torch.cat([ij_full[:, a:b] for a, b in self.ij_slices], dim=1)
                    ij_folds = []
                    for h, mu, sd, (rmu, rsd) in zip(self.ij_heads, self.ij_mus, self.ij_sds, self.ij_rstats):
                        lg, _ = h(_block_l2_generic(ij_sel, mu, sd, 1280))
                        ij_folds.append((float(lg.item()) - rmu) / rsd)
                    ij_mean_z = float(np.mean(ij_folds))
                    fused_raw = self.alpha_vj * vj_mean_z + (1.0 - self.alpha_vj) * ij_mean_z
                    z_folds = [self.alpha_vj * a + (1.0 - self.alpha_vj) * b for a, b in zip(vj_folds, ij_folds)]
                else:
                    fused_raw = vj_mean_z
                    z_folds = vj_folds

                t_z = (fused_raw - self.t_ens_mu) / self.t_ens_sd
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t_ms = (time.perf_counter() - t0) * 1000.0
            t_prob = _sigmoid((t_z - self.t_thr) / self.t_scale)
            t_pred = "AI" if t_z >= self.t_thr else "REAL"

            sv = surp_f32[0].detach().cpu().numpy().tolist()
            surp_dict = {name: round(float(val), 4) for name, val in zip(VE.SURPRISE_NAMES, sv)}
            if ij_mean_z is not None:
                surp_dict["vjepa2_z"] = round(vj_mean_z, 3)
                surp_dict["ijepa_z"] = round(ij_mean_z, 3)

            # 2. Deployed browser student (truthlens_jepa_v7.onnx by default)
            s0 = time.perf_counter()
            s_out = self.s_sess.run(None, {self.s_in_name: student_x})[0]
            s_z = float(np.ravel(s_out)[0])
            s_ms = (time.perf_counter() - s0) * 1000.0
            s_prob = _sigmoid((s_z - self.s_thr) / self.s_scale)
            s_pred = "AI" if s_z >= self.s_thr else "REAL"

            total_ms = (time.perf_counter() - t_total0) * 1000.0
            agree = t_pred == s_pred

            return {
                "filename": filename,
                "orig_size": [orig_w, orig_h],
                "total_ms": round(total_ms, 1),
                "agree": agree,
                "prob_delta_pct": round((t_prob - s_prob) * 100.0, 1),
                "teacher": {
                    "name": self.t_name,
                    "device": str(self.dev),
                    "z": round(t_z, 4),
                    "fold_z": [round(float(x), 3) for x in z_folds],
                    "threshold": round(self.t_thr, 6),
                    "disp_scale": round(self.t_scale, 4),
                    "prob": round(t_prob, 4),
                    "prob_pct": round(t_prob * 100.0, 1),
                    "verdict": t_pred,
                    "latency_ms": round(t_ms, 1),
                    "surprise": surp_dict,
                },
                "student_v5": {
                    "name": self.s_name,
                    "size_mb": self.s_size_mb,
                    "device": "CPU (ONNX Runtime)",
                    "z": round(s_z, 4),
                    "threshold": round(self.s_thr, 6),
                    "disp_scale": round(self.s_scale, 4),
                    "prob": round(s_prob, 4),
                    "prob_pct": round(s_prob * 100.0, 1),
                    "verdict": s_pred,
                    "latency_ms": round(s_ms, 1),
                },
                "heatmap": {
                    "grid": int(cos_map.shape[0]),
                    "cos_map": [[round(float(v), 4) for v in row] for row in cos_map],
                    "min": round(float(cos_map.min()), 4),
                    "max": round(float(cos_map.max()), 4),
                    "crop_256_b64": _pil_to_b64_jpeg(crop_256, quality=88),
                },
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PixelSentinel 本地 GPU 实验室 · Dual-JEPA vs v7</title>
<style>
  :root {
    --bg: #000000;
    --surface: #111113;
    --surface-2: #18181b;
    --border: rgba(255, 255, 255, 0.10);
    --text: #f5f5f7;
    --muted: #8e8e93;
    --accent: #0a84ff;
    --ai: #ff453a;
    --ai-bg: rgba(255, 69, 58, 0.14);
    --real: #30d158;
    --real-bg: rgba(48, 209, 88, 0.14);
    --warn: #ff9f0a;
    --warn-bg: rgba(255, 159, 10, 0.14);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 36px 22px 64px; }
  header { text-align: center; margin-bottom: 28px; }
  .pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 12px; border-radius: 999px; font-size: 12px; color: var(--muted);
    background: var(--surface); border: 1px solid var(--border); margin-bottom: 12px;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--real); box-shadow: 0 0 8px var(--real); }
  h1 { font-size: 32px; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 8px; }
  .sub { font-size: 14px; color: var(--muted); margin: 0; }
  .drop {
    background: var(--surface); border: 1.5px dashed rgba(255,255,255,0.2);
    border-radius: 20px; padding: 28px 20px; text-align: center; cursor: pointer;
    transition: border-color .18s ease, background .18s ease;
  }
  .drop:hover, .drop.drag { border-color: var(--accent); background: rgba(10,132,255,0.06); }
  .drop-title { font-size: 16px; font-weight: 600; margin-bottom: 4px; }
  .drop-hint { font-size: 13px; color: var(--muted); }
  .samples { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 16px; }
  .sbtn {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
    padding: 7px 13px; border-radius: 999px; font-size: 12.5px; cursor: pointer;
    transition: background .15s ease, border-color .15s ease;
  }
  .sbtn:hover { background: #26262b; border-color: rgba(255,255,255,0.25); }
  .sbtn .tag {
    display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 999px;
    font-size: 10px; font-weight: 600;
  }
  .sbtn .tag.real { background: var(--real-bg); color: var(--real); }
  .sbtn .tag.ai { background: var(--ai-bg); color: var(--ai); }
  .status {
    margin: 16px 0 0; text-align: center; font-size: 13px; color: var(--muted); min-height: 20px;
  }
  .results { margin-top: 24px; display: none; }
  .results.show { display: block; }
  .meta-bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    margin-bottom: 14px; font-size: 13px; color: var(--muted);
  }
  .agree-pill {
    padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .agree-pill.ok { background: var(--real-bg); color: var(--real); }
  .agree-pill.diff { background: var(--warn-bg); color: var(--warn); }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  @media (max-width: 760px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: 20px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
  .card-title { font-size: 15px; font-weight: 600; margin: 0 0 2px; }
  .card-sub { font-size: 12px; color: var(--muted); }
  .badge {
    padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap;
  }
  .badge.ai { background: var(--ai-bg); color: var(--ai); }
  .badge.real { background: var(--real-bg); color: var(--real); }
  .prob-row { display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 8px; }
  .prob-num { font-size: 38px; font-weight: 700; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
  .prob-label { font-size: 12.5px; color: var(--muted); }
  .bar-bg { height: 7px; background: #232326; border-radius: 999px; overflow: hidden; margin-bottom: 14px; }
  .bar-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
  .bar-fill.ai { background: var(--ai); }
  .bar-fill.real { background: var(--real); }
  .kv {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px;
    padding-top: 12px; border-top: 1px solid var(--border);
    font-size: 12px; font-variant-numeric: tabular-nums;
  }
  .kv-item .k { color: var(--muted); font-size: 11px; }
  .kv-item .v { font-weight: 600; margin-top: 2px; }
  .surp-chips {
    display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .chip {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 4px 8px; font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums;
  }
  .chip b { color: var(--text); font-weight: 600; }
  .heat-card {
    margin-top: 16px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 20px;
    display: grid; grid-template-columns: 300px 1fr; gap: 22px; align-items: center;
  }
  @media (max-width: 760px) { .heat-card { grid-template-columns: 1fr; justify-items: center; } }
  .canvas-box { position: relative; width: 288px; height: 288px; border-radius: 14px; overflow: hidden; border: 1px solid var(--border); background: #09090b; }
  #heatCanvas { width: 288px; height: 288px; display: block; cursor: crosshair; }
  .tooltip {
    position: absolute; pointer-events: none; display: none;
    background: rgba(0,0,0,0.86); color: #fff; font-size: 11.5px; padding: 4px 8px;
    border-radius: 6px; border: 1px solid rgba(255,255,255,0.2); white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .slider-row { display: flex; align-items: center; gap: 10px; margin-top: 12px; font-size: 13px; color: var(--muted); }
  .slider-row input[type=range] { flex: 1; max-width: 240px; accent-color: var(--accent); }
  .legend {
    height: 8px; width: 220px; border-radius: 999px; margin-top: 10px;
    background: linear-gradient(90deg, #1b2a6b 0%, #0a84ff 30%, #30d158 55%, #ffd60a 80%, #ff453a 100%);
  }
  .legend-labels { display: flex; justify-content: space-between; width: 220px; font-size: 11px; color: var(--muted); margin-top: 3px; }
  .history-card {
    margin-top: 20px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 18px 20px; display: none;
  }
  .history-card.show { display: block; }
  .hist-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .hist-head h3 { margin: 0; font-size: 14px; font-weight: 600; }
  .export-btn {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
    padding: 5px 12px; border-radius: 999px; font-size: 12px; cursor: pointer;
  }
  .export-btn:hover { background: #26262b; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 6px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 500; font-size: 11.5px; }
  .thumb { width: 32px; height: 32px; object-fit: cover; border-radius: 6px; vertical-align: middle; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="pill"><span class="dot"></span><span id="hwPill">正在连接本机 GPU...</span></div>
    <h1>本地满血 Dual-JEPA vs 浏览器 v7</h1>
    <p class="sub">纯本地离线双模型并排对比 · 0.7×V-JEPA 2 ViT-L + 0.3×I-JEPA ViT-H/14 vs truthlens_jepa_v7.onnx（34.24 MB）</p>
  </header>

  <div class="drop" id="dropZone">
    <div class="drop-title">拖拽图片到此处、点击选择文件，或直接 Ctrl+V 粘贴截图</div>
    <div class="drop-hint">支持 JPG / PNG / WEBP · 图片仅在本机内存中推理，绝不上传外网</div>
    <input type="file" id="fileInput" accept="image/*" hidden />
  </div>
  <div class="samples" id="sampleBar"></div>
  <div class="status" id="statusText">等待上传或点击上方示例图</div>

  <div class="results" id="results">
    <div class="meta-bar">
      <span id="fileMeta">-</span>
      <span id="agreePill" class="agree-pill ok">一致</span>
    </div>

    <div class="grid-2">
      <div class="card" id="teacherCard">
        <div class="card-head">
          <div>
            <div class="card-title">本机满血 GPU · Dual-JEPA 教师</div>
            <div class="card-sub" id="tSub">0.7×V-JEPA 2 (1.3 GB + 遮罩惊讶度) + 0.3×I-JEPA ViT-H/14 (2.5 GB)</div>
          </div>
          <span class="badge real" id="tBadge">-</span>
        </div>
        <div class="prob-row">
          <div class="prob-num" id="tProb">-</div>
          <div class="prob-label">AI 生成概率</div>
        </div>
        <div class="bar-bg"><div class="bar-fill real" id="tBar" style="width:0%"></div></div>
        <div class="kv">
          <div class="kv-item"><div class="k">world_z / 阈值</div><div class="v" id="tZ">-</div></div>
          <div class="kv-item"><div class="k">GPU 耗时</div><div class="v" id="tMs">-</div></div>
          <div class="kv-item"><div class="k">3折 z 值</div><div class="v" id="tFolds">-</div></div>
        </div>
        <div class="surp-chips" id="surpChips"></div>
      </div>

      <div class="card" id="studentCard">
        <div class="card-head">
          <div>
            <div class="card-title">浏览器同款 · truthlens_jepa_v7.onnx</div>
            <div class="card-sub" id="sSub">34.24 MB · 8L DINOv2-S Dual-JEPA 特征对齐蒸馏</div>
          </div>
          <span class="badge real" id="sBadge">-</span>
        </div>
        <div class="prob-row">
          <div class="prob-num" id="sProb">-</div>
          <div class="prob-label">AI 生成概率</div>
        </div>
        <div class="bar-bg"><div class="bar-fill real" id="sBar" style="width:0%"></div></div>
        <div class="kv">
          <div class="kv-item"><div class="k">world_z / 阈值</div><div class="v" id="sZ">-</div></div>
          <div class="kv-item"><div class="k">CPU ORT 耗时</div><div class="v" id="sMs">-</div></div>
          <div class="kv-item"><div class="k">与教师差值</div><div class="v" id="sDelta">-</div></div>
        </div>
      </div>
    </div>

    <div class="heat-card">
      <div class="canvas-box">
        <canvas id="heatCanvas" width="288" height="288"></canvas>
        <div class="tooltip" id="heatTip"></div>
      </div>
      <div>
        <div class="card-title" style="font-size:16px;margin-bottom:6px;">V-JEPA 2 16×16 遮罩预测惊讶度热力图</div>
        <p class="card-sub" style="font-size:13px;line-height:1.6;margin:0;">
          模型用 2 组互补 4×4 棋盘格遮罩藏住一半区域，再根据周围上下文预测被遮住的潜向量。
          <strong>越偏红</strong>表示该局部越“出乎世界模型预料”（例如违背物理光影/纹理连贯性的合成痕迹）；鼠标悬停可查看单个 patch 的余弦惊讶度。
        </p>
        <div class="slider-row">
          <span>热力图透明度</span>
          <input type="range" id="opacitySlider" min="0" max="85" value="48" />
          <span id="opacityVal">48%</span>
        </div>
        <div class="legend"></div>
        <div class="legend-labels"><span id="legMin">低 (0.00)</span><span>惊讶度 (1 - cos)</span><span id="legMax">高 (1.00)</span></div>
      </div>
    </div>
  </div>

  <div class="history-card" id="historyCard">
    <div class="hist-head">
      <h3>本次对比记录（<span id="histCount">0</span>）</h3>
      <button class="export-btn" id="exportBtn">导出 JSON</button>
    </div>
    <table>
      <thead>
        <tr><th>缩略图</th><th>文件名</th><th>GPU 教师</th><th>浏览器 v5</th><th>概率差</th><th>总耗时</th></tr>
      </thead>
      <tbody id="histBody"></tbody>
    </table>
  </div>
</div>

<script>
const historyRows = [];
let lastHeatmap = null;
let cropImg = null;

function colorMap(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [
    [0.0, [27, 42, 107]],
    [0.3, [10, 132, 255]],
    [0.55, [48, 209, 88]],
    [0.8, [255, 214, 10]],
    [1.0, [255, 69, 58]],
  ];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1];
      const [t1, c1] = stops[i];
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return [255, 69, 58];
}

function drawHeatmap() {
  if (!lastHeatmap || !cropImg) return;
  const cv = document.getElementById("heatCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(cropImg, 0, 0, W, H);

  const alpha = parseInt(document.getElementById("opacitySlider").value, 10) / 100;
  document.getElementById("opacityVal").textContent = Math.round(alpha * 100) + "%";
  if (alpha <= 0.001) return;

  const g = lastHeatmap.grid;
  const map = lastHeatmap.cos_map;
  const mn = lastHeatmap.min, mx = Math.max(lastHeatmap.max, mn + 1e-5);
  const off = document.createElement("canvas");
  off.width = g; off.height = g;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(g, g);
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const norm = (map[r][c] - mn) / (mx - mn);
      const [cr, cg, cb] = colorMap(norm);
      const idx = (r * g + c) * 4;
      imgData.data[idx] = cr;
      imgData.data[idx + 1] = cg;
      imgData.data[idx + 2] = cb;
      imgData.data[idx + 3] = Math.round(alpha * 255);
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, W, H);
  ctx.restore();
}

function renderResult(data) {
  document.getElementById("results").classList.add("show");
  const [ow, oh] = data.orig_size;
  document.getElementById("fileMeta").textContent = `${data.filename} · ${ow}×${oh} · 总耗时 ${data.total_ms} ms`;

  const ap = document.getElementById("agreePill");
  if (data.agree) {
    ap.className = "agree-pill ok";
    ap.textContent = `双模型结论一致 (${data.teacher.verdict === "AI" ? "AI 合成" : "真实图像"})`;
  } else {
    ap.className = "agree-pill diff";
    ap.textContent = `结论分歧 · 教师 ${data.teacher.verdict} vs v5 ${data.student_v5.verdict}`;
  }

  const t = data.teacher;
  const tIsAI = t.verdict === "AI";
  document.getElementById("tBadge").className = "badge " + (tIsAI ? "ai" : "real");
  document.getElementById("tBadge").textContent = tIsAI ? "AI 合成" : "真实图像";
  document.getElementById("tProb").textContent = t.prob_pct.toFixed(1) + "%";
  document.getElementById("tProb").style.color = tIsAI ? "var(--ai)" : "var(--real)";
  document.getElementById("tBar").className = "bar-fill " + (tIsAI ? "ai" : "real");
  document.getElementById("tBar").style.width = t.prob_pct + "%";
  document.getElementById("tZ").textContent = `${t.z >= 0 ? "+" : ""}${t.z.toFixed(3)} / ${t.threshold.toFixed(3)}`;
  document.getElementById("tMs").textContent = `${t.latency_ms} ms`;
  document.getElementById("tFolds").textContent = t.fold_z.map(x => (x >= 0 ? "+" : "") + x.toFixed(2)).join(" / ");

  const sItems = [
    ...(t.surprise.vjepa2_z !== undefined ? [["V-JEPA 2 z", t.surprise.vjepa2_z], ["I-JEPA z", t.surprise.ijepa_z]] : []),
    ["cos均值", t.surprise.cos_mean],
    ["cos_p90", t.surprise.cos_p90],
    ["cos最大", t.surprise.cos_max],
    ["空间梯度", t.surprise.cos_spatial_grad],
    ["L2均值", t.surprise.l2_mean],
  ];
  document.getElementById("surpChips").innerHTML = sItems
    .map(([k, v]) => `<span class="chip">${k}: <b>${Number(v).toFixed(3)}</b></span>`).join("");

  const s = data.student_v5;
  const sIsAI = s.verdict === "AI";
  document.getElementById("sBadge").className = "badge " + (sIsAI ? "ai" : "real");
  document.getElementById("sBadge").textContent = sIsAI ? "AI 合成" : "真实图像";
  document.getElementById("sProb").textContent = s.prob_pct.toFixed(1) + "%";
  document.getElementById("sProb").style.color = sIsAI ? "var(--ai)" : "var(--real)";
  document.getElementById("sBar").className = "bar-fill " + (sIsAI ? "ai" : "real");
  document.getElementById("sBar").style.width = s.prob_pct + "%";
  document.getElementById("sZ").textContent = `${s.z >= 0 ? "+" : ""}${s.z.toFixed(3)} / ${s.threshold.toFixed(3)}`;
  document.getElementById("sMs").textContent = `${s.latency_ms} ms`;
  const sign = data.prob_delta_pct >= 0 ? "+" : "";
  document.getElementById("sDelta").textContent = `${sign}${data.prob_delta_pct.toFixed(1)}%`;

  lastHeatmap = data.heatmap;
  document.getElementById("legMin").textContent = `低 (${lastHeatmap.min.toFixed(2)})`;
  document.getElementById("legMax").textContent = `高 (${lastHeatmap.max.toFixed(2)})`;
  const img = new Image();
  img.onload = () => { cropImg = img; drawHeatmap(); };
  img.src = "data:image/jpeg;base64," + data.heatmap.crop_256_b64;

  const rowSummary = {
    filename: data.filename,
    orig_size: data.orig_size,
    agree: data.agree,
    prob_delta_pct: data.prob_delta_pct,
    total_ms: data.total_ms,
    teacher: { verdict: t.verdict, prob_pct: t.prob_pct, z: t.z, latency_ms: t.latency_ms, surprise: t.surprise },
    student_v5: { verdict: s.verdict, prob_pct: s.prob_pct, z: s.z, latency_ms: s.latency_ms },
    thumb: "data:image/jpeg;base64," + data.heatmap.crop_256_b64,
  };
  historyRows.unshift(rowSummary);
  renderHistory();
}

function renderHistory() {
  if (!historyRows.length) return;
  document.getElementById("historyCard").classList.add("show");
  document.getElementById("histCount").textContent = String(historyRows.length);
  document.getElementById("histBody").innerHTML = historyRows.slice(0, 30).map(r => {
    const tc = r.teacher.verdict === "AI" ? "var(--ai)" : "var(--real)";
    const sc = r.student_v5.verdict === "AI" ? "var(--ai)" : "var(--real)";
    const sign = r.prob_delta_pct >= 0 ? "+" : "";
    return `<tr>
      <td><img class="thumb" src="${r.thumb}" /></td>
      <td>${r.filename}</td>
      <td style="color:${tc};font-weight:600">${r.teacher.verdict} · ${r.teacher.prob_pct.toFixed(1)}% (z=${r.teacher.z.toFixed(2)})</td>
      <td style="color:${sc};font-weight:600">${r.student_v5.verdict} · ${r.student_v5.prob_pct.toFixed(1)}% (z=${r.student_v5.z.toFixed(2)})</td>
      <td>${sign}${r.prob_delta_pct.toFixed(1)}%</td>
      <td>${r.total_ms} ms</td>
    </tr>`;
  }).join("");
}

async function analyzeBlob(blob, filename) {
  const st = document.getElementById("statusText");
  st.textContent = `正在本机推理「${filename}」...`;
  try {
    const b64 = await new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result);
      fr.onerror = reject;
      fr.readAsDataURL(blob);
    });
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: b64, filename }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    const data = await resp.json();
    renderResult(data);
    st.textContent = `完成：「${filename}」 · 总耗时 ${data.total_ms} ms`;
  } catch (err) {
    st.textContent = `推理失败：${err.message || err}`;
  }
}

async function runSample(name) {
  document.getElementById("statusText").textContent = `加载示例图 ${name}...`;
  const resp = await fetch("/api/sample/" + encodeURIComponent(name));
  if (!resp.ok) {
    document.getElementById("statusText").textContent = `示例图读取失败: HTTP ${resp.status}`;
    return;
  }
  const blob = await resp.blob();
  await analyzeBlob(blob, name);
}

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) analyzeBlob(fileInput.files[0], fileInput.files[0].name);
  fileInput.value = "";
});
dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
dropZone.addEventListener("drop", e => {
  e.preventDefault(); dropZone.classList.remove("drag");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) analyzeBlob(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
});
window.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  for (const it of items) {
    if (it.type && it.type.startsWith("image/")) {
      const f = it.getAsFile();
      if (f) analyzeBlob(f, `clipboard_${Date.now()}.png`);
      break;
    }
  }
});

document.getElementById("opacitySlider").addEventListener("input", drawHeatmap);
const cv = document.getElementById("heatCanvas");
const tip = document.getElementById("heatTip");
cv.addEventListener("mousemove", e => {
  if (!lastHeatmap) return;
  const rect = cv.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width - 1, e.clientX - rect.left));
  const y = Math.max(0, Math.min(rect.height - 1, e.clientY - rect.top));
  const g = lastHeatmap.grid;
  const c = Math.min(g - 1, Math.floor((x / rect.width) * g));
  const r = Math.min(g - 1, Math.floor((y / rect.height) * g));
  const val = lastHeatmap.cos_map[r][c];
  tip.style.display = "block";
  tip.textContent = `Patch (${r}, ${c}) · 惊讶度 ${val.toFixed(4)}`;
  tip.style.left = Math.min(rect.width - 150, x + 10) + "px";
  tip.style.top = Math.max(6, y - 28) + "px";
});
cv.addEventListener("mouseleave", () => { tip.style.display = "none"; });

document.getElementById("exportBtn").addEventListener("click", () => {
  const clean = historyRows.map(({ thumb, ...rest }) => rest);
  const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `local_gpu_lab_${Date.now()}.json`;
  a.click();
});

async function init() {
  try {
    const h = await (await fetch("/health")).json();
    document.getElementById("hwPill").textContent = `在线 · ${h.gpu_name} · 纯本地离线`;
  } catch (e) {
    document.getElementById("hwPill").textContent = "服务连接异常";
  }
  try {
    const list = await (await fetch("/api/samples")).json();
    const bar = document.getElementById("sampleBar");
    bar.innerHTML = list.map(s => {
      const cls = s.expected === "AI" ? "ai" : "real";
      return `<button class="sbtn" data-name="${s.name}">${s.label}<span class="tag ${cls}">${s.expected}</span></button>`;
    }).join("");
    bar.querySelectorAll(".sbtn").forEach(btn => {
      btn.addEventListener("click", () => runSample(btn.dataset.name));
    });
  } catch (e) {}
}
init();
</script>
</body>
</html>
"""


def make_handler(engine: LocalDualLabEngine):
    class LabHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                self._send_bytes(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "device": str(engine.dev),
                    "gpu_name": engine.gpu_name,
                    "teacher_name": engine.t_name,
                    "student_name": engine.s_name,
                })
                return
            if path == "/api/samples":
                out = [
                    {"name": name, "label": label, "expected": expected}
                    for name, (label, expected, _) in SAMPLE_MAP.items()
                ]
                self._send_json(200, out)
                return
            if path.startswith("/api/sample/"):
                name = unquote(path[len("/api/sample/"):])
                entry = SAMPLE_MAP.get(name)
                if entry is None:
                    self._send_json(404, {"error": "sample not found"})
                    return
                _, _, spath = entry
                mime = MIME_MAP.get(spath.suffix.lower(), "application/octet-stream")
                self._send_bytes(200, spath.read_bytes(), mime)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/analyze":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    self._send_json(400, {"error": f"invalid Content-Length: {length}"})
                    return
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                b64 = str(payload.get("image_base64", ""))
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                filename = str(payload.get("filename", "upload.jpg"))[:120]
                res = engine.analyze_bytes(img_bytes, filename=filename)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return LabHandler


def run_self_test(engine: LocalDualLabEngine) -> int:
    engine.warmup()
    tests = ["real_homework.jpg", "ai_midjourney.jpg"]
    if "user_cat_clean.png" in SAMPLE_MAP:
        tests.append("user_cat_clean.png")

    print("\n=== Self-Test Results ===")
    for name in tests:
        _, expected, path = SAMPLE_MAP[name]
        res = engine.analyze_bytes(path.read_bytes(), filename=name)
        t = res["teacher"]
        s = res["student_v5"]
        cm = np.asarray(res["heatmap"]["cos_map"], dtype=np.float32)
        assert cm.shape == (16, 16) and np.isfinite(cm).all(), f"Bad cos_map for {name}: {cm.shape}"
        if (name in ("real_homework.jpg", "ai_midjourney.jpg") or (engine.use_dual and name == "user_cat_clean.png")):
            assert t["verdict"] == expected, f"Teacher verdict mismatch on {name}: got {t['verdict']}, expected {expected}"
        assert s["verdict"] == expected, f"Student verdict mismatch on {name}: got {s['verdict']}, expected {expected}"
        print(
            f"{name:22s} | expected={expected:4s} | "
            f"Dual-JEPA z={t['z']:+.4f} ({t['prob_pct']:5.1f}% {t['verdict']}, {t['latency_ms']:.1f}ms) | "
            f"Student z={s['z']:+.4f} ({s['prob_pct']:5.1f}% {s['verdict']}, {s['latency_ms']:.1f}ms) | "
            f"cos_map=[{cm.min():.3f}, {cm.max():.3f}]",
            flush=True,
        )
    print("SELF_TEST PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local GPU Comparison Workbench (Dual-JEPA Teacher vs v7/v5 ONNX)")
    ap.add_argument("--self-test", action="store_true", help="Run in-process self-test and exit")
    ap.add_argument("--student", default="auto", choices=["auto", "v7", "v5"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8789)
    args = ap.parse_args()

    engine = LocalDualLabEngine(student_tag=args.student)
    if args.self_test:
        return run_self_test(engine)

    engine.warmup()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"READY http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
