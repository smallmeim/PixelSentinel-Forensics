#!/usr/bin/env python
"""Zero-dependency HTTP API server for V-JEPA 2 + Masked Surprise + HF Dual-Stream forensics.

Uses only Python stdlib http.server + CORS so no FastAPI/uvicorn install is needed.
Run locally on GPU (or expose via Cloudflare Tunnel / frp) and point the static web
site's optional V-JEPA 2 API URL box at http://127.0.0.1:8788.

Endpoints:
  GET  /health
  POST /api/analyze   JSON: {"image_base64": "<data-url or raw base64>", "filename": "..."}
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
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vjepa2_extractor as VE  # noqa: E402
from train_eval_jepa import BottleneckMLP, _resize_short  # noqa: E402
from train_hf_lgo import StandaloneHFNet  # noqa: E402
from train_jepa_lgo import apply_norm, select_features  # noqa: E402

DEFAULT_CKPT = HERE / "best_jepa_v2_surp_dual.pt"
FALLBACK_CKPT = HERE / "best_jepa_v2_dual.pt"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class JEPAForensicEngine:
    def __init__(self, ckpt_path: Path, device: str = "auto"):
        self.dev = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
        )
        self.lock = threading.Lock()
        self.ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert self.ckpt["winner_arch"] == "dual_lgo_v2", f"Expected dual_lgo_v2 ckpt, got {self.ckpt['winner_arch']}"
        self.model_name = str(self.ckpt["winner_name"])
        self.alpha = float(self.ckpt["alpha_jepa"])
        self.thr = float(self.ckpt["threshold"])
        self.scale = float(self.ckpt.get("disp_scale", 1.0))
        self.ss = self.ckpt.get("surprise_stats")

        self.sa = self.ckpt["stream_a"]
        self.sb = self.ckpt["stream_b"]
        self.cfg_a = self.sa["config"]

        self.models_a = []
        for st in self.sa["fold_states"]:
            m = BottleneckMLP(in_dim=int(self.cfg_a["in_dim"]), hidden=512, bn_dim=256, dropout=0.35).to(self.dev)
            m.load_state_dict(st)
            m.eval()
            self.models_a.append(m)

        self.models_b = []
        for st in self.sb["fold_states"]:
            m = StandaloneHFNet(emb_dim=int(self.sb["config"]["emb_dim"])).to(self.dev)
            m.load_state_dict(st)
            m.eval()
            self.models_b.append(m)

        self.vjepa, self.mean, self.std, self.size = VE.load_vjepa2(VE.MODEL_ID, device=str(self.dev))
        self.masks = VE.build_checkerboard_masks(grid=self.size // 16, block=4, device=self.dev)

    def analyze_bytes(self, img_bytes: bytes, filename: str = "upload.jpg") -> Dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            with Image.open(io.BytesIO(img_bytes)) as im:
                im = im.convert("RGB")
                pv = VE.preprocess_pil_to_video_tensor(
                    im, size=self.size, mean=self.mean, std=self.std, mode="center"
                ).unsqueeze(0)
                im_c = _resize_short(im, self.size)
                w, h = im_c.size
                im_c = im_c.crop(((w - self.size) // 2, (h - self.size) // 2, (w - self.size) // 2 + self.size, (h - self.size) // 2 + self.size))
                rgb = torch.from_numpy(np.asarray(im_c, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.dev)

            feats, surp, _ = VE.extract_batch(self.vjepa, pv, self.masks)
            with torch.no_grad():
                xa_raw = select_features(feats, surp, self.cfg_a["feat_mode"]).to(self.dev)
                za_folds = []
                for m, mu, sd, (rmu, rsd) in zip(
                    self.models_a, self.sa["fold_mus"], self.sa["fold_sds"], self.sa["fold_real_val_stats"]
                ):
                    xa = apply_norm(xa_raw, mu.to(self.dev), sd.to(self.dev), self.cfg_a["feat_mode"], self.cfg_a["norm_mode"])
                    lg, _ = m(xa)
                    za_folds.append((float(lg.item()) - rmu) / max(rsd, 1e-6))
                z_a = (float(np.mean(za_folds)) - float(self.sa["ens_real_val_mu"])) / max(float(self.sa["ens_real_val_sd"]), 1e-6)

                zb_folds = []
                for m, (rmu, rsd) in zip(self.models_b, self.sb["fold_real_val_stats"]):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                        lg, _ = m(rgb)
                    zb_folds.append((float(lg.float().item()) - rmu) / max(rsd, 1e-6))
                z_b = (float(np.mean(zb_folds)) - float(self.sb["ens_real_val_mu"])) / max(float(self.sb["ens_real_val_sd"]), 1e-6)

                fused_z = self.alpha * z_a + (1.0 - self.alpha) * z_b

            surp_d2 = None
            if self.ss is not None:
                z = ((surp.float().cpu() - self.ss["mean"]) / self.ss["std"] - self.ss["location"]).numpy()
                surp_d2 = round(float(np.sum((z @ self.ss["precision"].numpy()) * z, axis=1)[0]), 3)

            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            prob = _sigmoid((fused_z - self.thr) / max(self.scale, 1e-6))
            return {
                "filename": filename,
                "verdict": "AI" if fused_z >= self.thr else "REAL",
                "ai_prob": round(prob, 4),
                "fused_z": round(fused_z, 4),
                "jepa_z": round(z_a, 4),
                "hf_z": round(z_b, 4),
                "surprise_d2": surp_d2,
                "threshold": round(self.thr, 4),
                "alpha_jepa": round(self.alpha, 2),
                "model": self.model_name,
                "device": str(self.dev),
                "latency_ms": latency_ms,
            }


def make_handler(engine: JEPAForensicEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send_json(204, {})

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.model_name,
                    "feat_mode": engine.cfg_a["feat_mode"],
                    "norm_mode": engine.cfg_a["norm_mode"],
                    "alpha_jepa": engine.alpha,
                    "threshold": round(engine.thr, 4),
                    "device": str(engine.dev),
                })
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/api/analyze":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid payload size (max 25MB)"})
                    return
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                b64 = str(data.get("image_base64", ""))
                if "," in b64 and b64.strip().startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                res = engine.analyze_bytes(img_bytes, filename=str(data.get("filename", "upload.jpg")))
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format, *args):
            print(f"[api] {self.address_string()} - {format % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Start V-JEPA 2 dual-stream forensic HTTP API.")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else (DEFAULT_CKPT if DEFAULT_CKPT.exists() else FALLBACK_CKPT)
    print(f"Loading V-JEPA 2 dual-stream engine from {ckpt_path}...", flush=True)
    engine = JEPAForensicEngine(ckpt_path, device=args.device)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Listening on http://{args.host}:{args.port} (POST /api/analyze, GET /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
