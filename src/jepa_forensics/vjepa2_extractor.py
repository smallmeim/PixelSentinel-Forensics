#!/usr/bin/env python
"""V-JEPA 2 multi-layer representation + masked predictor surprise extractor.

Uses Meta's pre-trained facebook/vjepa2-vitl-fpc64-256 (ViT-L/16, 256px, 2-frame
tubelet => 1x16x16 = 256 spatial tokens) in bfloat16 on CUDA:
  - Pass 1 (unmasked encoder): layers [8, 16, 24] spatial mean + std => 6144-d float16
  - Pass 2 (masked JEPA predictor): 2 complementary 4x4 checkerboard block masks
    covering all 256 tokens => 14-d masked prediction surprise vector (float32)

Always preserves aspect ratio (short-side resize + crop; NEVER stretches).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from transformers import VJEPA2Model

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
LOCAL_MODEL_DIR = Path(r"D:\aigi\jepa_cache\vjepa2_model")
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
CROP_SIZE = 256
GRID = 16  # 256 / 16
LAYER_INDICES = (8, 16, 24)
SURPRISE_NAMES = [
    "cos_mean", "cos_std", "cos_p10", "cos_p50", "cos_p90", "cos_max", "cos_spatial_grad",
    "l2_mean", "l2_std", "l2_p10", "l2_p50", "l2_p90", "l2_max", "l2_iqr",
]


def _resolve_model_ref(model_id: str = MODEL_ID) -> str:
    if model_id == MODEL_ID and (LOCAL_MODEL_DIR / "model.safetensors").exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return model_id


def load_norm_stats(model_id: str = MODEL_ID) -> Tuple[Tuple[float, ...], Tuple[float, ...], int]:
    """Read exact normalization stats and crop size from video_preprocessor_config.json."""
    try:
        ref = _resolve_model_ref(model_id)
        if Path(ref).is_dir() and (Path(ref) / "video_preprocessor_config.json").exists():
            cfg_path = str(Path(ref) / "video_preprocessor_config.json")
        else:
            cfg_path = hf_hub_download(model_id, "video_preprocessor_config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        mean = tuple(float(x) for x in cfg.get("image_mean", DEFAULT_MEAN))
        std = tuple(float(x) for x in cfg.get("image_std", DEFAULT_STD))
        crop = cfg.get("crop_size", CROP_SIZE)
        size = int(crop["height"]) if isinstance(crop, dict) else int(crop)
        return mean, std, size
    except Exception:
        return DEFAULT_MEAN, DEFAULT_STD, CROP_SIZE


def load_vjepa2(
    model_id: str = MODEL_ID, device: str = "cuda", dtype: Optional[torch.dtype] = None
) -> Tuple[VJEPA2Model, Tuple[float, ...], Tuple[float, ...], int]:
    """Load VJEPA2Model in bfloat16 (CUDA) or float32 (CPU)."""
    dev = torch.device(device)
    if dtype is None:
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    ref = _resolve_model_ref(model_id)
    mean, std, size = load_norm_stats(model_id)
    model = VJEPA2Model.from_pretrained(ref, dtype=dtype, local_files_only=Path(ref).is_dir())
    model = model.to(dev).eval()
    return model, mean, std, size


def _resize_short_side(im: Image.Image, target_short: int) -> Image.Image:
    w, h = im.size
    if w == target_short and h == target_short:
        return im
    short = min(w, h)
    if short <= 0:
        raise ValueError(f"Invalid image size: {im.size}")
    scale = target_short / short
    new_w = max(target_short, int(round(w * scale)))
    new_h = max(target_short, int(round(h * scale)))
    return im.resize((new_w, new_h), Image.BICUBIC)


def _jpeg_roundtrip(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def preprocess_pil_to_video_tensor(
    im: Image.Image,
    size: int = CROP_SIZE,
    mean: Tuple[float, ...] = DEFAULT_MEAN,
    std: Tuple[float, ...] = DEFAULT_STD,
    mode: str = "center",
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Convert PIL image to [2, 3, size, size] float32 video tensor for V-JEPA 2.

    Modes:
      - 'center': aspect-preserving short-side resize to `size` + center crop
      - 'aug': random JPEG (Q=60..95) + optional blur + random scale [256..352] + random crop + hflip
      - 'jpeg75': JPEG Q=75 roundtrip then center crop
      - 'resize512_jpeg80': resize short side to 512 (if >512) + JPEG Q=80 + center crop
    """
    im = im.convert("RGB")
    r = rng if rng is not None else random

    if mode == "aug":
        if r.random() < 0.85:
            im = _jpeg_roundtrip(im, r.randint(60, 95))
        if r.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=r.uniform(0.3, 1.0)))
        if r.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        short_target = r.randint(size, int(size * 1.375))  # 256..352
        im = _resize_short_side(im, short_target)
        w, h = im.size
        x0 = r.randint(0, w - size) if w > size else 0
        y0 = r.randint(0, h - size) if h > size else 0
        im = im.crop((x0, y0, x0 + size, y0 + size))
    elif mode == "jpeg75":
        im = _jpeg_roundtrip(im, 75)
        im = _resize_short_side(im, size)
        w, h = im.size
        x0, y0 = (w - size) // 2, (h - size) // 2
        im = im.crop((x0, y0, x0 + size, y0 + size))
    elif mode == "resize512_jpeg80":
        if min(im.size) > 512:
            im = _resize_short_side(im, 512)
        im = _jpeg_roundtrip(im, 80)
        im = _resize_short_side(im, size)
        w, h = im.size
        x0, y0 = (w - size) // 2, (h - size) // 2
        im = im.crop((x0, y0, x0 + size, y0 + size))
    elif mode == "center":
        im = _resize_short_side(im, size)
        w, h = im.size
        x0, y0 = (w - size) // 2, (h - size) // 2
        im = im.crop((x0, y0, x0 + size, y0 + size))
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")

    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    t = (t - m) / s
    # tubelet_size=2 => 2 identical frames collapse into 1 temporal token (1x16x16 = 256 tokens)
    return t.unsqueeze(0).repeat(2, 1, 1, 1).contiguous()


def build_checkerboard_masks(
    grid: int = GRID, block: int = 4, device: torch.device | str = "cuda"
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Build 2 complementary spatial block masks covering all grid*grid tokens."""
    idx_a, idx_b = [], []
    for r in range(grid):
        for c in range(grid):
            tid = r * grid + c
            if ((r // block) + (c // block)) % 2 == 0:
                idx_a.append(tid)
            else:
                idx_b.append(tid)
    ta = torch.tensor(idx_a, dtype=torch.long, device=device)
    tb = torch.tensor(idx_b, dtype=torch.long, device=device)
    return [(tb, ta), (ta, tb)]  # (context_idx, target_idx)


def _compute_surprise_stats(cos_map: torch.Tensor, l2_map: torch.Tensor) -> torch.Tensor:
    """Summarize (B, 16, 16) cosine & L2 prediction error maps into (B, 14) float32."""
    B = cos_map.shape[0]
    cf = cos_map.reshape(B, -1)
    lf = l2_map.reshape(B, -1)

    cos_q = torch.quantile(cf, torch.tensor([0.10, 0.50, 0.90], device=cf.device), dim=1)  # (3, B)
    l2_q = torch.quantile(lf, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=lf.device), dim=1)

    # Spatial gradient magnitude of cosine surprise map (captures unnatural local inconsistency)
    dx = (cos_map[:, :, 1:] - cos_map[:, :, :-1]).abs().mean(dim=(1, 2))
    dy = (cos_map[:, 1:, :] - cos_map[:, :-1, :]).abs().mean(dim=(1, 2))
    grad = 0.5 * (dx + dy)

    feats = torch.stack([
        cf.mean(dim=1),
        cf.std(dim=1, unbiased=False),
        cos_q[0],
        cos_q[1],
        cos_q[2],
        cf.max(dim=1).values,
        grad,
        lf.mean(dim=1),
        lf.std(dim=1, unbiased=False),
        l2_q[0],
        l2_q[2],
        l2_q[4],
        lf.max(dim=1).values,
        l2_q[3] - l2_q[1],
    ], dim=1)
    return feats.float()


@torch.no_grad()
def extract_batch(
    model: VJEPA2Model,
    pixel_values_videos: torch.Tensor,
    masks: List[Tuple[torch.Tensor, torch.Tensor]],
    layer_indices: Tuple[int, ...] = LAYER_INDICES,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Run Pass 1 (multi-layer unmasked) + Pass 2 (masked JEPA predictor surprise).

    Args:
        model: VJEPA2Model on target device in eval mode.
        pixel_values_videos: (B, 2, 3, 256, 256) tensor.
        masks: list of (context_idx, target_idx) 1D long tensors.

    Returns:
        feats_f16: (B, 6144) float16 concatenated spatial mean+std for 3 layers.
        surprise_f32: (B, 14) float32 summary of masked predictor error.
        diag: small dict with mean cosine similarity for sanity checking.
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pv = pixel_values_videos.to(device=dev, dtype=dtype, non_blocking=True)
    B = pv.shape[0]

    # Pass 1: full unmasked encoder
    out1 = model(pixel_values_videos=pv, skip_predictor=True, output_hidden_states=True)
    hs = out1.hidden_states
    valid_layers = [min(li, len(hs) - 1) for li in layer_indices]

    parts = []
    for li in valid_layers:
        h = hs[li].float()  # (B, 256, 1024)
        parts.append(h.mean(dim=1))
        parts.append(h.std(dim=1, unbiased=False))
    feats_f16 = torch.cat(parts, dim=1).to(torch.float16)

    # Layer-normalized target tokens (matches V-JEPA 2 predictor training target space)
    z_raw = out1.last_hidden_state.float()
    z_ln = F.layer_norm(z_raw, (z_raw.shape[-1],), eps=1e-6)
    z_ln_n = F.normalize(z_ln, dim=-1)
    z_raw_n = F.normalize(z_raw, dim=-1)

    # Pass 2: masked JEPA predictor across complementary checkerboard masks
    n_tokens = z_raw.shape[1]
    cos_map_flat = torch.zeros(B, n_tokens, dtype=torch.float32, device=dev)
    l2_map_flat = torch.zeros(B, n_tokens, dtype=torch.float32, device=dev)
    cos_sim_ln_sum, cos_sim_raw_sum, n_patches = 0.0, 0.0, 0

    for ctx_1d, tgt_1d in masks:
        ctx_b = ctx_1d.unsqueeze(0).expand(B, -1).contiguous()
        tgt_b = tgt_1d.unsqueeze(0).expand(B, -1).contiguous()
        out2 = model(
            pixel_values_videos=pv,
            context_mask=[ctx_b],
            target_mask=[tgt_b],
            skip_predictor=False,
        )
        pred = out2.predictor_output.last_hidden_state.float()  # (B, len(tgt), D)
        pred_ln = F.layer_norm(pred, (pred.shape[-1],), eps=1e-6)
        pred_ln_n = F.normalize(pred_ln, dim=-1)
        pred_raw_n = F.normalize(pred, dim=-1)

        tgt_ln = z_ln.index_select(1, tgt_1d)
        tgt_ln_n = z_ln_n.index_select(1, tgt_1d)
        tgt_raw_n = z_raw_n.index_select(1, tgt_1d)

        cos_ln = (pred_ln_n * tgt_ln_n).sum(dim=-1)
        cos_raw = (pred_raw_n * tgt_raw_n).sum(dim=-1)

        cos_dist = (1.0 - cos_ln).clamp(0.0, 2.0)
        l2_dist = torch.norm(pred_ln - tgt_ln, p=2, dim=-1)

        cos_map_flat[:, tgt_1d] = cos_dist
        l2_map_flat[:, tgt_1d] = l2_dist

        cos_sim_ln_sum += float(cos_ln.mean().item()) * len(tgt_1d)
        cos_sim_raw_sum += float(cos_raw.mean().item()) * len(tgt_1d)
        n_patches += len(tgt_1d)

    g = int(round(n_tokens ** 0.5))
    cos_map = cos_map_flat.reshape(B, g, g)
    l2_map = l2_map_flat.reshape(B, g, g)
    surprise_f32 = _compute_surprise_stats(cos_map, l2_map)

    diag = {
        "n_hidden_states": len(hs),
        "n_tokens": n_tokens,
        "hidden_dim": z_raw.shape[-1],
        "mean_cos_sim_ln": cos_sim_ln_sum / max(1, n_patches),
        "mean_cos_sim_raw": cos_sim_raw_sum / max(1, n_patches),
    }
    return feats_f16, surprise_f32, diag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 32-image smoke test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-imgs", type=int, default=32)
    args = ap.parse_args()

    split_path = Path(__file__).resolve().parent / "split_manifest.json"
    data = json.loads(split_path.read_text(encoding="utf-8"))
    reals = [r["path"] for r in data["genimage"] if r["split"] == "real_train"][: args.n_imgs]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Loading {MODEL_ID} on {dev}...", flush=True)
    model, mean, std, size = load_vjepa2(MODEL_ID, device=dev)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | norm mean={mean}, std={std}, size={size}", flush=True)

    masks = build_checkerboard_masks(grid=size // 16, block=4, device=dev)
    tensors = []
    for p in reals:
        with Image.open(p) as im:
            tensors.append(preprocess_pil_to_video_tensor(im, size=size, mean=mean, std=std, mode="center"))
    all_pv = torch.stack(tensors, dim=0)

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        # Warmup
        _ = extract_batch(model, all_pv[: min(4, len(all_pv))], masks)
        torch.cuda.synchronize()

    t1 = time.perf_counter()
    all_f, all_s = [], []
    last_diag = {}
    for i in range(0, len(all_pv), args.batch_size):
        f, s, last_diag = extract_batch(model, all_pv[i : i + args.batch_size], masks)
        all_f.append(f.cpu())
        all_s.append(s.cpu())
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t1

    F_cat = torch.cat(all_f, dim=0)
    S_cat = torch.cat(all_s, dim=0)
    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0

    print("\n=== V-JEPA 2 Smoke Test ===")
    print(f"feats shape: {tuple(F_cat.shape)}, dtype={F_cat.dtype}, finite={bool(torch.isfinite(F_cat).all())}")
    print(f"surprise shape: {tuple(S_cat.shape)}, dtype={S_cat.dtype}, finite={bool(torch.isfinite(S_cat).all())}")
    print(f"diag: {last_diag}")
    print(f"surprise mean: {[round(x, 4) for x in S_cat.mean(dim=0).tolist()]}")
    print(f"throughput: {len(all_pv) / dt:.2f} img/s ({dt:.2f}s for {len(all_pv)} imgs), peak VRAM={vram_gb:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
