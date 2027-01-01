#!/usr/bin/env python
"""v7 Step 1: Download official Meta I-JEPA (ViT-H/14) & extract resumable 3-layer features.

Model: facebook/ijepa_vith14_1k (632M params, native static-image JEPA, 224x224, 256 tokens x 1280-d)
Layers extracted: (16, 24, 32) -> spatial mean + std = 7680-d float16 per image.
Caches saved to D:/aigi/jepa_cache/ijepa_cache/ with exact 1:1 path alignment to v4_delta / v5_soup_cache.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader
from transformers import IJepaModel

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
V4_DIR = PARENT / "v4_modern"
for p in (PARENT, V3_DIR, V4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from extract_v4_features import V4Dataset  # noqa: E402

REPO_ID = "facebook/ijepa_vith14_1k"
CACHE_DIR = Path(r"D:\aigi\jepa_cache")
DELTA_DIR = CACHE_DIR / "v4_delta"
MODEL_DIR = CACHE_DIR / "ijepa_vith14_1k"
OUT_DIR = CACHE_DIR / "ijepa_cache"

LAYERS = (16, 24, 32)
FEAT_DIM = 7680  # 3 * (1280 mean + 1280 std)
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
DEFAULT_SIZE = 224
SEED = 20261229


def ensure_model_downloaded() -> None:
    has_cfg = (MODEL_DIR / "config.json").exists()
    has_weights = any(MODEL_DIR.glob("*.safetensors")) or any(MODEL_DIR.glob("*.bin"))
    if has_cfg and has_weights:
        print(f"I-JEPA weights already cached at {MODEL_DIR}", flush=True)
        return

    if not os.environ.get("HTTP_PROXY"):
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:12000"
    if not os.environ.get("HTTPS_PROXY"):
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:12000"

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, 3):
        try:
            print(f"Downloading {REPO_ID} -> {MODEL_DIR} (attempt {attempt}/2)...", flush=True)
            snapshot_download(
                repo_id=REPO_ID,
                local_dir=str(MODEL_DIR),
                allow_patterns=["*.json", "*.safetensors", "*.bin"],
            )
            return
        except Exception as exc:
            last_err = exc
            print(f"  Download attempt {attempt} failed: {exc}", flush=True)
    # Single mirror fallback
    try:
        print("Trying HF mirror fallback (https://hf-mirror.com)...", flush=True)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=str(MODEL_DIR),
            allow_patterns=["*.json", "*.safetensors", "*.bin"],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to download {REPO_ID}: prev={last_err}, mirror={exc}") from exc


def load_preproc_stats() -> Tuple[Tuple[float, ...], Tuple[float, ...], int]:
    pp = MODEL_DIR / "preprocessor_config.json"
    if not pp.exists():
        return DEFAULT_MEAN, DEFAULT_STD, DEFAULT_SIZE
    cfg = json.loads(pp.read_text(encoding="utf-8"))
    mean = tuple(float(x) for x in cfg.get("image_mean", DEFAULT_MEAN))
    std = tuple(float(x) for x in cfg.get("image_std", DEFAULT_STD))
    sz = cfg.get("size", DEFAULT_SIZE)
    if isinstance(sz, dict):
        size = int(sz.get("height", sz.get("shortest_edge", DEFAULT_SIZE)))
    else:
        size = int(sz)
    return mean, std, size


@torch.no_grad()
def extract_list(
    model: IJepaModel,
    paths: List[str],
    mode: str,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    size: int,
    label: str,
    seed: int = SEED,
    bs: int = 128,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n = len(paths)
    workers = 4 if n >= 2000 else 0
    ds = V4Dataset(paths, size=size, mean=mean, std=std, mode=mode, is_video=False, seed=seed)

    cur_bs = min(bs, max(1, n))
    for attempt in range(2):
        dl = DataLoader(
            ds,
            batch_size=cur_bs,
            shuffle=False,
            num_workers=workers,
            pin_memory=(dev.type == "cuda"),
            persistent_workers=(workers > 0),
        )
        out = torch.empty((n, FEAT_DIM), dtype=torch.float16)
        t0 = time.perf_counter()
        done = 0
        try:
            for x, idxs in dl:
                x = x.to(dev, dtype=dtype, non_blocking=True)
                res = model(pixel_values=x, output_hidden_states=True)
                hs = res.hidden_states
                parts = []
                for li in LAYERS:
                    h = hs[li].float()
                    parts.append(h.mean(dim=1))
                    parts.append(h.std(dim=1, unbiased=False))
                feat = torch.cat(parts, dim=1).to(torch.float16).cpu()
                if not torch.isfinite(feat).all():
                    raise RuntimeError(f"Non-finite I-JEPA feature in {label}")
                out[idxs] = feat
                done += x.shape[0]
                if done % (cur_bs * 20) == 0 or done == n:
                    dt = time.perf_counter() - t0
                    print(f"  [IJEPA:{label}] {done}/{n} ({done/max(dt,1e-3):.1f} img/s, {dt:.1f}s)", flush=True)
            return out
        except torch.cuda.OutOfMemoryError:
            if attempt == 0 and cur_bs > 64:
                print(f"  CUDA OOM at bs={cur_bs} on {label}, retrying with bs=64...", flush=True)
                cur_bs = 64
                torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError(f"Extraction failed for {label}")


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_model_downloaded()
    mean, std, size = load_preproc_stats()
    print(f"I-JEPA preproc: size={size}, mean={mean}, std={std}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = IJepaModel.from_pretrained(str(MODEL_DIR), dtype=dtype, local_files_only=True).to(dev).eval()

    # Smoke test hidden states shape & indices
    with torch.no_grad():
        dummy = torch.zeros((2, 3, size, size), device=dev, dtype=dtype)
        res = model(pixel_values=dummy, output_hidden_states=True)
        hs = res.hidden_states
        print(f"Smoke check: n_hidden_states={len(hs)}, hs[16].shape={tuple(hs[16].shape)}, hs[32].shape={tuple(hs[32].shape)}", flush=True)
        assert len(hs) == 33, f"Expected 33 hidden states, got {len(hs)}"
        assert hs[16].shape[-1] == 1280 and hs[16].shape[1] == 256, f"Unexpected shape: {hs[16].shape}"
        assert torch.isfinite(hs[32].float()).all(), "Non-finite smoke output!"

    # Load exact reference manifests/caches for 1:1 path alignment
    vj_c_old = torch.load(CACHE_DIR / "genimage_clean.pt", map_location="cpu", weights_only=False)
    vj_a_old = torch.load(CACHE_DIR / "genimage_train_aug.pt", map_location="cpu", weights_only=False)
    vj_ood = torch.load(CACHE_DIR / "ood_clean.pt", map_location="cpu", weights_only=False)
    vj_rob_old = torch.load(CACHE_DIR / "robust_test.pt", map_location="cpu", weights_only=False)

    vj_c_new = torch.load(DELTA_DIR / "vjepa2_v4_clean.pt", map_location="cpu", weights_only=False)
    vj_a_new = torch.load(DELTA_DIR / "vjepa2_v4_train_aug.pt", map_location="cpu", weights_only=False)
    vj_blind = torch.load(DELTA_DIR / "vjepa2_v4_blind.pt", map_location="cpu", weights_only=False)
    vj_rob_new = torch.load(DELTA_DIR / "vjepa2_v4_robust.pt", map_location="cpu", weights_only=False)

    p_co = OUT_DIR / "gi_clean.pt"
    p_ao = OUT_DIR / "gi_aug.pt"
    p_cn = OUT_DIR / "v4_clean.pt"
    p_an = OUT_DIR / "v4_aug.pt"
    p_od = OUT_DIR / "ood_clean.pt"
    p_bl = OUT_DIR / "v4_blind.pt"
    p_ro = OUT_DIR / "rob_old.pt"
    p_rn = OUT_DIR / "rob_v4.pt"

    if not p_co.exists():
        torch.save(extract_list(model, list(vj_c_old["paths"]), "center", mean, std, size, "gi_clean"), p_co)
    if not p_ao.exists():
        old_aug_paths = [vj_c_old["paths"][int(i)] for i in vj_a_old["clean_indices"]]
        torch.save(extract_list(model, old_aug_paths, "v4_aug", mean, std, size, "gi_aug", seed=20261208 + 101), p_ao)
    if not p_cn.exists():
        torch.save(extract_list(model, list(vj_c_new["paths"]), "center", mean, std, size, "v4_clean"), p_cn)
    if not p_an.exists():
        torch.save(extract_list(model, list(vj_a_new["paths"]), "v4_aug", mean, std, size, "v4_aug", seed=20261228 + 313), p_an)
    if not p_od.exists():
        ood_f: Dict[str, Dict] = {}
        for k, d in vj_ood.items():
            if not isinstance(d, dict) or "paths" not in d:
                continue
            valid_idx = [i for i, pp in enumerate(d["paths"]) if Path(pp).exists()]
            vpaths = [d["paths"][i] for i in valid_idx]
            vnames = [d["names"][i] for i in valid_idx]
            fts = extract_list(model, vpaths, "center", mean, std, size, f"ood_{k}")
            ood_f[k] = {"feats": fts, "names": vnames}
        torch.save(ood_f, p_od)
    if not p_bl.exists():
        bl_f = {k: extract_list(model, list(d["paths"]), "center", mean, std, size, f"blind_{k}") for k, d in vj_blind.items()}
        torch.save(bl_f, p_bl)
    if not p_ro.exists():
        ro_f = {}
        for deg in ("jpeg75", "resize512_jpeg80"):
            ro_f[deg] = {sn: extract_list(model, list(d["paths"]), deg, mean, std, size, f"ro_{deg}_{sn}") for sn, d in vj_rob_old[deg].items()}
        torch.save(ro_f, p_ro)
    if not p_rn.exists():
        rn_f = {}
        for deg in ("jpeg75", "resize512_jpeg80"):
            rn_f[deg] = {sn: extract_list(model, list(d["paths"]), deg, mean, std, size, f"rn_{deg}_{sn}") for sn, d in vj_rob_new[deg].items()}
        torch.save(rn_f, p_rn)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nAll 8 I-JEPA caches ready in {OUT_DIR} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for p in (p_co, p_ao, p_cn, p_an, p_od, p_bl, p_ro, p_rn):
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name:16s}: {mb:6.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
