#!/usr/bin/env python
"""Extract multi-layer DINOv2-Small features (layers 4, 8, 12: mean + std + CLS = 3456-d).

Layout per layer (1152 dims):
  [0:384]   patch spatial mean
  [384:768] patch spatial std
  [768:1152] CLS token
Concatenated:
  [0:1152]    Layer 4
  [1152:2304] Layer 8
  [2304:3456] Layer 12

Caches under D:/aigi/jepa_cache/dinov2_cache/:
  - genimage_clean.pt      (27,083 images)
  - genimage_train_aug.pt  (17,775 train images)
  - ood_clean.pt           (5 OOD sets)
  - robust_test.pt         (exact same 400/400/400/100 subsets as V-JEPA 2 cache)
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

LOCAL_DIR = Path(r"D:\aigi\jepa_cache\dinov2_small")
CACHE_OUT = Path(r"D:\aigi\jepa_cache\dinov2_cache")
SPLIT_PATH = Path(__file__).resolve().parent.parent / "split_manifest.json"
VJEPA_ROB_PATH = Path(r"D:\aigi\jepa_cache\robust_test.pt")

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
LAYERS = (4, 8, 12)
SEED = 20261208


def _resize_short(im: Image.Image, target: int) -> Image.Image:
    w, h = im.size
    if w == target and h == target:
        return im
    s = target / min(w, h)
    return im.resize((max(target, int(round(w * s))), max(target, int(round(h * s)))), Image.BICUBIC)


def _jpeg_rt(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def preprocess_dino(
    im: Image.Image, mode: str = "center", rng: random.Random | None = None
) -> torch.Tensor:
    im = im.convert("RGB")
    r = rng if rng is not None else random
    if mode == "aug":
        if r.random() < 0.85:
            im = _jpeg_rt(im, r.randint(60, 95))
        if r.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=r.uniform(0.3, 1.0)))
        if r.random() < 0.50:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        im = _resize_short(im, r.randint(SIZE, int(SIZE * 1.375)))
        w, h = im.size
        x0 = r.randint(0, w - SIZE) if w > SIZE else 0
        y0 = r.randint(0, h - SIZE) if h > SIZE else 0
        im = im.crop((x0, y0, x0 + SIZE, y0 + SIZE))
    elif mode == "jpeg75":
        im = _jpeg_rt(im, 75)
        im = _resize_short(im, SIZE)
        w, h = im.size
        im = im.crop(((w - SIZE) // 2, (h - SIZE) // 2, (w - SIZE) // 2 + SIZE, (h - SIZE) // 2 + SIZE))
    elif mode == "resize512_jpeg80":
        if min(im.size) > 512:
            im = _resize_short(im, 512)
        im = _jpeg_rt(im, 80)
        im = _resize_short(im, SIZE)
        w, h = im.size
        im = im.crop(((w - SIZE) // 2, (h - SIZE) // 2, (w - SIZE) // 2 + SIZE, (h - SIZE) // 2 + SIZE))
    elif mode == "center":
        im = _resize_short(im, SIZE)
        w, h = im.size
        im = im.crop(((w - SIZE) // 2, (h - SIZE) // 2, (w - SIZE) // 2 + SIZE, (h - SIZE) // 2 + SIZE))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    m = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    return ((t - m) / s).contiguous()


class DinoDataset(Dataset):
    def __init__(self, paths: List[str], mode: str = "center", seed: int = SEED):
        self.paths = paths
        self.mode = mode
        self.seed = seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rng = random.Random(self.seed + idx * 9973) if self.mode == "aug" else None
        with Image.open(self.paths[idx]) as im:
            t = preprocess_dino(im, mode=self.mode, rng=rng)
        return t, idx


@torch.no_grad()
def extract_list(
    model: Dinov2Model,
    paths: List[str],
    mode: str,
    batch_size: int,
    num_workers: int,
    label: str,
    seed: int = SEED,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ds = DinoDataset(paths, mode=mode, seed=seed)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    n = len(paths)
    out = torch.empty((n, 3456), dtype=torch.float16)
    t0 = time.perf_counter()
    done = 0
    for x, idxs in dl:
        x = x.to(dev, dtype=dtype, non_blocking=True)
        res = model(pixel_values=x, output_hidden_states=True)
        hs = res.hidden_states
        parts = []
        for li in LAYERS:
            h = hs[li].float()  # (B, 1+256, 384)
            cls = h[:, 0, :]
            patch = h[:, 1:, :]
            parts.append(patch.mean(dim=1))
            parts.append(patch.std(dim=1, unbiased=False))
            parts.append(cls)
        f = torch.cat(parts, dim=1).to(torch.float16).cpu()
        if not torch.isfinite(f).all():
            raise RuntimeError(f"Non-finite DINOv2 output in {label} at idx={idxs[0].item()}")
        out[idxs] = f
        done += x.shape[0]
        if done % (batch_size * 40) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [{label}] {done}/{n} ({done / max(dt, 1e-6):.1f} img/s, {dt:.1f}s)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    CACHE_OUT.mkdir(parents=True, exist_ok=True)
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    gen_records = split_data["genimage"]
    ood_dict = split_data["ood"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print(f"Loading DINOv2-Small from {LOCAL_DIR} on {dev} ({dtype})...", flush=True)
    model = Dinov2Model.from_pretrained(str(LOCAL_DIR), dtype=dtype, local_files_only=True).to(dev).eval()
    t_all = time.perf_counter()

    # 1. Clean
    p_clean = CACHE_OUT / "genimage_clean.pt"
    if args.force or not p_clean.exists():
        print(f"\nExtracting DINOv2 genimage_clean ({len(gen_records)})...", flush=True)
        feats = extract_list(model, [r["path"] for r in gen_records], "center", args.batch_size, args.num_workers, "dino_clean")
        torch.save({
            "feats": feats,
            "paths": [r["path"] for r in gen_records],
            "labels": torch.tensor([r["label"] for r in gen_records], dtype=torch.long),
            "generators": [r["generator"] for r in gen_records],
            "splits": [r["split"] for r in gen_records],
            "layers": LAYERS,
        }, p_clean)
        print(f"Saved {p_clean} ({p_clean.stat().st_size/1e6:.1f} MB)", flush=True)

    # 2. Train aug
    p_aug = CACHE_OUT / "genimage_train_aug.pt"
    if args.force or not p_aug.exists():
        tr_idx = [i for i, r in enumerate(gen_records) if r["split"] in ("real_train", "fake_seen_train")]
        tr_recs = [gen_records[i] for i in tr_idx]
        print(f"\nExtracting DINOv2 train_aug ({len(tr_recs)})...", flush=True)
        feats_a = extract_list(
            model, [r["path"] for r in tr_recs], "aug", args.batch_size, args.num_workers, "dino_aug", seed=SEED + 101
        )
        torch.save({
            "feats": feats_a,
            "clean_indices": torch.tensor(tr_idx, dtype=torch.long),
            "labels": torch.tensor([r["label"] for r in tr_recs], dtype=torch.long),
            "generators": [r["generator"] for r in tr_recs],
            "splits": [r["split"] for r in tr_recs],
        }, p_aug)
        print(f"Saved {p_aug} ({p_aug.stat().st_size/1e6:.1f} MB)", flush=True)

    # 3. OOD
    p_ood = CACHE_OUT / "ood_clean.pt"
    if args.force or not p_ood.exists():
        ood_out: Dict[str, Any] = {}
        for name, recs in ood_dict.items():
            if not recs:
                continue
            print(f"\nExtracting DINOv2 OOD {name} ({len(recs)})...", flush=True)
            f_o = extract_list(
                model, [r["path"] for r in recs], "center",
                min(args.batch_size, max(1, len(recs))),
                0 if len(recs) < 32 else min(2, args.num_workers),
                f"dino_ood_{name}",
            )
            ood_out[name] = {
                "feats": f_o,
                "paths": [r["path"] for r in recs],
                "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                "names": [r.get("name", Path(r["path"]).name) for r in recs],
            }
        torch.save(ood_out, p_ood)
        print(f"Saved {p_ood} ({p_ood.stat().st_size/1e6:.1f} MB)", flush=True)

    # 4. Robustness (exact same subsets as V-JEPA 2 cache)
    p_rob = CACHE_OUT / "robust_test.pt"
    if args.force or not p_rob.exists():
        ref_rob = torch.load(VJEPA_ROB_PATH, map_location="cpu", weights_only=False)
        rob_out: Dict[str, Any] = {}
        for deg, dmap in ref_rob.items():
            rob_out[deg] = {}
            for sname, d in dmap.items():
                print(f"\nExtracting DINOv2 robust {deg}/{sname} ({len(d['paths'])})...", flush=True)
                f_r = extract_list(
                    model, d["paths"], deg, min(args.batch_size, len(d["paths"])),
                    min(2, args.num_workers), f"dino_{deg}_{sname}",
                )
                rob_out[deg][sname] = {
                    "feats": f_r,
                    "paths": d["paths"],
                    "labels": d["labels"],
                }
        torch.save(rob_out, p_rob)
        print(f"Saved {p_rob} ({p_rob.stat().st_size/1e6:.1f} MB)", flush=True)

    print(f"\nALL DINOv2 caches ready in {time.perf_counter()-t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
