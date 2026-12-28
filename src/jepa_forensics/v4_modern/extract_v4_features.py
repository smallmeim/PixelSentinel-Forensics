#!/usr/bin/env python
"""Delta feature extraction for v4 modern datasets (reuses existing GenImage/OOD caches).

Extracts BOTH V-JEPA 2 (L8+L16+Surprise, 6144-d feats + 14-d surprise) and DINOv2-Small (L4+L8+L12, 3456-d)
for ONLY the new v4 images:
  - v4_new_clean     (~14,000 QwenImage, GPTImage25, OpenImages_HR, DailyBench_Real512)
  - v4_new_train_aug (~9,800 train split with resolution- and compression-matched augmentation)
  - v4_blind_clean   (GPT-Image2 & NanoBanana2, 100% blind 2026 sets)
  - v4_robust_test   (jpeg75 & resize512_jpeg80 on up to 400 OpenImages_HR_test, GPT-Image2, NanoBanana2)

Saves to D:/aigi/jepa_cache/v4_delta/:
  vjepa2_v4_{clean,train_aug,blind,robust}.pt
  dino_v4_{clean,train_aug,blind,robust}.pt
"""

from __future__ import annotations

import gc
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V3_DIR = PARENT / "v3_distill"
for p in (PARENT, V3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import vjepa2_extractor as VE  # noqa: E402
from extract_dinov2 import LAYERS as DINO_LAYERS, LOCAL_DIR as DINO_DIR, MEAN as DINO_MEAN, SIZE as DINO_SIZE, STD as DINO_STD  # noqa: E402

MANIFEST_PATH = HERE / "split_manifest_v4.json"
OUT_DIR = Path(r"D:\aigi\jepa_cache\v4_delta")
SEED = 20261228
SHORT_SCALES = (256, 384, 512, 768, 1024)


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


def _apply_mode(im: Image.Image, size: int, mode: str, rng: random.Random) -> Image.Image:
    im = im.convert("RGB")
    if mode == "v4_aug":
        # Resolution- and compression-matched aug so real/fake overlap across scale & JPEG quality
        target_pre = rng.choice(SHORT_SCALES)
        if min(im.size) > target_pre:
            im = _resize_short(im, target_pre)
        im = _jpeg_rt(im, rng.randint(55, 95))
        if rng.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
        if rng.random() < 0.50:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        im = _resize_short(im, rng.randint(size, int(size * 1.375)))
        w, h = im.size
        x0 = rng.randint(0, w - size) if w > size else 0
        y0 = rng.randint(0, h - size) if h > size else 0
        return im.crop((x0, y0, x0 + size, y0 + size))
    if mode == "jpeg75":
        im = _jpeg_rt(im, 75)
        im = _resize_short(im, size)
        w, h = im.size
        return im.crop(((w - size) // 2, (h - size) // 2, (w - size) // 2 + size, (h - size) // 2 + size))
    if mode == "resize512_jpeg80":
        if min(im.size) > 512:
            im = _resize_short(im, 512)
        im = _jpeg_rt(im, 80)
        im = _resize_short(im, size)
        w, h = im.size
        return im.crop(((w - size) // 2, (h - size) // 2, (w - size) // 2 + size, (h - size) // 2 + size))
    if mode == "center":
        im = _resize_short(im, size)
        w, h = im.size
        return im.crop(((w - size) // 2, (h - size) // 2, (w - size) // 2 + size, (h - size) // 2 + size))
    raise ValueError(f"Unknown mode: {mode}")


class V4Dataset(Dataset):
    def __init__(self, paths: List[str], size: int, mean: Tuple[float, ...], std: Tuple[float, ...], mode: str, is_video: bool, seed: int = SEED):
        self.paths = paths
        self.size = size
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.mode = mode
        self.is_video = is_video
        self.seed = seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rng = random.Random(self.seed + idx * 9973)
        with Image.open(self.paths[idx]) as im:
            im = _apply_mode(im, self.size, self.mode, rng)
            arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
        arr = (arr - self.mean) / self.std
        t = torch.from_numpy(arr.copy())
        if self.is_video:
            t = t.unsqueeze(0).repeat(2, 1, 1, 1).contiguous()
        return t, idx


def extract_vjepa2_list(model, masks, paths: List[str], size: int, mean, std, mode: str, bs: int, workers: int, label: str, seed: int = SEED):
    ds = V4Dataset(paths, size=size, mean=mean, std=std, mode=mode, is_video=True, seed=seed)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    n = len(paths)
    feats_out = torch.empty((n, 6144), dtype=torch.float16)
    surp_out = torch.empty((n, 14), dtype=torch.float32)
    t0 = time.perf_counter()
    done = 0
    for pv, idxs in dl:
        f, s, _ = VE.extract_batch(model, pv, masks)
        fc, sc = f.cpu(), s.cpu()
        if not torch.isfinite(fc).all() or not torch.isfinite(sc).all():
            raise RuntimeError(f"Non-finite V-JEPA2 feature in {label}")
        feats_out[idxs] = fc
        surp_out[idxs] = sc
        done += pv.shape[0]
        if done % (bs * 32) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [VJ2:{label}] {done}/{n} ({done/max(dt,1e-3):.1f} img/s, {dt:.1f}s)", flush=True)
    return feats_out, surp_out


@torch.no_grad()
def extract_dino_list(model, paths: List[str], mode: str, bs: int, workers: int, label: str, seed: int = SEED):
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ds = V4Dataset(paths, size=DINO_SIZE, mean=DINO_MEAN, std=DINO_STD, mode=mode, is_video=False, seed=seed)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    n = len(paths)
    out = torch.empty((n, 3456), dtype=torch.float16)
    t0 = time.perf_counter()
    done = 0
    for x, idxs in dl:
        x = x.to(dev, dtype=dtype, non_blocking=True)
        hs = model(pixel_values=x, output_hidden_states=True).hidden_states
        parts = []
        for li in DINO_LAYERS:
            h = hs[li].float()
            parts.extend([h[:, 1:, :].mean(1), h[:, 1:, :].std(1, unbiased=False), h[:, 0, :]])
        f = torch.cat(parts, dim=1).to(torch.float16).cpu()
        if not torch.isfinite(f).all():
            raise RuntimeError(f"Non-finite DINOv2 feature in {label}")
        out[idxs] = f
        done += x.shape[0]
        if done % (bs * 20) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [DINO:{label}] {done}/{n} ({done/max(dt,1e-3):.1f} img/s, {dt:.1f}s)", flush=True)
    return out


def main() -> int:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    v4_new = sp["v4_new"]
    v4_blind = sp["v4_blind"]
    tr_recs = [r for r in v4_new if r["split"] in ("real_train", "fake_seen_train")]

    rng = random.Random(SEED)
    oi_test = [r for r in v4_new if r["generator"] == "OpenImages_HR" and r["split"] == "real_test"]
    rob_subsets = {
        "OpenImages_HR_test": rng.sample(oi_test, min(400, len(oi_test))),
        "GPT-Image2": rng.sample(v4_blind["GPT-Image2"], min(400, len(v4_blind["GPT-Image2"]))),
        "NanoBanana2": rng.sample(v4_blind["NanoBanana2"], min(400, len(v4_blind["NanoBanana2"]))),
    }
    print(f"Delta plan: clean={len(v4_new)}, train_aug={len(tr_recs)}, "
          f"blind={ {k: len(v) for k, v in v4_blind.items()} }, "
          f"robust={ {k: len(v) for k, v in rob_subsets.items()} }", flush=True)

    # ---------- Phase 1: V-JEPA 2 ----------
    vj_paths = {
        "clean": OUT_DIR / "vjepa2_v4_clean.pt",
        "aug": OUT_DIR / "vjepa2_v4_train_aug.pt",
        "blind": OUT_DIR / "vjepa2_v4_blind.pt",
        "robust": OUT_DIR / "vjepa2_v4_robust.pt",
    }
    if not all(p.exists() for p in vj_paths.values()):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\nLoading V-JEPA 2 on {dev}...", flush=True)
        vj_model, vj_mean, vj_std, vj_size = VE.load_vjepa2(VE.MODEL_ID, device=dev)
        masks = VE.build_checkerboard_masks(grid=vj_size // 16, block=4, device=dev)

        if not vj_paths["clean"].exists():
            f, s = extract_vjepa2_list(vj_model, masks, [r["path"] for r in v4_new], vj_size, vj_mean, vj_std, "center", 32, 4, "clean")
            torch.save({
                "feats": f, "surprise": s,
                "paths": [r["path"] for r in v4_new],
                "labels": torch.tensor([r["label"] for r in v4_new], dtype=torch.long),
                "generators": [r["generator"] for r in v4_new],
                "splits": [r["split"] for r in v4_new],
            }, vj_paths["clean"])
            print(f"Saved {vj_paths['clean']} ({vj_paths['clean'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not vj_paths["aug"].exists():
            f, s = extract_vjepa2_list(vj_model, masks, [r["path"] for r in tr_recs], vj_size, vj_mean, vj_std, "v4_aug", 32, 4, "train_aug", seed=SEED + 313)
            torch.save({
                "feats": f, "surprise": s,
                "paths": [r["path"] for r in tr_recs],
                "labels": torch.tensor([r["label"] for r in tr_recs], dtype=torch.long),
                "generators": [r["generator"] for r in tr_recs],
                "splits": [r["split"] for r in tr_recs],
            }, vj_paths["aug"])
            print(f"Saved {vj_paths['aug']} ({vj_paths['aug'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not vj_paths["blind"].exists():
            b_out: Dict[str, Any] = {}
            for gname, recs in v4_blind.items():
                f, s = extract_vjepa2_list(vj_model, masks, [r["path"] for r in recs], vj_size, vj_mean, vj_std, "center", 32, 4, f"blind_{gname}")
                b_out[gname] = {
                    "feats": f, "surprise": s,
                    "paths": [r["path"] for r in recs],
                    "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                    "names": [Path(r["path"]).name for r in recs],
                }
            torch.save(b_out, vj_paths["blind"])
            print(f"Saved {vj_paths['blind']} ({vj_paths['blind'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not vj_paths["robust"].exists():
            r_out: Dict[str, Any] = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                r_out[deg] = {}
                for sname, recs in rob_subsets.items():
                    f, s = extract_vjepa2_list(vj_model, masks, [r["path"] for r in recs], vj_size, vj_mean, vj_std, deg, 32, 2, f"{deg}_{sname}")
                    r_out[deg][sname] = {
                        "feats": f, "surprise": s,
                        "paths": [r["path"] for r in recs],
                        "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                    }
            torch.save(r_out, vj_paths["robust"])
            print(f"Saved {vj_paths['robust']} ({vj_paths['robust'].stat().st_size/1e6:.1f} MB)", flush=True)

        del vj_model, masks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("All V-JEPA 2 v4 delta caches exist, skipping Phase 1.", flush=True)

    # ---------- Phase 2: DINOv2-Small ----------
    dn_paths = {
        "clean": OUT_DIR / "dino_v4_clean.pt",
        "aug": OUT_DIR / "dino_v4_train_aug.pt",
        "blind": OUT_DIR / "dino_v4_blind.pt",
        "robust": OUT_DIR / "dino_v4_robust.pt",
    }
    if not all(p.exists() for p in dn_paths.values()):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        print(f"\nLoading DINOv2-Small on {dev} ({dtype})...", flush=True)
        dn_model = Dinov2Model.from_pretrained(str(DINO_DIR), dtype=dtype, local_files_only=True).to(dev).eval()

        if not dn_paths["clean"].exists():
            f = extract_dino_list(dn_model, [r["path"] for r in v4_new], "center", 128, 4, "clean")
            torch.save({
                "feats": f,
                "paths": [r["path"] for r in v4_new],
                "labels": torch.tensor([r["label"] for r in v4_new], dtype=torch.long),
                "generators": [r["generator"] for r in v4_new],
                "splits": [r["split"] for r in v4_new],
            }, dn_paths["clean"])
            print(f"Saved {dn_paths['clean']} ({dn_paths['clean'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not dn_paths["aug"].exists():
            f = extract_dino_list(dn_model, [r["path"] for r in tr_recs], "v4_aug", 128, 4, "train_aug", seed=SEED + 313)
            torch.save({
                "feats": f,
                "paths": [r["path"] for r in tr_recs],
                "labels": torch.tensor([r["label"] for r in tr_recs], dtype=torch.long),
                "generators": [r["generator"] for r in tr_recs],
                "splits": [r["split"] for r in tr_recs],
            }, dn_paths["aug"])
            print(f"Saved {dn_paths['aug']} ({dn_paths['aug'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not dn_paths["blind"].exists():
            b_out = {}
            for gname, recs in v4_blind.items():
                f = extract_dino_list(dn_model, [r["path"] for r in recs], "center", 128, 4, f"blind_{gname}")
                b_out[gname] = {
                    "feats": f,
                    "paths": [r["path"] for r in recs],
                    "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                    "names": [Path(r["path"]).name for r in recs],
                }
            torch.save(b_out, dn_paths["blind"])
            print(f"Saved {dn_paths['blind']} ({dn_paths['blind'].stat().st_size/1e6:.1f} MB)", flush=True)

        if not dn_paths["robust"].exists():
            r_out = {}
            for deg in ("jpeg75", "resize512_jpeg80"):
                r_out[deg] = {}
                for sname, recs in rob_subsets.items():
                    f = extract_dino_list(dn_model, [r["path"] for r in recs], deg, 128, 2, f"{deg}_{sname}")
                    r_out[deg][sname] = {
                        "feats": f,
                        "paths": [r["path"] for r in recs],
                        "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                    }
            torch.save(r_out, dn_paths["robust"])
            print(f"Saved {dn_paths['robust']} ({dn_paths['robust'].stat().st_size/1e6:.1f} MB)", flush=True)

        del dn_model
    else:
        print("All DINOv2 v4 delta caches exist, skipping Phase 2.", flush=True)

    # Final sanity verification of all 8 files
    for tag, p in {**{f"vj_{k}": v for k, v in vj_paths.items()}, **{f"dn_{k}": v for k, v in dn_paths.items()}}.items():
        assert p.exists(), f"Missing {p}"
        print(f"  VERIFIED {tag:10s}: {p.name} ({p.stat().st_size/1e6:.1f} MB)")
    print(f"\nAll 8 v4 delta caches ready in {time.perf_counter()-t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
