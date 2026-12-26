#!/usr/bin/env python
"""Extract and cache V-JEPA 2 multi-layer features + masked predictor surprise vectors.

Caches under D:/aigi/jepa_cache/:
  - genimage_clean.pt      : all GenImage-HF split records (clean, aspect-preserving 256)
  - genimage_train_aug.pt  : 1 degraded view (JPEG Q=60..95 + scale/crop/blur/flip) for train split
  - ood_clean.pt           : handwriting_99, real_highres, joycn_modern_ai, site_samples, user_cat
  - robust_test.pt         : jpeg75 and resize512_jpeg80 stress tests on real_test/SDXL/DALLE2/hw99
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vjepa2_extractor as VE  # noqa: E402

CACHE_DIR = Path(r"D:\aigi\jepa_cache")
SPLIT_PATH = HERE / "split_manifest.json"
SEED = 20261208


class ImageVideoDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        size: int,
        mean: Tuple[float, ...],
        std: Tuple[float, ...],
        mode: str = "center",
        seed: int = SEED,
    ):
        self.records = records
        self.size = size
        self.mean = mean
        self.std = std
        self.mode = mode
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p = self.records[idx]["path"]
        rng = random.Random(self.seed + idx * 9973) if self.mode == "aug" else None
        with Image.open(p) as im:
            pv = VE.preprocess_pil_to_video_tensor(
                im, size=self.size, mean=self.mean, std=self.std, mode=self.mode, rng=rng
            )
        return pv, idx


def extract_records(
    model,
    masks,
    records: List[Dict[str, Any]],
    size: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
    mode: str,
    batch_size: int,
    num_workers: int,
    label: str,
    seed: int = SEED,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = ImageVideoDataset(records, size=size, mean=mean, std=std, mode=mode, seed=seed)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    n = len(records)
    feats_out = torch.empty((n, 6144), dtype=torch.float16)
    surp_out = torch.empty((n, 14), dtype=torch.float32)

    t0 = time.perf_counter()
    done = 0
    for pv, idxs in dl:
        f, s, _ = VE.extract_batch(model, pv, masks)
        f_cpu = f.cpu()
        s_cpu = s.cpu()
        if not torch.isfinite(f_cpu).all() or not torch.isfinite(s_cpu).all():
            raise RuntimeError(f"Non-finite V-JEPA 2 output detected in {label} around idx={idxs[0].item()}")
        feats_out[idxs] = f_cpu
        surp_out[idxs] = s_cpu
        done += pv.shape[0]
        if done % (batch_size * 40) == 0 or done == n:
            dt = time.perf_counter() - t0
            print(f"  [{label}] {done}/{n} ({done / max(dt, 1e-6):.1f} img/s, {dt:.1f}s)", flush=True)
    return feats_out, surp_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--skip-aug", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    gen_records = split_data["genimage"]
    ood_dict = split_data["ood"]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Loading {VE.MODEL_ID} on {dev}...", flush=True)
    model, mean, std, size = VE.load_vjepa2(VE.MODEL_ID, device=dev)
    masks = VE.build_checkerboard_masks(grid=size // 16, block=4, device=dev)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | batch_size={args.batch_size}, workers={args.num_workers}", flush=True)

    # 1. GenImage clean
    clean_path = CACHE_DIR / "genimage_clean.pt"
    if args.force or not clean_path.exists():
        print(f"\nExtracting genimage_clean ({len(gen_records)} images)...", flush=True)
        feats, surp = extract_records(
            model, masks, gen_records, size, mean, std,
            mode="center", batch_size=args.batch_size, num_workers=args.num_workers, label="genimage_clean",
        )
        torch.save({
            "feats": feats,
            "surprise": surp,
            "paths": [r["path"] for r in gen_records],
            "labels": torch.tensor([r["label"] for r in gen_records], dtype=torch.long),
            "generators": [r["generator"] for r in gen_records],
            "splits": [r["split"] for r in gen_records],
            "surprise_names": VE.SURPRISE_NAMES,
            "model_id": VE.MODEL_ID,
            "layer_indices": VE.LAYER_INDICES,
        }, clean_path)
        print(f"Saved {clean_path} ({clean_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"Skipping existing {clean_path}", flush=True)

    # 2. GenImage train augmented view
    aug_path = CACHE_DIR / "genimage_train_aug.pt"
    if not args.skip_aug and (args.force or not aug_path.exists()):
        tr_idx = [i for i, r in enumerate(gen_records) if r["split"] in ("real_train", "fake_seen_train")]
        tr_records = [gen_records[i] for i in tr_idx]
        print(f"\nExtracting genimage_train_aug ({len(tr_records)} images)...", flush=True)
        feats_a, surp_a = extract_records(
            model, masks, tr_records, size, mean, std,
            mode="aug", batch_size=args.batch_size, num_workers=args.num_workers, label="train_aug", seed=SEED + 101,
        )
        torch.save({
            "feats": feats_a,
            "surprise": surp_a,
            "clean_indices": torch.tensor(tr_idx, dtype=torch.long),
            "labels": torch.tensor([r["label"] for r in tr_records], dtype=torch.long),
            "generators": [r["generator"] for r in tr_records],
            "splits": [r["split"] for r in tr_records],
        }, aug_path)
        print(f"Saved {aug_path} ({aug_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"Skipping aug ({'requested' if args.skip_aug else 'exists'})", flush=True)

    # 3. OOD clean
    ood_path = CACHE_DIR / "ood_clean.pt"
    if args.force or not ood_path.exists():
        ood_out: Dict[str, Any] = {"surprise_names": VE.SURPRISE_NAMES}
        for name, recs in ood_dict.items():
            if not recs:
                continue
            print(f"\nExtracting OOD {name} ({len(recs)} images)...", flush=True)
            f_o, s_o = extract_records(
                model, masks, recs, size, mean, std,
                mode="center", batch_size=min(args.batch_size, max(1, len(recs))),
                num_workers=0 if len(recs) < 32 else min(2, args.num_workers),
                label=f"ood_{name}",
            )
            ood_out[name] = {
                "feats": f_o,
                "surprise": s_o,
                "paths": [r["path"] for r in recs],
                "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                "names": [r.get("name", Path(r["path"]).name) for r in recs],
            }
        torch.save(ood_out, ood_path)
        print(f"Saved {ood_path} ({ood_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"Skipping existing {ood_path}", flush=True)

    # 4. Robustness stress tests
    rob_path = CACHE_DIR / "robust_test.pt"
    if args.force or not rob_path.exists():
        rng = random.Random(SEED)
        real_test = [r for r in gen_records if r["split"] == "real_test"]
        sdxl_test = [r for r in gen_records if r["generator"] == "SDXL"]
        dalle2_test = [r for r in gen_records if r["generator"] == "DALLE2"]
        subsets = {
            "real_test": rng.sample(real_test, min(400, len(real_test))),
            "SDXL": rng.sample(sdxl_test, min(400, len(sdxl_test))),
            "DALLE2": rng.sample(dalle2_test, min(400, len(dalle2_test))),
            "handwriting_99": ood_dict["handwriting_99"],
        }
        rob_out: Dict[str, Any] = {}
        for deg in ("jpeg75", "resize512_jpeg80"):
            rob_out[deg] = {}
            for sname, recs in subsets.items():
                print(f"\nExtracting robust {deg}/{sname} ({len(recs)} images)...", flush=True)
                f_r, s_r = extract_records(
                    model, masks, recs, size, mean, std,
                    mode=deg, batch_size=args.batch_size,
                    num_workers=min(2, args.num_workers),
                    label=f"{deg}_{sname}",
                )
                rob_out[deg][sname] = {
                    "feats": f_r,
                    "surprise": s_r,
                    "paths": [r["path"] for r in recs],
                    "labels": torch.tensor([r["label"] for r in recs], dtype=torch.long),
                }
        torch.save(rob_out, rob_path)
        print(f"Saved {rob_path} ({rob_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"Skipping existing {rob_path}", flush=True)

    print(f"\nAll feature caches ready in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
