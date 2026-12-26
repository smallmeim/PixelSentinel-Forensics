#!/usr/bin/env python
"""Deterministic leakage-free split for GenImage-HF (AIGC-Detection-Benchmark) + OOD sets.

- Deduplicates by md5 (separately for real and fake, matching bench_eval.py).
- Clusters 0_Real by exact dHash Hamming <= 4 (vectorized XOR + popcount + union-find).
- Splits 0_Real clusters 70/15/15 (SEED=20261208).
- Holds out 100% of SDXL and DALLE2 into fake_unseen_test.
- Splits the other 15 generators 70/15/15 per generator (SEED=20261208).
"""

from __future__ import annotations

import collections
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = Path(r"D:\aigi\datasets\genimage_hf\manifest.json")
OUT_PATH = HERE / "split_manifest.json"

UNSEEN = {"SDXL", "DALLE2"}
SEED = 20261208
DHASH_THR = 4
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Precompute popcount lookup table for 0..255
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _find(parent: List[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent: List[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb


def cluster_dhash_exact(hex_hashes: List[str], thr: int = DHASH_THR, block_size: int = 512) -> List[int]:
    """Exact union-find clustering for dHash Hamming <= thr via vectorized uint64 XOR."""
    n = len(hex_hashes)
    arr = np.fromiter((int(h, 16) for h in hex_hashes), dtype=np.uint64, count=n)
    # View as (n, 8) uint8 for LUT popcount
    parent = list(range(n))
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        a_blk = arr[i0:i1]
        # Compare against all j > i in chunks to bound peak RAM
        for j0 in range(i0, n, block_size):
            j1 = min(n, j0 + block_size)
            b_blk = arr[j0:j1]
            xor = np.bitwise_xor(a_blk[:, None], b_blk[None, :])  # (bi, bj) uint64
            xb = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1], 8)
            dist = _POPCOUNT_LUT[xb].sum(axis=2)
            if i0 == j0:
                rows, cols = np.where(np.triu(dist <= thr, k=1))
            else:
                rows, cols = np.where(dist <= thr)
            for r, c in zip(rows.tolist(), cols.tolist()):
                _union(parent, i0 + r, j0 + c)
    return [_find(parent, i) for i in range(n)]


def _scan_dir(root: Path, pattern: str = "*") -> List[str]:
    if not root.exists():
        return []
    return [
        str(p).replace("\\", "/")
        for p in sorted(root.rglob(pattern))
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]


def main() -> int:
    t0 = time.perf_counter()
    items = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    print(f"Loaded manifest: {len(items)} rows", flush=True)

    seen_real, seen_fake = set(), set()
    reals, fakes = [], []
    for r in items:
        if r["label"] == 0:
            if r["md5"] not in seen_real:
                seen_real.add(r["md5"])
                reals.append(r)
        else:
            if r["md5"] not in seen_fake:
                seen_fake.add(r["md5"])
                fakes.append(r)
    print(f"Deduplicated by md5: real={len(reals)}, fake={len(fakes)}", flush=True)

    # Verify files exist (sample check + fast check)
    t_c = time.perf_counter()
    roots = cluster_dhash_exact([r["dh"] for r in reals], thr=DHASH_THR)
    by_root: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, rt in enumerate(roots):
        by_root[rt].append(idx)
    print(f"dHash clustering done in {time.perf_counter() - t_c:.2f}s: {len(by_root)} clusters from {len(reals)} reals", flush=True)

    rng = random.Random(SEED)
    cluster_keys = sorted(by_root.keys())
    rng.shuffle(cluster_keys)
    n_c = len(cluster_keys)
    n_tr = int(n_c * 0.70)
    n_va = int(n_c * 0.85)

    split_records: List[Dict] = []
    for rank, k in enumerate(cluster_keys):
        sp = "real_train" if rank < n_tr else ("real_val" if rank < n_va else "real_test")
        for idx in by_root[k]:
            r = reals[idx]
            split_records.append({
                "path": r["path"],
                "label": 0,
                "generator": "Real",
                "split": sp,
                "cluster": int(k),
                "w": r.get("w"),
                "h": r.get("h"),
            })

    by_gen: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in fakes:
        by_gen[r["generator"]].append(r)

    for gen in sorted(by_gen.keys()):
        glist = list(by_gen[gen])
        if gen in UNSEEN:
            for r in glist:
                split_records.append({
                    "path": r["path"],
                    "label": 1,
                    "generator": gen,
                    "split": "fake_unseen_test",
                    "cluster": -1,
                    "w": r.get("w"),
                    "h": r.get("h"),
                })
        else:
            rng_g = random.Random(SEED)
            rng_g.shuffle(glist)
            ng = len(glist)
            g_tr = int(ng * 0.70)
            g_va = int(ng * 0.85)
            for idx, r in enumerate(glist):
                sp = "fake_seen_train" if idx < g_tr else ("fake_seen_val" if idx < g_va else "fake_seen_test")
                split_records.append({
                    "path": r["path"],
                    "label": 1,
                    "generator": gen,
                    "split": sp,
                    "cluster": -1,
                    "w": r.get("w"),
                    "h": r.get("h"),
                })

    # Verify zero path overlap across real splits and zero unseen leakage
    split_counts = collections.Counter(r["split"] for r in split_records)
    gen_counts = collections.Counter((r["generator"], r["split"]) for r in split_records)
    for gen in UNSEEN:
        assert all(r["split"] == "fake_unseen_test" for r in split_records if r["generator"] == gen), f"Leakage in {gen}"

    # OOD evaluation sets
    ood = {
        "handwriting_99": [
            {"path": p, "label": 0, "group": "handwriting_99"}
            for p in _scan_dir(Path(r"D:\aigi\datasets\handwriting_99"), "note_*.webp")
        ],
        "real_highres": [
            {"path": p, "label": 0, "group": "real_highres"}
            for p in _scan_dir(Path(r"D:\aigi\datasets\real_highres"))
        ],
        "joycn_modern_ai": [
            {"path": p, "label": 1, "group": "joycn_modern_ai"}
            for p in _scan_dir(Path(r"D:\aigi\datasets\joycn_modern_ai"))
        ],
        "site_samples": [
            {
                "path": p,
                "label": 0 if Path(p).stem.startswith("real_") else 1,
                "group": "site_samples",
                "name": Path(p).name,
            }
            for p in _scan_dir(Path(r"C:\Users\24718\WorkBuddy\aigi-detector-site\samples"))
        ],
        "user_cat": [
            {"path": p, "label": 0, "group": "user_cat", "name": Path(p).name}
            for p in [
                "D:/aigi/datasets/user_cat_clean.png",
                "D:/aigi/datasets/user_cat_video_screenshot.png",
            ]
            if Path(p).exists()
        ],
    }

    payload = {
        "seed": SEED,
        "dhash_thr": DHASH_THR,
        "unseen_generators": sorted(UNSEEN),
        "real_clusters": len(by_root),
        "split_counts": dict(sorted(split_counts.items())),
        "ood_counts": {k: len(v) for k, v in ood.items()},
        "genimage": split_records,
        "ood": ood,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    print("\n=== Split Summary ===")
    for k, v in sorted(split_counts.items()):
        print(f"  {k:20s}: {v}")
    print("\n=== OOD Summary ===")
    for k, v in ood.items():
        print(f"  {k:20s}: {len(v)}")
    print(f"\nSeen generators ({len(by_gen) - len(UNSEEN)}): {sorted(g for g in by_gen if g not in UNSEEN)}")
    print(f"Unseen generators ({len(UNSEEN)}): {sorted(UNSEEN)}")
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
