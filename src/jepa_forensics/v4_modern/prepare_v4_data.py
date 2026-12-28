#!/usr/bin/env python
"""Download, curate, deduplicate, and split v4 modern 2026 datasets (zero leakage).

Sources:
  - GPTImage25: Isaacwang/blip3o-60k-gpt-image-2.5 (Oct/Nov 2026 OpenAI gpt-image-2.5-sunburst, xhigh)
  - QwenImage:  D:/aigi/datasets/dailybench/Qwen-Image_train/1_fake/ (already downloaded)
  - OpenImages_HR: vikhyatk/openimages-bbox (pre-2020 real high-res camera photos, min side >= 640)
  - DailyBench_Real512: D:/aigi/datasets/dailybench/Qwen-Image_train/0_real/ (already downloaded)
  - Blind 2026 test sets: DailyBench/FakeBench/{GPT-Image2.zip, NanoBanana2.zip}

Outputs:
  - D:/aigi/datasets/v4_modern/{gpt_image_25, openimages_hr}/
  - D:/aigi/datasets/gpt_image_25_review/1_fake_gpt25_sample_100/ (flat review folder)
  - D:/aigi/datasets/dailybench/FakeBench/{GPT-Image2, NanoBanana2}/
  - v4_modern/split_manifest_v4.json
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import random
import shutil
import statistics
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

SEED = 20261228
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CHUNK_SIZE = 16 * 1024 * 1024
WORKERS = 4
MAX_RETRIES = 12

HERE = Path(__file__).resolve().parent
OLD_SPLIT_PATH = HERE.parent / "split_manifest.json"
OUT_MANIFEST = HERE / "split_manifest_v4.json"

V4_ROOT = Path(r"D:\aigi\datasets\v4_modern")
RAW_GI25 = V4_ROOT / "raw" / "gpt_image_25"
RAW_OI = V4_ROOT / "raw" / "openimages"
RAW_DB = Path(r"D:\aigi\datasets\dailybench\raw")
OUT_GI25 = V4_ROOT / "gpt_image_25"
OUT_OI = V4_ROOT / "openimages_hr"
REVIEW_GI25 = Path(r"D:\aigi\datasets\gpt_image_25_review\1_fake_gpt25_sample_100")

DB_ROOT = Path(r"D:\aigi\datasets\dailybench")
DB_QWEN_FAKE = DB_ROOT / "Qwen-Image_train" / "1_fake"
DB_QWEN_REAL = DB_ROOT / "Qwen-Image_train" / "0_real"
DB_FAKEBENCH = DB_ROOT / "FakeBench"

GI25_REPO = "Isaacwang/blip3o-60k-gpt-image-2.5"
GI25_SHARDS = [
    "zimg-datamix-ft2i-20261004/data/gi25_v1/holdout/gi25-holdout-000000.tar",
    "zimg-datamix-ft2i-20261004/data/gi25_v1/holdout/gi25-holdout-000001.tar",
    "gi25-blip3o-60k-20261023/dataset/object_1.tar",
    "gi25-blip3o-60k-20261023/dataset/occupation_1.tar",
]
GI25_FALLBACK = "zimg-datamix-ft2i-20261004/data/gi25_v1/holdout/gi25-holdout-000002.tar"

OI_REPO = "vikhyatk/openimages-bbox"
OI_SHARDS = [
    "data/test-00000-of-00071.parquet",
    "data/test-00001-of-00071.parquet",
    "data/test-00002-of-00071.parquet",
]
OI_FALLBACK = "data/test-00003-of-00071.parquet"

DB_BLIND_ZIPS = [
    ("GPT-Image2", "FakeBench/GPT-Image2.zip"),
    ("NanoBanana2", "FakeBench/NanoBanana2.zip"),
]

# Precomputed popcount lookup for fast 64-bit Hamming distance
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _hf_urls(repo: str, rel: str) -> List[Tuple[str, str]]:
    return [
        ("hf-mirror", f"https://hf-mirror.com/datasets/{repo}/resolve/main/{rel}"),
        ("huggingface", f"https://huggingface.co/datasets/{repo}/resolve/main/{rel}"),
    ]


def _db_urls(rel: str) -> List[Tuple[str, str]]:
    return [
        ("modelscope", f"https://modelscope.cn/datasets/WhiteJiang/DailyBench/resolve/master/{rel}"),
        ("hf-mirror", f"https://hf-mirror.com/datasets/WhiteJiangzz/DailyBench/resolve/main/{rel}"),
    ]


def _head_size(urls: List[Tuple[str, str]], label: str) -> Tuple[int, int]:
    last_err = None
    for attempt in range(5):
        op = _opener()
        for idx, (name, url) in enumerate(urls):
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
                with op.open(req, timeout=25) as r:
                    sz = int(r.headers.get("Content-Length", 0))
                if sz > 1024 * 1024:
                    print(f"HEAD OK [{label}] via {name}: {sz/1048576:.2f} MB", flush=True)
                    return idx, sz
            except Exception as e:
                last_err = e
                print(f"HEAD FAIL [{label}] attempt {attempt+1}/5 via {name}: {e}", flush=True)
        time.sleep(min(15.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"HEAD failed for {label}: {last_err}")


def _download_chunk(urls: List[Tuple[str, str]], chunk_dir: Path, idx: int, start: int, end: int, prefer_idx: int) -> Tuple[int, int, str]:
    expected = end - start + 1
    cpath = chunk_dir / f"chunk_{idx:04d}.bin"
    if cpath.exists() and cpath.stat().st_size == expected:
        return idx, expected, "cached"
    tmp_path = chunk_dir / f"chunk_{idx:04d}.tmp"
    last_err = None
    for attempt in range(MAX_RETRIES):
        # Strongly prefer the working mirror (index prefer_idx); only probe fallback every 4th retry
        src_idx = prefer_idx if (attempt % 4 != 3) else ((prefer_idx + 1) % len(urls))
        src_name, url = urls[src_idx]
        try:
            op = _opener()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"})
            with op.open(req, timeout=50) as r:
                status = getattr(r, "status", 200)
                if status not in (200, 206):
                    raise RuntimeError(f"HTTP {status}")
                buf = r.read()
                if status == 200 and len(buf) > expected:
                    buf = buf[start : end + 1]
                if len(buf) != expected:
                    raise RuntimeError(f"Short read {len(buf)} != {expected}")
                tmp_path.write_bytes(buf)
                tmp_path.replace(cpath)
                return idx, expected, src_name
        except Exception as e:
            last_err = e
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Chunk {idx:04d} failed after {MAX_RETRIES} retries: {last_err}")


def download_file_parallel(urls: List[Tuple[str, str]], dst: Path, label: str) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    prefer_idx, total_size = _head_size(urls, label)
    if dst.exists() and dst.stat().st_size == total_size:
        print(f"SKIP complete [{label}]: {dst} ({total_size/1048576:.2f} MB)", flush=True)
        return dst

    chunk_dir = dst.parent / f".chunks_{dst.name}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    pos, i = 0, 0
    while pos < total_size:
        end = min(total_size - 1, pos + CHUNK_SIZE - 1)
        ranges.append((i, pos, end))
        pos = end + 1
        i += 1

    print(f"Downloading [{label}] ({len(ranges)} chunks, {total_size/1048576:.2f} MB) -> {dst.name}", flush=True)
    t0 = time.perf_counter()
    done_b = 0
    dl_b = 0
    cnt = 0
    srcs: Counter = Counter()
    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(_download_chunk, urls, chunk_dir, ci, s, e, prefer_idx) for ci, s, e in ranges]
        for fut in concurrent.futures.as_completed(futs):
            _, nb, src = fut.result()
            with lock:
                cnt += 1
                done_b += nb
                if src != "cached":
                    dl_b += nb
                srcs[src] += 1
                if cnt == len(ranges) or cnt % 10 == 0:
                    dt = max(time.perf_counter() - t0, 1e-3)
                    print(f"  [{label}] {cnt}/{len(ranges)} ({100*done_b/total_size:5.1f}%) | {dl_b/1048576/dt:5.2f} MB/s | {dict(srcs)}", flush=True)

    tmp_dst = dst.with_suffix(dst.suffix + ".assembling")
    with open(tmp_dst, "wb") as out_f:
        for ci, _, _ in ranges:
            with open(chunk_dir / f"chunk_{ci:04d}.bin", "rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
    if tmp_dst.stat().st_size != total_size:
        raise RuntimeError(f"Size mismatch for {dst}: {tmp_dst.stat().st_size} != {total_size}")
    tmp_dst.replace(dst)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    print(f"DONE [{label}] {total_size/1048576:.2f} MB in {time.perf_counter()-t0:.1f}s", flush=True)
    return dst


def _detect_ext(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def _verify_image_bytes(raw: bytes) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
        if w < 64 or h < 64:
            return None
        return w, h
    except Exception:
        return None


def extract_gpt_image_25(target_total: int = 3500) -> List[Path]:
    OUT_GI25.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in OUT_GI25.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if len(existing) >= target_total:
        print(f"SKIP GPTImage25 extraction: already have {len(existing)} images in {OUT_GI25}", flush=True)
        return existing[:target_total]

    tar_paths = []
    for rel in GI25_SHARDS:
        tar_paths.append(download_file_parallel(_hf_urls(GI25_REPO, rel), RAW_GI25 / Path(rel).name, f"GI25/{Path(rel).name}"))

    def _scan_tar_names(tp: Path) -> List[str]:
        names = []
        with tarfile.open(tp, "r:*") as tf:
            for m in tf.getmembers():
                if m.isfile() and Path(m.name).suffix.lower() in IMG_EXTS:
                    names.append(m.name)
        return names

    shard_members = [(tp, _scan_tar_names(tp)) for tp in tar_paths]
    total_avail = sum(len(ns) for _, ns in shard_members)
    print(f"GPTImage25 tar scan: {[(tp.name, len(ns)) for tp, ns in shard_members]} (total={total_avail})", flush=True)
    if total_avail < target_total:
        fb = download_file_parallel(_hf_urls(GI25_REPO, GI25_FALLBACK), RAW_GI25 / Path(GI25_FALLBACK).name, f"GI25/{Path(GI25_FALLBACK).name}")
        shard_members.append((fb, _scan_tar_names(fb)))
        total_avail = sum(len(ns) for _, ns in shard_members)
        print(f"GPTImage25 after fallback: total_avail={total_avail}", flush=True)

    # Evenly allocate quota across shards (scenes + objects + occupations)
    rng = random.Random(SEED)
    quotas: List[int] = []
    per = max(1, target_total // len(shard_members))
    rem = target_total - per * len(shard_members)
    for idx, (_, ns) in enumerate(shard_members):
        quotas.append(min(len(ns), per + (1 if idx < rem else 0)))
    # Redistribute surplus
    shortfall = target_total - sum(quotas)
    if shortfall > 0:
        for idx, (_, ns) in enumerate(shard_members):
            extra = min(shortfall, len(ns) - quotas[idx])
            quotas[idx] += extra
            shortfall -= extra

    # Clear partial old output if redoing
    for p in existing:
        p.unlink()

    saved: List[Path] = []
    for sidx, ((tp, ns), q) in enumerate(zip(shard_members, quotas)):
        ns_copy = list(ns)
        rng.shuffle(ns_copy)
        chosen = set(ns_copy[: int(q * 1.15) + 20])
        got = 0
        stem_tag = tp.stem.replace("gi25-", "")
        with tarfile.open(tp, "r:*") as tf:
            for m in tf.getmembers():
                if got >= q:
                    break
                if m.name not in chosen:
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read()
                wh = _verify_image_bytes(raw)
                if wh is None:
                    continue
                ext = _detect_ext(raw)
                out_p = OUT_GI25 / f"gi25_{stem_tag}_{got:04d}{ext}"
                out_p.write_bytes(raw)
                saved.append(out_p)
                got += 1
        print(f"  Extracted {got}/{q} valid GPTImage25 images from {tp.name}", flush=True)

    # Build flat review folder (100 random images)
    if REVIEW_GI25.exists():
        shutil.rmtree(REVIEW_GI25)
    REVIEW_GI25.mkdir(parents=True, exist_ok=True)
    for idx, p in enumerate(rng.sample(saved, min(100, len(saved))), start=1):
        shutil.copy2(p, REVIEW_GI25 / f"gpt25_{idx:03d}_{p.name}")
    print(f"GPTImage25 review folder ready: {REVIEW_GI25} ({min(100, len(saved))} files)", flush=True)
    return saved


def _extract_raw_bytes_from_cell(val: Any) -> Optional[bytes]:
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    if isinstance(val, dict):
        b = val.get("bytes")
        if isinstance(b, (bytes, bytearray, memoryview)):
            return bytes(b)
    return None


def _find_image_col(schema: pa.Schema) -> str:
    for field in schema:
        if field.name.lower() == "image":
            return field.name
    for field in schema:
        t = field.type
        if pa.types.is_binary(t) or pa.types.is_large_binary(t):
            return field.name
        if pa.types.is_struct(t) and any(sf.name == "bytes" for sf in t):
            return field.name
    raise RuntimeError(f"No image column found in schema: {schema}")


def extract_openimages_hr(target_total: int = 5500, min_short: int = 640) -> List[Path]:
    OUT_OI.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in OUT_OI.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if len(existing) >= 5000:
        print(f"SKIP OpenImages_HR extraction: already have {len(existing)} images in {OUT_OI}", flush=True)
        return existing[:target_total]

    for p in existing:
        p.unlink()

    pq_list = list(OI_SHARDS)
    saved: List[Path] = []
    idx_out = 0

    def _consume_parquet(pq_path: Path) -> int:
        nonlocal idx_out
        pf = pq.ParquetFile(pq_path)
        col = _find_image_col(pf.schema_arrow)
        got = 0
        for batch in pf.iter_batches(batch_size=128, columns=[col]):
            for val in batch.column(0).to_pylist():
                if len(saved) >= target_total:
                    return got
                raw = _extract_raw_bytes_from_cell(val)
                if raw is None or len(raw) < 4096:
                    continue
                wh = _verify_image_bytes(raw)
                if wh is None or min(wh) < min_short:
                    continue
                ext = _detect_ext(raw)
                out_p = OUT_OI / f"oi_{idx_out:05d}{ext}"
                out_p.write_bytes(raw)
                saved.append(out_p)
                idx_out += 1
                got += 1
        return got

    for rel in pq_list:
        if len(saved) >= target_total:
            break
        pp = download_file_parallel(_hf_urls(OI_REPO, rel), RAW_OI / Path(rel).name, f"OI/{Path(rel).name}")
        got = _consume_parquet(pp)
        print(f"  Extracted {got} OpenImages_HR (>={min_short}px) from {pp.name} (total={len(saved)})", flush=True)

    if len(saved) < 5000:
        pp = download_file_parallel(_hf_urls(OI_REPO, OI_FALLBACK), RAW_OI / Path(OI_FALLBACK).name, f"OI/{Path(OI_FALLBACK).name}")
        got = _consume_parquet(pp)
        print(f"  Extracted {got} OpenImages_HR from fallback {pp.name} (total={len(saved)})", flush=True)

    return saved


def download_dailybench_blind() -> Dict[str, List[Path]]:
    DB_FAKEBENCH.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[Path]] = {}
    for gname, rel in DB_BLIND_ZIPS:
        zpath = download_file_parallel(_db_urls(rel), RAW_DB / Path(rel).name, f"DB_Blind/{gname}")
        target_dir = DB_FAKEBENCH / gname
        imgs = sorted(p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS) if target_dir.exists() else []
        if len(imgs) < 100:
            print(f"Extracting {zpath.name} -> {DB_FAKEBENCH}", flush=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(DB_FAKEBENCH)
            imgs = sorted(p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        print(f"Blind set {gname}: {len(imgs)} images in {target_dir}", flush=True)
        out[gname] = imgs
    return out


def compute_md5_dhash(path: Path) -> Optional[Tuple[str, int, int, int]]:
    try:
        raw = path.read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            g = im.convert("L").resize((9, 8), Image.BILINEAR)
            arr = np.asarray(g, dtype=np.int16)
        bits = (arr[:, 1:] > arr[:, :-1]).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        return md5, val, w, h
    except Exception:
        return None


def _hash_stats(paths: List[Path], label: str) -> Dict[str, Any]:
    rng = random.Random(SEED)
    samp = rng.sample(paths, min(200, len(paths)))
    ws, hs, kbs = [], [], []
    for p in samp:
        try:
            kbs.append(p.stat().st_size / 1024.0)
            with Image.open(p) as im:
                w, h = im.size
            ws.append(w)
            hs.append(h)
        except Exception:
            pass
    return {
        "count": len(paths),
        "width_min_med_max": [min(ws), int(statistics.median(ws)), max(ws)] if ws else [],
        "height_min_med_max": [min(hs), int(statistics.median(hs)), max(hs)] if hs else [],
        "mean_kb": round(statistics.mean(kbs), 1) if kbs else 0.0,
    }


def _min_hamming_to_array(h: int, arr_u64: np.ndarray) -> int:
    if arr_u64.size == 0:
        return 64
    xor = np.bitwise_xor(arr_u64, np.uint64(h))
    xb = xor.view(np.uint8).reshape(-1, 8)
    dist = _POP8[xb].sum(axis=1)
    return int(dist.min())


def _cluster_by_dhash(hashes: List[int], thr: int = 4) -> List[int]:
    """Union-Find clustering on 64-bit dHash using 5-band LSH (exact for Hamming <= 4)."""
    n = len(hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 5 bands covering all 64 bits: Hamming <= 4 guarantees at least one band matches identically
    shifts = [(0, 0x1FFF), (13, 0x1FFF), (26, 0x1FFF), (39, 0x1FFF), (52, 0xFFF)]
    buckets: List[Dict[int, List[int]]] = [defaultdict(list) for _ in shifts]
    for i, h in enumerate(hashes):
        seen_cands: Set[int] = set()
        for bi, (sh, mask) in enumerate(shifts):
            key = (h >> sh) & mask
            for j in buckets[bi].get(key, ()):
                seen_cands.add(j)
            buckets[bi][key].append(i)
        for j in seen_cands:
            if (h ^ hashes[j]).bit_count() <= thr:
                union(i, j)

    roots = {}
    out = []
    nxt = 0
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = nxt
            nxt += 1
        out.append(roots[r])
    return out


def main() -> int:
    t0 = time.perf_counter()
    gi25_all = extract_gpt_image_25(target_total=3500)
    oi_all = extract_openimages_hr(target_total=5500, min_short=640)
    blind_map = download_dailybench_blind()

    rng = random.Random(SEED)
    qwen_pool_all = sorted(p for p in DB_QWEN_FAKE.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    db_real_all = sorted(p for p in DB_QWEN_REAL.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    qwen_pick = rng.sample(qwen_pool_all, min(3500, len(qwen_pool_all)))
    dbreal_pick = rng.sample(db_real_all, min(1500, len(db_real_all)))

    # Compute protected hashes (ALL existing test/OOD + new 2026 blind sets)
    old_sp = json.loads(OLD_SPLIT_PATH.read_text(encoding="utf-8"))
    protected_paths: List[Path] = []
    for r in old_sp["genimage"]:
        if r["split"] in ("real_test", "fake_unseen_test"):
            protected_paths.append(Path(r["path"]))
    for k, rows in old_sp["ood"].items():
        for r in rows:
            protected_paths.append(Path(r["path"]))
    for gname, ps in blind_map.items():
        protected_paths.extend(ps)

    print(f"Hashing {len(protected_paths)} protected test/OOD/blind images for zero-leakage filter...", flush=True)
    prot_md5: Set[str] = set()
    prot_dh: List[int] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(compute_md5_dhash, protected_paths):
            if res is not None:
                prot_md5.add(res[0])
                prot_dh.append(res[1])
    prot_dh_arr = np.array(prot_dh, dtype=np.uint64)
    print(f"Protected index built: {len(prot_md5)} md5, {len(prot_dh_arr)} dHash", flush=True)

    # Deduplicate candidate pools against protected set and within pool
    pools = [
        ("QwenImage", 1, "DailyBench_QwenImage_train", qwen_pick),
        ("GPTImage25", 1, "Isaacwang_blip3o_gpt_image_2.5", gi25_all),
        ("OpenImages_HR", 0, "OpenImages_bbox_test_HR", oi_all),
        ("DailyBench_Real512", 0, "DailyBench_0_real", dbreal_pick),
    ]

    v4_new: List[Dict[str, Any]] = []
    audit: Dict[str, Any] = {}
    global_seen_md5: Set[str] = set(prot_md5)

    for gname, label, source, paths in pools:
        print(f"Hashing & deduplicating pool {gname} ({len(paths)} imgs)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(compute_md5_dhash, paths))
        kept = []
        drops_corrupt, drops_md5, drops_dhash = 0, 0, 0
        for p, res in zip(paths, results):
            if res is None:
                drops_corrupt += 1
                continue
            md5, dh, w, h = res
            if md5 in global_seen_md5:
                drops_md5 += 1
                continue
            if _min_hamming_to_array(dh, prot_dh_arr) <= 4:
                drops_dhash += 1
                continue
            global_seen_md5.add(md5)
            kept.append((p, dh, w, h))

        hashes = [x[1] for x in kept]
        clusters = _cluster_by_dhash(hashes, thr=4)
        uniq_c = sorted(set(clusters))
        rng_c = random.Random(SEED + label * 101 + len(gname))
        rng_c.shuffle(uniq_c)
        n_c = len(uniq_c)
        n_tr = int(round(0.70 * n_c))
        n_va = int(round(0.15 * n_c))
        c_to_split = {}
        for ci, c in enumerate(uniq_c):
            if ci < n_tr:
                c_to_split[c] = "train"
            elif ci < n_tr + n_va:
                c_to_split[c] = "val"
            else:
                c_to_split[c] = "test"

        prefix = "real" if label == 0 else "fake_seen"
        sp_cnt: Counter = Counter()
        for (p, dh, w, h), c in zip(kept, clusters):
            sp_name = f"{prefix}_{c_to_split[c]}"
            sp_cnt[sp_name] += 1
            v4_new.append({
                "path": str(p).replace("\\", "/"),
                "label": label,
                "generator": gname,
                "split": sp_name,
                "source": source,
                "cluster": int(c),
                "w": w,
                "h": h,
            })

        st = _hash_stats([x[0] for x in kept], gname)
        st.update({
            "dropped_corrupt": drops_corrupt,
            "dropped_md5_leak_or_dup": drops_md5,
            "dropped_dhash_leak": drops_dhash,
            "clusters": n_c,
            "splits": dict(sp_cnt),
        })
        audit[gname] = st
        print(f"  {gname}: kept={len(kept)} (drop corrupt={drops_corrupt}, md5={drops_md5}, dhash={drops_dhash}), "
              f"clusters={n_c}, splits={dict(sp_cnt)}, w={st['width_min_med_max']}, h={st['height_min_med_max']}, mean_kb={st['mean_kb']}", flush=True)

    v4_blind: Dict[str, List[Dict[str, Any]]] = {}
    for gname, ps in blind_map.items():
        rows = []
        for p in ps:
            with Image.open(p) as im:
                w, h = im.size
            rows.append({
                "path": str(p).replace("\\", "/"),
                "label": 1,
                "generator": gname,
                "split": "blind_2026",
                "source": f"DailyBench_FakeBench_{gname}",
                "w": w,
                "h": h,
            })
        v4_blind[gname] = rows
        st = _hash_stats(ps, gname)
        audit[f"BLIND_{gname}"] = st
        print(f"  BLIND_{gname}: count={len(rows)}, w={st['width_min_med_max']}, h={st['height_min_med_max']}, mean_kb={st['mean_kb']}", flush=True)

    # Final leakage assert: zero md5 overlap between v4_new train/val and v4_blind / test
    train_val_paths = [Path(r["path"]) for r in v4_new if r["split"].endswith(("_train", "_val"))]
    tv_md5s = set()
    for p in train_val_paths:
        tv_md5s.add(hashlib.md5(p.read_bytes()).hexdigest())
    overlap = tv_md5s & prot_md5
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping md5!"
    print(f"ZERO-LEAKAGE CHECK PASSED: 0 overlapping md5 between {len(train_val_paths)} train/val and {len(prot_md5)} protected images.", flush=True)

    manifest = {
        "seed": SEED,
        "dhash_thr": 4,
        "v4_new": v4_new,
        "v4_blind": v4_blind,
        "audit": audit,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_MANIFEST} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
