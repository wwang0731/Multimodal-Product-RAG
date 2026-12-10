"""
Phase 2 - Download product main images.

Reads:  data/phase1_outputs/products_clean.csv
Writes: data/phase2_outputs/images/{product_idx:05d}.jpg
        data/phase2_outputs/image_download_log.csv

Run from anywhere:  python scripts/download_images.py [--limit N] [--workers 24]

Features:
- Parallel downloads (ThreadPoolExecutor)
- Resume capability (skip files already on disk)
- Resize to max 512px long side, JPEG quality 90 (saves ~70% space, CLIP only needs 224)
- Robust error handling, retries with exponential backoff
- Progress logging
"""
import os
import sys
import time
import io
import argparse
import pandas as pd
import requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CLEAN_CSV = os.path.join(ROOT, "phase1_outputs", "products_clean.csv")
OUT_DIR = os.path.join(ROOT, "phase2_outputs")
IMG_DIR = os.path.join(OUT_DIR, "images")
LOG_CSV = os.path.join(OUT_DIR, "image_download_log.csv")

os.makedirs(IMG_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; final-project-multimodal-rag/0.1)",
}
MAX_SIDE = 512
JPEG_Q = 90
TIMEOUT = 15
MAX_RETRIES = 3


def download_one(idx: int, url: str) -> dict:
    """Return a dict {idx, url, status, path, bytes, error}."""
    out_path = os.path.join(IMG_DIR, f"{idx:05d}.jpg")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return {"product_idx": idx, "url": url, "status": "skip_exists",
                "path": out_path, "bytes": os.path.getsize(out_path), "error": ""}
    if not isinstance(url, str) or not url.startswith("http"):
        return {"product_idx": idx, "url": url, "status": "no_url",
                "path": "", "bytes": 0, "error": "no_url"}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code != 200:
                if attempt == MAX_RETRIES:
                    return {"product_idx": idx, "url": url, "status": f"http_{r.status_code}",
                            "path": "", "bytes": 0, "error": f"HTTP {r.status_code}"}
                time.sleep(0.5 * attempt)
                continue
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            w, h = img.size
            scale = MAX_SIDE / max(w, h) if max(w, h) > MAX_SIDE else 1.0
            if scale < 1.0:
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            img.save(out_path, "JPEG", quality=JPEG_Q, optimize=True)
            return {"product_idx": idx, "url": url, "status": "ok",
                    "path": out_path, "bytes": os.path.getsize(out_path), "error": ""}
        except Exception as e:
            if attempt == MAX_RETRIES:
                return {"product_idx": idx, "url": url, "status": "error",
                        "path": "", "bytes": 0, "error": str(e)[:200]}
            time.sleep(0.5 * attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Only download first N rows (0 = all)")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--progress-every", type=int, default=200)
    args = parser.parse_args()

    df = pd.read_csv(CLEAN_CSV)
    df = df[["product_idx", "main_image_url"]]
    if args.limit > 0:
        df = df.head(args.limit)
    print(f"Targets: {len(df)} rows  (workers={args.workers}, max_side={MAX_SIDE})")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, int(r.product_idx), r.main_image_url): r.product_idx
                for r in df.itertuples(index=False)}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % args.progress_every == 0 or i == len(df):
                ok = sum(1 for x in results if x["status"] == "ok")
                sk = sum(1 for x in results if x["status"] == "skip_exists")
                er = sum(1 for x in results if x["status"] not in ("ok", "skip_exists"))
                rate = i / (time.time() - t0)
                eta = (len(df) - i) / max(rate, 0.1)
                print(f"[{i}/{len(df)}] ok={ok} skip={sk} err={er}  "
                      f"rate={rate:.1f}/s eta={eta:.0f}s", flush=True)

    log = pd.DataFrame(results).sort_values("product_idx")
    log.to_csv(LOG_CSV, index=False)
    dt = time.time() - t0
    n_ok = (log["status"] == "ok").sum()
    n_sk = (log["status"] == "skip_exists").sum()
    n_err = len(log) - n_ok - n_sk
    print(f"\nDone in {dt:.1f}s. ok={n_ok}, skip={n_sk}, err={n_err}")
    print(f"Log → {LOG_CSV}")


if __name__ == "__main__":
    main()
