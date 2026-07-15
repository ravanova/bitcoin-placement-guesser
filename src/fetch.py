"""Download ~6 months of Bitcoin block headers from mempool.space into data/blocks.csv.

Resumable: already-fetched heights are skipped on restart. The API returns
15 blocks per call (given height down to height-14), so a full 183-day pull
is ~1,800 requests.
"""

import csv
import sys
import time
from pathlib import Path

import requests

API = "https://mempool.space/api/v1/blocks/{height}"
DATA = Path(__file__).resolve().parent.parent / "data" / "blocks.csv"
DAYS = 183
FIELDS = [
    "height", "hash", "timestamp", "nonce", "version", "bits",
    "difficulty", "pool_slug", "pool_name", "tx_count",
]
THROTTLE_S = 0.15


def get_json(url, tries=5):
    for attempt in range(tries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code} for {url}, retrying", flush=True)
        except requests.RequestException as e:
            print(f"  {e}, retrying", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {url}")


def row_from_block(b):
    pool = (b.get("extras") or {}).get("pool") or {}
    return {
        "height": b["height"],
        "hash": b["id"],
        "timestamp": b["timestamp"],
        "nonce": b["nonce"],
        "version": b["version"],
        "bits": b["bits"],
        "difficulty": b["difficulty"],
        "pool_slug": pool.get("slug", "unknown"),
        "pool_name": pool.get("name", "unknown"),
        "tx_count": b["tx_count"],
    }


def main():
    tip = int(requests.get("https://mempool.space/api/blocks/tip/height", timeout=30).text)
    print(f"chain tip: {tip}", flush=True)

    cached = {}  # height -> timestamp
    if DATA.exists():
        with DATA.open() as f:
            cached = {int(r["height"]): int(r["timestamp"]) for r in csv.DictReader(f)}
        print(f"resuming: {len(cached)} blocks already cached", flush=True)

    tip_time = None
    cutoff = None
    new_file = not DATA.exists()
    with DATA.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()

        height = tip
        while True:
            batch_lo = max(0, height - 14)
            batch_heights = set(range(batch_lo, height + 1))

            if batch_heights <= cached.keys():
                # Fully cached batch: no request needed, but still honor the cutoff.
                if tip_time is None:
                    tip_time = max(cached.values())
                    cutoff = tip_time - DAYS * 86400
                if cached[batch_lo] < cutoff:
                    print(f"reached {DAYS}-day cutoff at height {batch_lo} (cached)", flush=True)
                    break
                height = batch_lo - 1
                continue

            blocks = get_json(API.format(height=height))
            for b in blocks:
                if tip_time is None:
                    tip_time = b["timestamp"]
                    cutoff = tip_time - DAYS * 86400
                if b["height"] not in cached:
                    w.writerow(row_from_block(b))
                    cached[b["height"]] = b["timestamp"]
            f.flush()

            oldest = blocks[-1]
            if oldest["height"] % 750 < 15:
                age_d = (tip_time - oldest["timestamp"]) / 86400
                print(f"  at height {oldest['height']}, {age_d:.1f} days back, "
                      f"{len(cached)} blocks cached", flush=True)
            if oldest["timestamp"] < cutoff:
                print(f"reached {DAYS}-day cutoff at height {oldest['height']}", flush=True)
                break
            height = oldest["height"] - 1
            time.sleep(THROTTLE_S)

    print(f"done: {len(cached)} blocks in {DATA}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
