"""Predict where the NEXT Bitcoin block's winning nonce is most likely to fall.

Uses the trained pool-mixture model with live pool shares from the last week
of blocks (mempool.space mining API), then prints the smallest set of nonce
ranges expected to contain the winner with the requested probability.
"""

import argparse
import json

import numpy as np
import requests

from common import PARAMS
from models import BIN_WIDTH, NBINS, bins_to_ranges, top_mass_region

POOLS_API = "https://mempool.space/api/v1/mining/pools/1w"


def live_pool_shares():
    data = requests.get(POOLS_API, timeout=30).json()
    return {p["slug"]: p["blockCount"] for p in data["pools"] if p["blockCount"] > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=0.5,
                    help="target probability mass for the predicted region (default 0.5)")
    args = ap.parse_args()

    params = json.loads(PARAMS.read_text())
    global_dist = np.array(params["dists"]["pool-mixture"])
    pool_dists = {slug: np.array(d) for slug, d in params["pool_dists"].items()}

    shares = live_pool_shares()
    total = sum(shares.values())
    print("live pool shares (last week):")
    for slug, n in sorted(shares.items(), key=lambda kv: -kv[1])[:8]:
        tag = "" if slug in pool_dists else "  (no model, using global)"
        print(f"  {slug:<22}{n / total:6.1%}{tag}")

    dist = np.zeros(NBINS)
    for slug, n in shares.items():
        dist += (n / total) * pool_dists.get(slug, global_dist)

    region, actual_mass = top_mass_region(dist, args.mass)
    ranges = bins_to_ranges(region)
    space_used = len(region) / NBINS

    print(f"\npredicted with ~{actual_mass:.0%} probability, the next block's nonce")
    print(f"falls in these ranges (only {space_used:.0%} of the 32-bit space, "
          f"{actual_mass / space_used:.2f}x better than chance):\n")
    print(f"  {'nonce range':<28}{'space':>7}{'prob':>8}{'edge':>7}")
    ranked = sorted(ranges, key=lambda r: -dist[r[0] // BIN_WIDTH])
    for start, end in ranked:
        bins = range(start // BIN_WIDTH, (end + 1) // BIN_WIDTH)
        p = float(dist[list(bins)].sum())
        frac = len(bins) / NBINS
        print(f"  0x{start:08X}-0x{end:08X}  {frac:>6.1%}{p:>8.1%}{p / frac:>6.2f}x")


if __name__ == "__main__":
    main()
