"""Fleet-change detector: flag weeks where a pool's mining signature drifts.

A pool's "signature" is (a) the shape of its nonce distribution (16 coarse
bins - where its fleet's firmware concentrates the scan) and (b) which BIP320
version bits its firmware rolls (a per-bit usage profile). Each pool-week is
tested against that pool's own trailing 4-week baseline:

  * nonce shape: chi-square two-sample test on the 2x16 contingency table
  * version bits: 2x2 test per rolled bit, Bonferroni-combined with the
    nonce test into one event p-value per pool-week

False discoveries across all pool-weeks are controlled with
Benjamini-Hochberg at 5%. Flagged events mean "this pool's fleet or firmware
measurably changed this week" - new hardware energized, firmware rollout, or
hashrate moving between operators behind one pool label.
"""

import argparse
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import REPORT, load_blocks

WEEK = 7 * 86400
WINDOW_WEEKS = 1  # overridden by --window-weeks; larger = more power, slower alarm
BASELINE_WINDOWS = 4
NONCE_BINS = 16
VERSION_BITS = range(13, 29)  # BIP320 rollable bits
MIN_WEEK_BLOCKS = 40
MIN_BASE_BLOCKS = 160
FDR = 0.05

SURFACE, INK, MUTED, GRID, OTHER = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
ACCENT, CRITICAL = "#2a78d6", "#d03b3b"
# Sequential blue ramp (light mode) from the reference palette, light -> dark.
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def week_index(df, window_weeks=1):
    """Non-overlapping windows counted back from the newest block."""
    return ((df["timestamp"].max() - df["timestamp"]) // (window_weeks * WEEK)).astype(int)


def nonce_counts(grp):
    bins = grp["nonce"].to_numpy().astype(np.uint64) >> np.uint64(32 - 4)
    return np.bincount(bins, minlength=NONCE_BINS)


def bit_counts(grp):
    v = grp["version"].to_numpy().astype(np.int64)
    return {b: int(((v >> b) & 1).sum()) for b in VERSION_BITS}


def safe_chi2_2xk(a, b):
    """Chi-square two-sample test on a 2xK table, dropping all-zero columns."""
    table = np.array([a, b])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return 1.0
    return stats.chi2_contingency(table)[1]


def test_pool_week(week_df, base_df):
    """Return (event_p, detail_string) comparing one window against baseline.

    Two signal families, Bonferroni-corrected within each and then across the
    pair, so the (sharp) version-bit channel doesn't drown the (blunt) nonce
    channel under a single big correction:
      nonce shape:  min(chi-square on 16 bins, KS on raw nonces) x 2
      version bits: min over 16 per-bit 2x2 tests x 16
    """
    p_chi = safe_chi2_2xk(nonce_counts(week_df), nonce_counts(base_df))
    p_ks = stats.ks_2samp(week_df["nonce"].to_numpy().astype(float),
                          base_df["nonce"].to_numpy().astype(float)).pvalue
    nonce_family = (min(1.0, 2 * min(p_chi, p_ks)), "nonce distribution shape")

    wn, bn = len(week_df), len(base_df)
    wbits, bbits = bit_counts(week_df), bit_counts(base_df)
    bit_tests = []
    for b in VERSION_BITS:
        table = np.array([[wbits[b], wn - wbits[b]], [bbits[b], bn - bbits[b]]])
        if table.sum(axis=0).min() == 0:
            continue
        p = stats.chi2_contingency(table)[1]
        bit_tests.append((p, f"version bit {b} usage {bbits[b] / bn:.0%} -> {wbits[b] / wn:.0%}"))
    if bit_tests:
        p_min, detail = min(bit_tests, key=lambda t: t[0])
        bits_family = (min(1.0, p_min * len(bit_tests)), detail)
    else:
        bits_family = (1.0, "")

    p_family, detail = min([nonce_family, bits_family], key=lambda t: t[0])
    return min(1.0, 2 * p_family), detail


def benjamini_hochberg(pvals):
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in list(enumerate(order, start=1))[::-1]:
        prev = min(prev, pvals[idx] * n / rank)
        q[idx] = prev
    return q


def run_detector(df, window_weeks=WINDOW_WEEKS):
    df = df.copy()
    df["week"] = week_index(df, window_weeks)
    n_weeks = df["week"].max() + 1

    events = []
    for slug, pool_df in df.groupby("pool_slug"):
        name = pool_df["pool_name"].iloc[0]
        by_week = dict(tuple(pool_df.groupby("week")))
        # window 0 is the newest; baselines need BASELINE_WINDOWS of older data
        for w in range(n_weeks - BASELINE_WINDOWS):
            week_df = by_week.get(w)
            if week_df is None or len(week_df) < MIN_WEEK_BLOCKS * window_weeks:
                continue
            base = [by_week[b] for b in range(w + 1, w + 1 + BASELINE_WINDOWS) if b in by_week]
            if not base or sum(len(b) for b in base) < MIN_BASE_BLOCKS * window_weeks:
                continue
            base_df = pd.concat(base)
            p, detail = test_pool_week(week_df, base_df)
            end_ts = df["timestamp"].max() - w * window_weeks * WEEK
            events.append({
                "pool": name, "slug": slug, "week": w,
                "week_ending": datetime.fromtimestamp(end_ts, tz=timezone.utc).date().isoformat(),
                "blocks": len(week_df), "p": p, "detail": detail,
            })

    q = benjamini_hochberg(np.array([e["p"] for e in events]))
    for e, qv in zip(events, q):
        e["q"] = float(qv)
        e["flagged"] = bool(qv < FDR)
    return events, n_weeks


def chart_heatmap(events, n_weeks):
    pools = sorted({e["slug"] for e in events})
    scores = np.full((len(pools), n_weeks), np.nan)
    names = {}
    for e in events:
        scores[pools.index(e["slug"]), e["week"]] = -np.log10(max(e["p"], 1e-10))
        names[e["slug"]] = e["pool"]

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", RAMP)
    cmap.set_bad(color="#f0efec")

    fig = plt.figure(figsize=(10, 0.42 * len(pools) + 2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_subplot()
    im = ax.imshow(scores, aspect="auto", cmap=cmap, vmin=0, vmax=6,
                   extent=(-0.5, n_weeks - 0.5, len(pools) - 0.5, -0.5))
    ax.invert_xaxis()  # newest window on the right
    for e in events:
        if e["flagged"]:
            ax.scatter(e["week"], pools.index(e["slug"]), marker="o", s=90,
                       facecolors="none", edgecolors=CRITICAL, linewidths=1.6)
    ax.set_yticks(range(len(pools)))
    ax.set_yticklabels([names[s] for s in pools], fontsize=8, color=INK)
    ax.set_xlabel("weeks before newest block", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Fleet-signature drift per pool-week vs its own trailing month  "
                 "(darker = stronger drift, ring = flagged at 5% FDR)",
                 fontsize=10.5, loc="left", color=INK)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    cbar.set_label("-log10 p", color=MUTED, fontsize=8)
    cbar.ax.tick_params(colors=MUTED, labelsize=7)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT / "drift_heatmap.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_top_event(df, events, window_weeks=WINDOW_WEEKS):
    flagged = [e for e in events if e["flagged"]]
    if not flagged:
        return
    top = min(flagged, key=lambda e: e["q"])
    df = df.copy()
    df["week"] = week_index(df, window_weeks)
    pool_df = df[df["pool_slug"] == top["slug"]]
    week_df = pool_df[pool_df["week"] == top["week"]]
    base_df = pool_df[(pool_df["week"] > top["week"]) &
                      (pool_df["week"] <= top["week"] + BASELINE_WINDOWS)]

    fig = plt.figure(figsize=(10, 3.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, sub, label, color in [
        (axes[0], base_df, f"baseline month ({len(base_df)} blocks)", OTHER),
        (axes[1], week_df, f"week ending {top['week_ending']} ({len(week_df)} blocks)", ACCENT),
    ]:
        counts = nonce_counts(sub) / len(sub)
        ax.bar(range(NONCE_BINS), counts, width=0.86, color=color, lw=0)
        ax.set_facecolor(SURFACE)
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        ax.set_xticks([0, 8, 15])
        ax.set_xticklabels(["0x0", "0x8…", "0xF…"], fontfamily="monospace", fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(OTHER)
    axes[0].set_ylabel("share of blocks", color=MUTED, fontsize=9)
    fig.suptitle(f"Strongest flagged event - {top['pool']}: {top['detail']}  (q={top['q']:.2g})",
                 fontsize=10.5, x=0.02, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(REPORT / "drift_top_event.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-weeks", type=int, default=1,
                    help="detection window size in weeks (larger = more power for "
                         "slow nonce-shape drift, slower alarm; default 1)")
    args = ap.parse_args()

    REPORT.mkdir(exist_ok=True)
    df = load_blocks()
    events, n_weeks = run_detector(df, args.window_weeks)
    flagged = sorted([e for e in events if e["flagged"]], key=lambda e: e["q"])

    unit = "week" if args.window_weeks == 1 else f"{args.window_weeks}-week window"
    print(f"tested {len(events)} pool-{unit}s across {len({e['slug'] for e in events})} pools; "
          f"{len(flagged)} flagged at {FDR:.0%} FDR\n")
    if flagged:
        print(f"{'pool':<18}{'ending':<14}{'blocks':>7}{'q':>10}  what drifted")
        for e in flagged:
            print(f"{e['pool']:<18}{e['week_ending']:<14}{e['blocks']:>7}{e['q']:>10.2g}  {e['detail']}")
    else:
        print(f"no pool-{unit} drifted beyond its own baseline noise")

    chart_heatmap(events, n_weeks)
    chart_top_event(df, events, args.window_weeks)
    (REPORT / "drift_events.json").write_text(json.dumps(events, indent=1))
    print(f"\nwrote {REPORT}/drift_heatmap.png, drift_top_event.png, drift_events.json")


if __name__ == "__main__":
    main()
