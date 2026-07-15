"""Evaluate all models on the held-out test week and render report charts.

Metrics:
  * mean log2-likelihood lift vs uniform (bits/block; > 0 means real signal)
  * coverage: how often the actual nonce lands in the model's top-X% mass
    region, compared with the region's actual probability mass (the fair
    uniform baseline).

The pool-mixture model is evaluated causally: for each test block the pool
shares are estimated from the trailing POOL_SHARE_WINDOW blocks strictly
before it.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import PARAMS, REPORT, load_blocks, split
from models import (NBINS, PoolMixtureModel, nonce_bin, rolling_pool_shares,
                    top_mass_region)

MASS_LEVELS = [0.05, 0.10, 0.20, 0.50]

# Reference palette (light mode): categorical slots 1-6, chrome inks.
SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834"]
SURFACE, INK, MUTED, GRID, OTHER = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(OTHER)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def new_fig(w, h):
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig


def evaluate_models(df, train, test, params):
    mixture = PoolMixtureModel()
    mixture.fit(train)

    slugs = df["pool_slug"].tolist()
    test_start_idx = len(df) - len(test)
    shares_per_block = rolling_pool_shares(slugs, test_start_idx, len(test),
                                           PoolMixtureModel.share_window)

    test_bins = nonce_bin(test["nonce"].to_numpy())
    static_dists = {name: np.array(d) for name, d in params["dists"].items()
                    if name != "pool-mixture"}

    results = {}
    for name, dist in static_dists.items():
        lifts = np.log2(dist[test_bins] * NBINS)
        cov = {}
        for mass in MASS_LEVELS:
            region, actual_mass = top_mass_region(dist, mass)
            hits = np.mean([b in region for b in test_bins])
            cov[mass] = {"hit_rate": float(hits), "region_mass": actual_mass}
        results[name] = {"lift_bits": float(lifts.mean()), "coverage": cov}

    # Pool mixture: the predicted distribution changes per block.
    lifts, cov_hits, cov_mass = [], {m: 0 for m in MASS_LEVELS}, {m: 0.0 for m in MASS_LEVELS}
    for i, b in enumerate(test_bins):
        dist = mixture.predict_dist(shares_per_block[i])
        lifts.append(np.log2(dist[b] * NBINS))
        for mass in MASS_LEVELS:
            region, actual_mass = top_mass_region(dist, mass)
            cov_hits[mass] += int(b) in region
            cov_mass[mass] += actual_mass
    results["pool-mixture"] = {
        "lift_bits": float(np.mean(lifts)),
        "coverage": {m: {"hit_rate": cov_hits[m] / len(test_bins),
                         "region_mass": cov_mass[m] / len(test_bins)}
                     for m in MASS_LEVELS},
    }
    return results


def hash_position_test(df):
    """Where the winning hash fell within the valid range [0, target).

    Theory says this must be uniform regardless of any nonce structure.
    """
    bits = df["bits"].astype(int)
    exp = bits // (1 << 24)
    mant = bits % (1 << 24)
    positions = np.array([
        int(h, 16) / (m << (8 * (e - 3)))
        for h, m, e in zip(df["hash"], mant, exp)
    ])
    ks, pvalue = stats.kstest(positions, "uniform")
    return {"ks_stat": float(ks), "pvalue": float(pvalue)}


def chart_striations(df, top_pools):
    fig = new_fig(11, 5.5)
    ax, axh = fig.subplots(1, 2, sharey=True, width_ratios=(4, 1))
    for slug, color in [(None, OTHER)] + list(zip(top_pools[:4], SERIES)):
        sub = df[~df["pool_slug"].isin(top_pools[:4])] if slug is None \
            else df[df["pool_slug"] == slug]
        label = "Other pools" if slug is None else sub["pool_name"].iloc[0]
        ax.scatter(sub["height"], sub["nonce"], s=1.4, alpha=0.55, lw=0,
                   color=color, label=label, rasterized=True)
    style_axes(ax)
    ax.grid(False)
    ax.set_ylim(0, 2**32)
    ax.set_yticks([i * 2**30 for i in range(5)])
    ax.set_yticklabels([f"0x{i * 2**30:08X}" for i in range(5)], fontfamily="monospace")
    ax.set_xlabel("block height")
    ax.set_ylabel("winning nonce")
    ax.set_title("Where winning nonces land in the 32-bit search space (6 months of blocks)",
                 fontsize=11, loc="left")
    leg = ax.legend(markerscale=7, frameon=False, fontsize=8, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK)

    # Marginal density: the departures from uniform are easier to see summed.
    counts, edges = np.histogram(df["nonce"], bins=128, range=(0, 2**32))
    axh.barh(edges[:-1], counts, height=np.diff(edges), align="edge",
             color="#2a78d6", lw=0)
    axh.axvline(len(df) / 128, color=INK, lw=1.2, ls=(0, (4, 3)))
    style_axes(axh)
    axh.grid(False)
    axh.set_xticks([])
    axh.set_title("all pools, summed\n(dashes = uniform)", fontsize=8.5,
                  loc="left", color=MUTED)
    fig.tight_layout()
    fig.savefig(REPORT / "striations.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_pool_hists(train, top_pools):
    fig = new_fig(10, 5.5)
    axes = fig.subplots(2, 3, sharex=True)
    color_by_pool = dict(zip(top_pools, SERIES))
    for ax, slug in zip(axes.flat, top_pools[:6]):
        sub = train[train["pool_slug"] == slug]
        ax.hist(sub["nonce"], bins=128, range=(0, 2**32),
                color=color_by_pool[slug], lw=0)
        style_axes(ax)
        ax.set_title(f"{sub['pool_name'].iloc[0]}  ({len(sub)} blocks)", fontsize=9, loc="left")
        ax.set_xlim(0, 2**32)
        ax.set_xticks([0, 2**31, 2**32])
        ax.set_xticklabels(["0x0", "0x80000000", "0xFFFFFFFF"],
                           fontfamily="monospace", fontsize=7)
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("Nonce distribution by mining pool (training data) - each fleet scans differently",
                 fontsize=11, x=0.02, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(REPORT / "pool_histograms.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_coverage(results):
    model_names = ["uniform", "global-histogram", "recency-weighted", "pool-mixture"]
    fig = new_fig(10, 4.5)
    ax = fig.add_subplot()
    x = np.arange(len(MASS_LEVELS))
    width = 0.19
    for j, name in enumerate(model_names):
        cov = results[name]["coverage"]
        hit = [cov[m]["hit_rate"] * 100 for m in MASS_LEVELS]
        ax.bar(x + (j - 1.5) * width, hit, width * 0.92, color=SERIES[j], label=name)
    for i, m in enumerate(MASS_LEVELS):
        base = results["pool-mixture"]["coverage"][m]["region_mass"] * 100
        ax.plot([i - 2 * width, i + 2 * width], [base, base], color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.plot([], [], color=INK, lw=1.2, ls=(0, (4, 3)), label="chance (region mass)")
    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([f"top {int(m * 100)}% region" for m in MASS_LEVELS])
    ax.set_ylabel("test blocks caught (%)")
    ax.set_title("Held-out week: how often the actual nonce landed in each model's "
                 "highest-probability region", fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(REPORT / "coverage.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=True)
    params = json.loads(PARAMS.read_text())
    df = load_blocks()
    train, test, _ = split(df)

    results = evaluate_models(df, train, test, params)
    hash_pos = hash_position_test(df)

    print(f"\n=== Held-out week: {len(test)} blocks ===")
    print(f"{'model':<20}{'lift (bits)':>12}" +
          "".join(f"{'top ' + str(int(m * 100)) + '%':>12}" for m in MASS_LEVELS))
    for name, r in results.items():
        row = f"{name:<20}{r['lift_bits']:>12.4f}"
        for m in MASS_LEVELS:
            c = r["coverage"][m]
            row += f"{c['hit_rate'] * 100:>7.1f}/{c['region_mass'] * 100:<4.1f}"
        print(row)
    print("(coverage shown as: % of test blocks caught / % of nonce space used)")
    print(f"\nhash-position uniformity (KS test, all blocks): "
          f"stat={hash_pos['ks_stat']:.4f}, p={hash_pos['pvalue']:.3f}")

    top_pools = train.groupby("pool_slug").size().sort_values(ascending=False).head(6).index.tolist()
    chart_striations(df, top_pools)
    chart_pool_hists(train, top_pools)
    chart_coverage(results)
    print(f"charts written to {REPORT}/")

    (REPORT / "metrics.json").write_text(json.dumps({
        "results": {n: {"lift_bits": r["lift_bits"],
                        "coverage": {str(m): c for m, c in r["coverage"].items()}}
                    for n, r in results.items()},
        "hash_position": hash_pos,
        "chi2_pvalue": params["chi2_pvalue"],
        "train_blocks": params["train_blocks"],
        "test_blocks": params["test_blocks"],
    }, indent=1))


if __name__ == "__main__":
    main()
