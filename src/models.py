"""Probability models over the 32-bit nonce space.

The space is discretized into NBINS equal bins (top 8 bits of the nonce).
Every model exposes:
    fit(df)                      -> fit on training blocks (pandas DataFrame)
    predict_dist(pool_shares)    -> np.ndarray[NBINS] summing to 1

`pool_shares` is a {pool_slug: share} dict describing who is likely to mine
the *next* block; only the pool-mixture model uses it.

The nonce signal is weak and mostly coarse-scale, so raw histograms overfit.
Each histogram is therefore (a) Gaussian-smoothed across neighboring bins and
(b) shrunk toward uniform, with both hyperparameters tuned on the last week
of the *training* data - the real held-out test week is never touched.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

NBINS = 256
BIN_SHIFT = 32 - 8  # nonce >> 24 -> bin index
BIN_WIDTH = 2 ** BIN_SHIFT
VAL_DAYS = 7  # tail of the training data used for hyperparameter tuning

BANDWIDTHS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
LAMBDAS = np.linspace(0.0, 1.0, 11)
POOL_KS = [250, 500, 1000, 2000, 4000, 8000]  # per-pool shrinkage n/(n+k)

UNIFORM = np.full(NBINS, 1.0 / NBINS)


def nonce_bin(nonce):
    return np.asarray(nonce, dtype=np.uint64) >> np.uint64(BIN_SHIFT)


def _hist(nonces, weights=None):
    counts = np.zeros(NBINS)
    np.add.at(counts, nonce_bin(nonces), 1.0 if weights is None else weights)
    return counts


def _smooth_dist(counts, bandwidth):
    if bandwidth > 0:
        counts = gaussian_filter1d(counts, bandwidth, mode="wrap")
    counts = counts + 0.5
    return counts / counts.sum()


def _mean_ll(dist, bins):
    return float(np.log2(dist[bins] * NBINS).mean())


def _fit_val_split(df):
    cutoff = df["timestamp"].max() - VAL_DAYS * 86400
    return df[df["timestamp"] < cutoff], df[df["timestamp"] >= cutoff]


def _tune_hist(counts, val_bins):
    """Pick (bandwidth, lambda) maximizing validation log-likelihood."""
    best = (-np.inf, 0.0, 0.0)
    for bw in BANDWIDTHS:
        smoothed = _smooth_dist(counts, bw)
        for lam in LAMBDAS:
            dist = lam * smoothed + (1 - lam) * UNIFORM
            ll = _mean_ll(dist, val_bins)
            if ll > best[0]:
                best = (ll, bw, lam)
    return best[1], best[2]


class UniformModel:
    name = "uniform"

    def fit(self, df):
        pass

    def predict_dist(self, pool_shares=None):
        return UNIFORM


class GlobalHistogramModel:
    name = "global-histogram"

    def _counts(self, df):
        return _hist(df["nonce"].to_numpy())

    def fit(self, df):
        fit_df, val_df = _fit_val_split(df)
        val_bins = nonce_bin(val_df["nonce"].to_numpy())
        self.bandwidth, self.lam = _tune_hist(self._counts(fit_df), val_bins)
        smoothed = _smooth_dist(self._counts(df), self.bandwidth)
        self.dist = self.lam * smoothed + (1 - self.lam) * UNIFORM

    def predict_dist(self, pool_shares=None):
        return self.dist


class RecencyWeightedModel(GlobalHistogramModel):
    """Histogram with exponential time decay so the recent hardware fleet dominates."""

    name = "recency-weighted"

    def __init__(self, half_life_days=30):
        self.half_life_days = half_life_days

    def _counts(self, df):
        age_days = (df["timestamp"].max() - df["timestamp"].to_numpy()) / 86400
        weights = 0.5 ** (age_days / self.half_life_days)
        return _hist(df["nonce"].to_numpy(), weights)


class PoolMixtureModel:
    """P(bin) = sum over pools of P(next block from pool) * P(bin | pool).

    Each pool's histogram is shrunk toward the global distribution with
    weight n/(n+k) (empirical Bayes); k is tuned on the validation tail by
    scoring the actual mixture prediction with causal pool shares.
    """

    name = "pool-mixture"
    share_window = 2016

    def _build(self, df, bandwidth, lam, k):
        counts = _hist(df["nonce"].to_numpy())
        global_dist = lam * _smooth_dist(counts, bandwidth) + (1 - lam) * UNIFORM
        pool_dists = {}
        for slug, grp in df.groupby("pool_slug"):
            w = len(grp) / (len(grp) + k)
            pool_smoothed = _smooth_dist(_hist(grp["nonce"].to_numpy()), bandwidth)
            pool_dists[slug] = w * pool_smoothed + (1 - w) * global_dist
        return global_dist, pool_dists

    def fit(self, df):
        fit_df, val_df = _fit_val_split(df)
        val_bins = nonce_bin(val_df["nonce"].to_numpy())
        self.bandwidth, self.lam = _tune_hist(_hist(fit_df["nonce"].to_numpy()), val_bins)

        slugs = df["pool_slug"].tolist()
        val_start = len(fit_df)
        shares = rolling_pool_shares(slugs, val_start, len(val_df), self.share_window)

        best = (-np.inf, POOL_KS[0])
        for k in POOL_KS:
            global_dist, pool_dists = self._build(fit_df, self.bandwidth, self.lam, k)
            ll = np.mean([
                np.log2(self._mix(pool_dists, global_dist, shares[i])[b] * NBINS)
                for i, b in enumerate(val_bins)
            ])
            if ll > best[0]:
                best = (ll, k)
        self.k = best[1]
        self.global_dist, self.pool_dists = self._build(df, self.bandwidth, self.lam, self.k)

    @staticmethod
    def _mix(pool_dists, global_dist, pool_shares):
        if not pool_shares:
            return global_dist
        dist = np.zeros(NBINS)
        total = sum(pool_shares.values())
        for slug, share in pool_shares.items():
            dist += (share / total) * pool_dists.get(slug, global_dist)
        return dist

    def predict_dist(self, pool_shares=None):
        return self._mix(self.pool_dists, self.global_dist, pool_shares)


def rolling_pool_shares(slugs, start_idx, n, window=2016):
    """Pool-share dicts for blocks start_idx..start_idx+n-1, each computed
    from the `window` blocks strictly before that block (causal)."""
    from collections import Counter

    counts = Counter(slugs[max(0, start_idx - window):start_idx])
    shares = []
    for i in range(n):
        shares.append(dict(counts))
        idx = start_idx + i
        if idx < len(slugs):
            counts[slugs[idx]] += 1
        drop = idx - window
        if drop >= 0:
            counts[slugs[drop]] -= 1
    return shares


def top_mass_region(dist, mass):
    """Smallest set of bins whose probability sums to >= mass.

    Returns (bin_index_set, actual_mass_covered). Because bins are discrete
    the covered mass slightly overshoots `mass`; evaluation must compare hit
    rates against the *actual* covered mass, not the nominal target.
    """
    order = np.argsort(dist)[::-1]
    cum = np.cumsum(dist[order])
    k = int(np.searchsorted(cum, mass)) + 1
    return set(order[:k].tolist()), float(cum[k - 1])


def bins_to_ranges(bin_indices):
    """Merge sorted bin indices into contiguous (start_nonce, end_nonce) ranges."""
    ranges = []
    for b in sorted(bin_indices):
        start, end = b * BIN_WIDTH, (b + 1) * BIN_WIDTH - 1
        if ranges and ranges[-1][1] + 1 == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges


def all_models():
    return [UniformModel(), GlobalHistogramModel(), RecencyWeightedModel(), PoolMixtureModel()]
