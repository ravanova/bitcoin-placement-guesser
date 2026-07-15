"""Fit all nonce-distribution models on the training split and save models/params.json."""

import json

import numpy as np
from scipy import stats

from common import PARAMS, load_blocks, split
from models import NBINS, PoolMixtureModel, all_models, nonce_bin


def main():
    df = load_blocks()
    train, test, cutoff = split(df)
    print(f"{len(df)} blocks total; train={len(train)}, held-out test={len(test)} "
          f"(cutoff ts {cutoff})")

    models = all_models()
    for m in models:
        m.fit(train)

    # Honest check of the null hypothesis on training data.
    counts = np.bincount(nonce_bin(train["nonce"].to_numpy()), minlength=NBINS)
    chi2, pvalue = stats.chisquare(counts)
    print(f"chi-square uniformity test on train nonces: chi2={chi2:.1f}, p={pvalue:.3g}")
    print("  -> nonces are NOT uniform" if pvalue < 0.01 else "  -> consistent with uniform")

    params = {
        "train_blocks": len(train),
        "test_blocks": len(test),
        "test_cutoff_ts": int(cutoff),
        "train_max_height": int(train["height"].max()),
        "chi2": float(chi2),
        "chi2_pvalue": float(pvalue),
        "dists": {},
        "pool_dists": {},
    }
    params["hyperparams"] = {}
    for m in models:
        if isinstance(m, PoolMixtureModel):
            params["pool_dists"] = {slug: d.tolist() for slug, d in m.pool_dists.items()}
            params["dists"][m.name] = m.global_dist.tolist()
            params["hyperparams"][m.name] = {"bandwidth": m.bandwidth, "lambda": m.lam,
                                             "k": m.k}
        else:
            params["dists"][m.name] = m.predict_dist().tolist()
            if hasattr(m, "lam"):
                params["hyperparams"][m.name] = {"bandwidth": m.bandwidth, "lambda": m.lam}
        print(f"  fitted {m.name}: {params['hyperparams'].get(m.name, '(no parameters)')}")

    PARAMS.parent.mkdir(exist_ok=True)
    PARAMS.write_text(json.dumps(params))
    print(f"saved {PARAMS} ({len(params['pool_dists'])} pool-specific histograms)")


if __name__ == "__main__":
    main()
