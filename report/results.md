# Results - is the placement of Bitcoin's answers predictable?

*Run of 2026-07-15. 26,040 blocks (heights 932,132–958,171, ~183 days).
Trained on 25,068 blocks; tested on the most recent 7 days (972 blocks),
which the models never saw.*

## Headline answers

1. **The placement is NOT random.** A chi-square test over 256 nonce bins on
   the training data rejects uniformity at **p = 1.4×10⁻¹⁴**. Winning nonces
   systematically over-populate the low quarter of the 32-bit space and thin
   out near the top - and each pool's fleet has its own signature.
2. **It is predictable - but only slightly.** On the untouched test week the
   pool-mixture model scores **+0.0075 bits/block** over uniform
   (t = 2.47, one-sided p = 0.007): statistically real, practically tiny.
3. **The lottery itself is fair.** Where the winning *hash* fell below the
   difficulty target is indistinguishable from uniform (KS p = 0.32).
   The structure lives in *where machines search*, not in *which searches win*.

## Held-out week scorecard

Coverage = % of the 972 test blocks whose nonce landed inside the model's
highest-probability region / % of nonce space that region actually used.

| model | lift (bits/blk) | top 5% | top 10% | top 20% | top 50% |
|---|---|---|---|---|---|
| uniform (null) | 0 | 4.0 / 5.1 | 7.5 / 10.2 | 15.5 / 20.3 | 48.5 / 50.0 |
| global-histogram | +0.0070 | 5.2 / 5.1 | 11.8 / 10.2 | 20.9 / 20.2 | 52.1 / 50.1 |
| recency-weighted | +0.0039 | 3.9 / 5.3 | 9.3 / 10.4 | 18.9 / 20.1 | 51.5 / 50.0 |
| **pool-mixture** | **+0.0075** | 5.5 / 5.1 | **11.6 / 10.2** | 20.9 / 20.3 | **52.7 / 50.2** |

The pool-mixture model beats chance at every level; its best relative edge is
at the top-10% region (11.6% of blocks caught with 10.2% of the space, ≈1.14×).

Tuned hyperparameters (chosen on a validation week *inside* the training
window): Gaussian smoothing σ = 8 bins, shrinkage λ = 0.8 toward uniform,
per-pool empirical-Bayes strength k = 8,000. Raw unsmoothed histograms
*lose* to uniform out of sample - the signal is coarse, not fine striations.

## Charts

![nonce placements over 6 months](striations.png)
![per-pool nonce distributions](pool_histograms.png)
![held-out coverage vs chance](coverage.png)

## Interpretation

ASIC fleets do not sample the nonce field uniformly - firmware assigns and
scans nonce ranges in patterned ways, and pools run different hardware mixes
(F2Pool and ViaBTC slope downward across the space; SpiderPool is mid-heavy;
AntPool is nearly flat). Because low nonces get slightly more visits, winning
answers turn up there slightly more often. That is the entire effect: a
statement about search behavior, not about SHA-256. It confers zero mining
advantage - miners also roll the extranonce and timestamp, and the fair-lottery
control above confirms no block is easier to win than another.

**Bottom line:** the next block's nonce is most likely in the *lower ~40% of
the 32-bit space* (run `predict.py` for the live pool-weighted ranges), and a
tuned model proves that edge on unseen data - but the edge over "it's random"
is about 1.05–1.14×, not a crystal ball.

## Fleet-change detection (`detect.py`)

Each pool-week's signature (nonce shape + BIP320 version-bit usage) tested
against the pool's own trailing month, 5% FDR across 151 pool-weeks:

- **Foundry USA, week ending 2026-06-10** (q = 0.028): nonce distribution
  shape shifted - the week's blocks piled up around `0xB0000000–0xD0000000`
  versus a normally flat-ish profile. Consistent with a fleet/work-assignment
  change that week.
- At 4-week cadence: **SpiderPool, window ending 2026-05-20** (q = 0.0003):
  version-bit 28 usage jumped 29% → 43% - a firmware/stratum behavior change.

Validation: a synthetic injected firmware change is caught at q ≈ 4e-7;
p-values are uniform under no-change conditions (false-positive rate 3.7% at
α = 0.05). Measured limitation: the nonce-shape channel cannot see even large
fleet swaps in a single week's sample - pools' scanning signatures differ
too subtly - so slow drift needs `--window-weeks 4`, while firmware events
surface immediately through version bits.

![drift heatmap](drift_heatmap.png)
![top drift event](drift_top_event.png)
