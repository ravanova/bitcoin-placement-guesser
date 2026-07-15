# bitcoin-placement-guesser

Where in the 32-bit search space do Bitcoin's winning nonces land, is it
predictable, and what is that prediction actually good for?

Six months of block headers (26,040 blocks), models trained with the most
recent week held out, then tested blind on that week. Headline results:

1. **The placement is not random.** A chi-square test over 256 nonce bins
   rejects uniformity at p = 1.4e-14. Winning nonces over-populate the low
   quarter of the space, and each pool's fleet has its own signature.
2. **It is predictable, but only slightly.** On the untouched test week the
   best model (pool-mixture) beats the uniform baseline by +0.0075 bits/block
   (t = 2.47, p = 0.007). Its top-10% region catches 11.6% of blocks with
   10.2% of the space: about a 1.14x edge, not a crystal ball.
3. **The lottery itself is fair.** Where winning hashes fell below the
   difficulty target is indistinguishable from uniform (KS p = 0.32). The
   structure lives in where machines search, not in which searches win, so
   none of this confers any mining advantage; it fingerprints hardware.

![nonce placements over 6 months](report/striations.png)

![per-pool nonce distributions](report/pool_histograms.png)

Full numbers, methodology, and honest caveats: [report/results.md](report/results.md).

## How it works

| model | idea |
|---|---|
| `uniform` | the "it's random" null hypothesis |
| `global-histogram` | empirical nonce frequencies over 6 months |
| `recency-weighted` | same, exponentially weighted toward recent blocks |
| `pool-mixture` | P(bin) = sum over pools of P(next block from pool) x P(bin given pool) |

The signal is weak and coarse, so raw histograms overfit and actually lose
to uniform out of sample. Every histogram is Gaussian-smoothed and shrunk
toward uniform, with both knobs tuned on a validation week kept inside the
training window. The held-out test week is never touched until final scoring.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch.py       # ~26k headers from mempool.space (resumable, ~15 min once)
.venv/bin/python src/train.py       # fit models on the training split
.venv/bin/python src/evaluate.py    # held-out-week metrics + charts in report/
.venv/bin/python src/predict.py     # LIVE: predicted nonce ranges for the next block
```

`predict.py --mass 0.5` prints the smallest set of nonce ranges expected to
contain the next block's nonce with ~50% probability, weighted by live pool
shares.

## Fleet-change detector

```bash
.venv/bin/python src/detect.py                   # weekly cadence
.venv/bin/python src/detect.py --window-weeks 4  # more power, slower alarm
```

Since the patterns fingerprint machines rather than mathematics, their real
use is monitoring the mining industry. The detector tests each pool-week's
signature (nonce-distribution shape via chi-square + KS, and per-BIP320
version-bit usage) against that pool's own trailing baseline, with
Benjamini-Hochberg FDR control at 5% across all pool-weeks. A flag means the
pool's fleet or firmware measurably changed: hardware energized, a firmware
rollout, or hashrate moving behind a pool label.

Events flagged in this dataset: a Foundry USA nonce-shape shift (week ending
2026-06-10, q = 0.028) and a SpiderPool version-bit-28 jump from 29% to 43%
(4-week window ending 2026-05-20, q = 0.0003).

![drift heatmap](report/drift_heatmap.png)

**Sensitivity is measured, not assumed.** A synthetic injected firmware
change is flagged at q ~ 4e-7, and p-values are uniform when nothing changes
(3.7% false positives at alpha = 0.05). Known blind spot: pool nonce
signatures differ so subtly that even a total fleet swap is usually invisible
in one week's blocks; use `--window-weeks 4` for slow shape drift, and expect
firmware events to surface through version bits.

## Honest interpretation

The header nonce is only one dimension of the real search space (miners also
roll the coinbase extranonce and the timestamp), and every hash attempt wins
with identical probability regardless of location. Predicting nonce placement
reveals ASIC scanning behavior; it cannot shorten mining. Any pattern that
could would be a break of SHA-256 preimage resistance.

## Data and credits

Block data comes from the excellent free
[mempool.space REST API](https://mempool.space/docs/api/rest). The fetcher is
throttled and resumable; please keep it polite. `data/` and fitted model
parameters are not committed since everything regenerates from the API.
