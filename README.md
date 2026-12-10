# Entropy Versus Bin Distance for Action Token Uncertainty

A toy on synthetic action token distributions showing that entropy stays flat as two action modes move apart, while a simple distance-aware spread grows, and where that spread also has a blind spot.

Inspired by Kweon et al., AUC-CoT: Action-Uncertainty-Conditioned Chain-of-Thought Reasoning for Vision-Language-Action Models (arXiv:2612.03209). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/action-bin-distance-uncertainty-3209/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of ordered action bins | 256 |
| Entropy, two peaks 12 bins apart (nats) | 3.1503 |
| Entropy, two peaks 160 bins apart (nats) | 3.2107 |
| Expected bin distance, peaks 12 bins apart (bins) | 7.688 |
| Expected bin distance, peaks 160 bins apart (bins) | 81.685 |
| Shared entropy of the matched pair (nats) | 3.2107 |
| Expected bin distance, one peak, matched (bins) | 6.762 |
| Expected bin distance, two peaks, matched (bins) | 51.685 |
| Spearman, entropy vs bin distance, one peak | 1.0 |
| Spearman, entropy vs bin distance, two peaks | 0.0651 |

- In this toy run, two narrow peaks (width 3.0 bins) were moved from 12 bins apart to 160 bins apart. Entropy changed only from 3.150 to 3.211 nats.
- Over the same move, the expected bin distance between two independent draws rose from 7.69 to 81.68 bins.
- At an equal entropy of 3.211 nats, a single peak (width 6.00) had an expected bin distance of 6.76 bins, while two separate peaks had 51.68 bins.
- Among the synthetic single-peak distributions, entropy and bin distance ranked them the same way (Spearman 1.000). Among the two-peak distributions they barely agreed (Spearman 0.065).

## Limits

- Everything is synthetic data the code generates, with one fixed seed (seed 0) and one toy setup of 256 bins for a single action token. It uses none of the paper's data or models.
- The distance-aware spread (expected absolute bin distance) is the toy's own choice, not the paper's metric. So this is not a test of their method.
- The toy measure has its own blind spot. One very wide peak can get as large a spread as two separate peaks, so a large value does not by itself mean two distinct candidate actions.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
