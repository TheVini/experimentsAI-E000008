| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dyt | 10 | 1.60 ± 0.15 | [1.49, 1.71] | 241 | 0 | 1.59 / 2.47 |
| ln | 10 | 1.37 ± 0.08 | [1.32, 1.42] | 221 | 0 | 1.40 / 1.56 |
| rezero | 10 | 1.43 ± 0.09 | [1.37, 1.49] | 199 | 0 | 1.45 / 1.86 |
| scaled_res | 10 | 1.41 ± 0.08 | [1.35, 1.46] | 198 | 0 | 1.43 / 1.61 |

Difference vs `ln` (nats per character; Welch; Holm over 3 comparisons; TOST margin ±0.02 nats)

| Arm | Δ loss (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| dyt | +0.23 | [+0.11, +0.34] | +1.93 | 0.0008 | 0.0024 | 0.9992 | no |
| rezero | +0.06 | [-0.02, +0.13] | +0.70 | 0.1359 | 0.2718 | 0.8363 | no |
| scaled_res | +0.04 | [-0.04, +0.11] | +0.48 | 0.2966 | 0.2966 | 0.6856 | no |
