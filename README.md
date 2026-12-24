# E000008-r2 — Normalization-free alternatives vs LayerNorm in a small transformer (Tiny Shakespeare), revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000008 |
| Techniques | Dynamic Tanh, ReZero, scaled residual, LayerNorm replacement |
| References | [1], [2], [3], [4], [5], [6], [7], [8] |
| Pros / cons | + LayerNorm stays at least as good as every normalization-free alternative when each arm tunes its own constants (DyT alpha, ReZero gate, residual scale); Tuning alpha cuts the DyT gap from +0.92 to +0.23 nats/char, so most of the v1 gap came from the untuned alpha; Fixed scaled residual without any normalization stays within +0.04 nats/char of LayerNorm (inconclusive), a cheap normalization-free option / − DyT remains clearly worse than LayerNorm (+0.23 nats/char, Holm p = 0.0024) even with a tuned alpha (3.4) and 4 000 steps; ReZero and scaled residual cannot be called equivalent: both intervals are wider than the 0.02-nat margin (10 seeds, std 0.08-0.09 across passages); Normalization-free arms need a wider and less forgiving search (median validation loss of 12 draws: LayerNorm 1.56, scaled residual 1.61, ReZero 1.86, DyT 2.47) and the scaled-residual optimum sits at the edge of the learning-rate range |
| Potential benefits | Shows that a fair comparison of normalization-free transformers needs the arm constants tuned and a longer run; guides which alternatives deserve a larger test |
| Processing time | 10:21:41 |
| Conclusion | With independent tuning draws, three tuning seeds, arm-specific constants tuned, 4 000 steps and a different test passage for every final seed (0.84M-parameter character-level GPT on Tiny Shakespeare, 10 seeds), version 1 is replicated: 2 of 3 verdicts agree. LayerNorm is better than Dynamic Tanh (+0.23 nats/char, 95% CI [+0.11, +0.34]), but the gap shrinks from +0.92 to +0.23 once alpha is tuned; fixed scaled residual (+0.04) is inconclusive against the 0.02-nat margin, and the ReZero loss of version 1 does not reproduce (+0.06, inconclusive) |
| Concluded on | 2026-12-24 |
| Fields that may benefit | language model architecture, normalization |
| Relevance at conclusion | 2.40 |
| Relevance at last commit | 2.40 |
| DOI (Zenodo) | [10.5281/zenodo.25605899](https://doi.org/10.5281/zenodo.25605899) (all versions); v1.0.0: [10.5281/zenodo.25605900](https://doi.org/10.5281/zenodo.25605900) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000008](https://huggingface.co/datasets/Vigomba/experimentsAI-E000008) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000008-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.40 · ERS at last commit: 2.40 · Total processing time: 10:21:41 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000008, whose results stay unchanged as version 1 · Plan pre-registered by commit `c3b8265` (pushed to `origin/exp/E000008-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000008) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that DyT's alpha and the ReZero constants were fixed, not tuned, which favors LayerNorm (DyT was 0.92 nats/char worse, which may reflect the untuned alpha); that training lasted only 1 500 steps with a 750-step tuning proxy (E000016 gives a different picture at 10 000 steps); that the 10 seeds vary only initialization and batch order on one text split; and that tuning used one seed with draws shared across arms. This revision keeps the question and the four arms and changes the protocol: **independent** draws per arm; **3 tuning seeds** per trial (score = mean validation loss); tuning **as long as the final runs**, both **4 000 steps** (v1: 750 and 1 500); the arm-specific constants are **tuned** (DyT alpha init log-U[0.1, 4], ReZero gate init U[0, 0.5], scaled-residual constant log-U[0.1, 1]); and every final seed holds out a **different passage** of the corpus as the test text (the corpus is rotated by seed/10 before the 90/5/5 split), so the intervals include variation over test passages.

**Replication criterion (decided now):** version 1 is *replicated* if the verdict (difference with direction / equivalent / inconclusive) agrees with v1 on at least 2 of the 3 comparisons (v1: LayerNorm better than DyT by 0.92 nats/char and than ReZero by 0.11; scaled residual inconclusive), and *not replicated* otherwise. The three arm-specific constants are now tuned for the three treatment arms (which have 4 tuned hyperparameters against 3 for LayerNorm): this favors the treatments and is flagged.

## 1. Intention and hypothesis

Dynamic Tanh (DyT) was proposed as a drop-in replacement for LayerNorm that matches or exceeds normalized Transformers, with little tuning, mostly in vision and large language models; later work argues the benefit is regime-dependent and that evidence at small scale is thin (see References).
This experiment compares three normalization-free alternatives with LayerNorm in a 0.84M-parameter character-level GPT under equal tuning, equal steps and 10 seeds.

- **H1:** the mean test loss (nats per character) of DyT, of ReZero-style gated residuals, and of fixed scaled residuals each differs from LayerNorm's by at least **0.02 nats** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 0.02 nats rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `ln`):** `dyt`, `rezero`, `scaled_res`.
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000008-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use by `src/data.py` from `raw.githubusercontent.com/karpathy/char-rnn` (about 1.1 MB). Contiguous split 90/5/5% train/validation/test; tuning uses the split of version 1, and the final run of seed *s* uses the corpus rotated by *s*/10 of its length before the same split, so each final seed has its own test passage. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
Same GPT as E000005: 4 layers, d = 128, 4 heads, context 128, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied output head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters. Only the normalization and the residual scaling differ:

| Arm | Normalization (2 per block + final) | Residual branches |
|---|---|---|
| `ln` (baseline) | LayerNorm | added with weight 1 |
| `dyt` | Dynamic Tanh γ·tanh(αx) + β, α learnable scalar init 0.5, γ init 1, β init 0 | added with weight 1 |
| `rezero` | none | multiplied by a learnable scalar initialised at 0 |
| `scaled_res` | none | multiplied by the fixed constant 1/√(2·layers) |

### 2.3 Training and tuning
AdamW for every arm (decoupled weight decay on the 16 block matrices only), batch 64 × 128 characters, bf16 autocast, linear warm-up over 5% of steps then cosine decay to 10% of peak. Same number of steps for every arm. **Equal budget:** 12 random-search trials per arm with **independent** draws (own random stream per arm; v1 shared the draws) over learning rate (log-U[1e-4, 1e-2]), weight decay (log-U[1e-3, 0.3]) and β₂ (U[0.9, 0.999]); `dyt` also tunes α init (log-U[0.1, 4]), `rezero` the initial gate value (U[0, 0.5]), `scaled_res` the residual constant (log-U[0.1, 1]); `ln` has no arm-specific constant. **Every trial trains for 4 000 steps (the same as the final runs)** with 3 tuning seeds (1000, 1001, 1002) and is scored by the mean validation loss; final runs 4 000 steps, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** test loss (nats/character) after the last step (no early stopping). **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `ln`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm correction over the 3 comparisons, TOST margin ±0.02 nats. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000008-r2-norm-free
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). Test loss in nats per character (lower is better), 10 seeds per arm, each final seed on its own text passage, 12 independent tuning trials per arm with 3 tuning seeds, no diverged runs.

### 3.1 Main result

| Arm | n | Test loss mean ± std | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dyt | 10 | 1.60 ± 0.15 | [1.49, 1.71] | 241 | 0 | 1.59 / 2.47 |
| ln (baseline) | 10 | 1.37 ± 0.08 | [1.32, 1.42] | 221 | 0 | 1.40 / 1.56 |
| rezero | 10 | 1.43 ± 0.09 | [1.37, 1.49] | 199 | 0 | 1.45 / 1.86 |
| scaled_res | 10 | 1.41 ± 0.08 | [1.35, 1.46] | 198 | 0 | 1.43 / 1.61 |

Difference vs `ln` (nats/char; Welch two-sided; Holm over 3; TOST margin ±0.02), with the version 1 result:

| Arm | r2 Δ loss (95% CI) | d | p (Holm) | p (TOST) | r2 verdict | v1 Δ (verdict) | agrees |
|---|---|---|---|---|---|---|---|
| dyt | +0.23 [+0.11, +0.34] | +1.93 | 0.0024 | 0.9992 | **LayerNorm better** | +0.916 (LayerNorm better) | yes |
| rezero | +0.06 [-0.02, +0.13] | +0.70 | 0.2718 | 0.8363 | inconclusive | +0.112 (LayerNorm better) | no |
| scaled_res | +0.04 [-0.04, +0.11] | +0.48 | 0.2966 | 0.6856 | inconclusive | +0.004 (inconclusive) | yes |

**Replicated** by the pre-registered criterion (at least 2 of 3 verdicts agree): 2 of 3 agree. The ReZero loss does not reproduce.

### 3.2 Exploratory (uncorrected, labelled as such)
- **Tuned constants (best draw, mean of 3 tuning seeds):** DyT alpha init 3.38 (v1 fixed 0.5), ReZero gate init 0.39, scaled-residual constant 0.38 (v1 fixed 0.354 = 1/√8). Peak learning rate: LayerNorm 2.9e-3, DyT 2.2e-3, ReZero 6.4e-3, scaled residual 9.5e-3 (the top of the search range, 1e-2).
- **Tuning spread (median validation loss of the 12 draws):** LayerNorm 1.56, scaled residual 1.61, ReZero 1.86, DyT 2.47: the normalization-free arms, DyT above all, are less forgiving of a poor draw.
- **Gap to LayerNorm in v1 vs r2:** DyT +0.92 → +0.23 once alpha is tuned (v1 exploratory alpha 8: +0.36, learning rate not retuned); ReZero +0.11 → +0.06; scaled residual +0.004 → +0.04.
- **Absolute loss:** LayerNorm 1.37 at 4 000 steps on rotated passages against 1.67 at 1 500 steps in v1; the passages differ, so the two numbers are not directly comparable.
- **Time:** 198-241 s per run, with the GPU shared by six jobs.

### 3.3 Negative and unexpected findings
- The significant ReZero loss of v1 is not reproduced: with a tuned gate and 4 000 steps the point estimate halves and the interval includes zero.
- The gap of the scaled residual is larger than in v1 (+0.04 against +0.004), although still inconclusive; its best learning rate sits at the edge of the search range, so a wider range could change it.
- DyT with tuned alpha still loses clearly, so the v1 gap was only partly an artefact of the untuned alpha.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** Each final seed varies the initialization, the batch order and the held-out test passage (the corpus is rotated by seed/10 before the split), so the intervals include variation over passages of this one text; the tuning seeds vary the initialization and batch order on the validation passage of version 1. One text (Tiny Shakespeare, 1.1M characters) in one language.
- **Tuning.** 12 independent draws per arm at the full 4 000 steps with 3 tuning seeds each. The three treatment arms tune **4** hyperparameters against **3** for LayerNorm: this favors the treatments and is flagged. Draws are independent, so arms can land at different tuning quality by chance.
- **Scope.** A 0.84M-parameter 4-layer character-level GPT trained for 4 000 steps (about 33 passes over the training split; v1 had 1 500 steps, about 12) with AdamW; conclusions apply to this setting only, not to longer training (E000016 compares at 10 000 steps), larger models or other optimizers.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.
- **Search range.** The best learning rate of the scaled-residual arm (9.5e-3) is at the top of the range [1e-4, 1e-2], so its tuning may be truncated; this could favor LayerNorm, whose optimum is inside the range.

### 3.5 Findings registered
- **F-090 (negative):** DyT with tuned alpha is still worse than LayerNorm (+0.229 nats/char, Holm p = 0.0024); supersedes F-021.
- **F-091 (null):** fixed scaled residual vs LayerNorm inconclusive (+0.037); supersedes F-023.
- **F-092 (null):** ReZero with a tuned gate vs LayerNorm inconclusive (+0.056); the v1 loss (F-022) does not reproduce.

## 4. Paper draft

**Abstract.** Version 1 found Dynamic Tanh (alpha 0.5) and ReZero worse than LayerNorm in a 0.84M-parameter character-level GPT after 1 500 steps. With independent tuning draws, three tuning seeds, tuned arm constants, 4 000 steps and a new test passage per seed, LayerNorm is still better than DyT (+0.23 nats/char) but the gap shrinks from +0.92; ReZero (+0.06) and a fixed scaled residual (+0.04) are inconclusive. Two of three verdicts agree with version 1, which is replicated.

**Discussion.** Most of the version 1 gap for DyT came from the untuned alpha, but not all of it: with alpha tuned DyT still loses by a quarter of a nat per character. ReZero's loss shrinks into the noise once its gate is tuned and training is longer, while a fixed residual scale with no normalization stays close to LayerNorm. The ordering of the arms is stable (LayerNorm ≤ scaled residual ≤ ReZero < DyT), but only the DyT gap is resolved at 10 seeds. The treatments tune one more hyperparameter than the baseline, which favors them, so the DyT result is conservative.

**Conclusion.** In this small character-level GPT, keep LayerNorm; if normalization must go, a scaled residual is the closest option, and Dynamic Tanh needs a tuned alpha and still lags.

## 5. Relevance score

Both dates: 2026-12-24. ERS = **2.40** (N 1.0, E 3.5, R 3.0, TRL 3 -> T 1.25, A 2.0, C 4.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Dynamic Tanh (Zhu et al., arXiv:2503.10622) and its follow-ups already study normalization-free transformers, including a 2026 sweep of alpha init on small GPT-2-family models (arXiv:2604.23434, 2 seeds) and normalization removal (arXiv:2602.10408); the searches of 2026-12-24 (snippet-level) found no character-level comparison with independent tuning per arm and a new passage per seed, absence not proven. This is also a revision of our own E000008. |
| E evidence | 3.5 | 10 seeds per arm, each on its own text passage, 12 independent trials per arm with 3 tuning seeds at the full 4 000 steps, one confirmatory family of 3 with Holm and TOST. The DyT effect is large (d = 1.9) and the verdicts match v1 on 2 of 3 comparisons, but the two other intervals are inconclusive, there is one text, one 0.84M-parameter model, one optimizer, and the treatments tune 4 hyperparameters against 3. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit c3b8265), data downloaded from a public URL, about 10.4 h of summed run time on one consumer GPU shared with other jobs; not run from a clean clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 2.0 | Directly usable as a rule of thumb for small character-level models (keep LayerNorm; a scaled residual is the closest option); practical limit: no evidence for larger models, other optimizers or other text. |
| C timeliness | 4.0 | Normalization-free transformers remain an active 2025-2026 line (DyT, Derf, regime-dependent studies), so a small, fully tuned comparison is timely. |

Search queries: "Dynamic Tanh DyT alpha initialization sensitivity small language model character-level LayerNorm comparison"; "normalization-free transformer ReZero scaled residual Fixup versus LayerNorm tuned learning rate small GPT replication".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-24: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000004 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1 | 2.5 | 1.90 |
| E000005 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2 | 5 | 2.43 |
| E000006 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 1.5 | 3.0 | 2.28 |
| E000007 | 0.5 | 4.0 | 2.5 | 3 | 1.25 | 3.0 | 4.5 | 2.53 |
| E000008 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.33 |
| **E000008-r2 (this)** | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 4.0 | 2.40 |

- WARN: T: justification text identical to E000004  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000008.
