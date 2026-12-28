# E000018-r2 — Deep reservoir computing vs a trained GRU on sequence prediction tasks, revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000018 |
| Techniques | reservoir computing, deep echo state network, GRU |
| References | [1], [2], [3] |
| Pros / cons | + Deep reservoir still beats the single reservoir on Mackey-Glass (nRMSE ratio 0.39, Holm p = 0.012); Fits in 1-2.5 s with 301 trained parameters, against about 38-41 s for the GRU on the shared GPU; Intervals now include variation over sequences, so the GRU wins on NARMA-10 and Lorenz are better supported / − v1's Mackey-Glass advantage over the GRU (0.60) is not reproduced: 0.87, CI [0.53, 1.43], inconclusive; Depth gain on Lorenz (v1 0.82) shrinks to 0.93 (Holm p = 0.076) and the NARMA-10 effect disappears; Memory-30 stays uninformative, and 3 of 120 final runs diverged on NARMA-10; Synthetic tasks only; the arms tune 4, 5 and 3 hyperparameters and the GRU has a small budget |
| Potential benefits | Shows that a deep-reservoir advantage measured on one fixed sequence per task overstates it: with a new sequence per seed it mostly vanishes, while the GRU's advantage on NARMA-10 and Lorenz stays |
| Processing time | 02:11:19 |
| Conclusion | With a newly generated sequence for every final seed, independent tuning draws and three tuning seeds (four synthetic tasks, a 3 x 100-unit deep reservoir, a 300-unit single reservoir and a hidden-64 GRU trained for 1 500 steps), version 1 is not replicated: 4 of 8 verdicts agree. The trained GRU is still better than the deep reservoir on NARMA-10 (nRMSE ratio 4.10) and Lorenz (3.58) and the deep reservoir is still better than the single reservoir on Mackey-Glass (0.39), but the deep reservoir's Mackey-Glass advantage over the GRU (v1 0.60) is now inconclusive (0.87, CI [0.53, 1.43]) and the depth gains on Lorenz and NARMA-10 are no longer shown |
| Concluded on | 2026-12-23 |
| Fields that may benefit | sequence modeling, time-series prediction |
| Relevance at conclusion | 2.18N 1 · E 3.5 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| Relevance at last commit | 2.18N 1 · E 3.5 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25579584](https://doi.org/10.5281/zenodo.25579584) (all versions); v1.0.1: [10.5281/zenodo.25701646](https://doi.org/10.5281/zenodo.25701646); v1.0.0: [10.5281/zenodo.25579585](https://doi.org/10.5281/zenodo.25579585) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000018](https://huggingface.co/datasets/Vigomba/experimentsAI-E000018) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000018-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.25 to 2.18 (A 2.0 to 1.5). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-23 · ERS at conclusion: 2.18 · ERS at last commit: 2.18 · Total processing time: 02:11:19 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000018, whose results stay unchanged as version 1 · Plan pre-registered by commit `260fe65` (pushed to `origin/exp/E000018-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000018) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that each task used one fixed sequence with the 10 seeds varying only the initialization (so the intervals say nothing about other sequences), that the GRU budget was small (1 500 steps), that tuning used one seed with quantile draws shared across arms, and that the arms tune different numbers of hyperparameters (4, 5 and 3). This revision keeps the question, the four tasks, the three arms and the hypotheses, and changes the protocol: **independent** draws per (task, arm); **3 tuning seeds** per trial (score = mean validation nRMSE) on the version-1 tuning sequence; and **a newly generated sequence for every final seed** (data seed = 100 + seed; NARMA/Mackey-Glass/Lorenz/memory generators with new random inputs or initial conditions), so the intervals include variation over sequences. The unequal numbers of tuned hyperparameters (4, 5, 3) and the 1 500-step GRU budget are kept and flagged: they are part of the question as posed, not corrected here.

**Replication criterion (decided now):** version 1 is *replicated* if the verdict (difference with direction / equivalent / inconclusive) agrees with v1 on at least 6 of the 8 confirmatory comparisons (v1: deep ESN better than GRU on Mackey-Glass, GRU better on NARMA-10 and Lorenz, memory-30 uninformative; plus the four comparisons against the single-layer ESN), and *not replicated* otherwise.

## 1. Intention and hypothesis

Reservoir computing trains only a linear readout, which is cheap; stacking reservoirs ("deep" ESN) is reported to enrich time-scales and to compete with gated RNNs on some benchmarks [1, 2], although comparisons are sensitive to tuning and state augmentation [3]. We ask whether, under an equal tuning budget and a comparable number of recurrent units, a 3-layer deep reservoir (i) beats a trained GRU and (ii) beats a single reservoir of the same total size, on four synthetic sequence tasks.

- **H1 (confirmatory family of 8: 2 pairs × 4 tasks, Holm over all 8):** for each task, the geometric-mean ratio of test nRMSE between the deep ESN (`desn`) and (a) the trained GRU (`gru`) and (b) the single-layer ESN (`esn`) differs from 1 by at least **10%** (two-sided).
- **H0 (equivalence version):** a ratio outside [0.909, 1.10] is rejected only if TOST at α = 0.05 (margin ±ln 1.10 on the log ratio) shows equivalence; otherwise "inconclusive".
- **Exploratory (not corrected):** seconds per run; trained-parameter counts; pooled direction over tasks.
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000018-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Tasks (synthetic, generated deterministically from fixed seeds, no download)
All tasks use one continuous sequence of 10 000 steps: train [0, 5 000), validation [5 000, 7 000), test [7 000, 10 000), inputs standardized by train statistics, state carried across the splits, first 200 training steps discarded as washout for the reservoirs.
1. `narma10`: 10th-order NARMA system identification; input u ~ U[0, 0.5], target y(t).
2. `mackey_glass`: Mackey-Glass (τ = 17, Euler dt 0.1, sampled every 1 time unit); input x(t), target x(t + 40).
3. `lorenz`: Lorenz-63 (RK4, dt 0.01, sampled every 0.05); input (x, y, z), target x(t + 16 steps = 0.8 time units).
4. `memory30`: input u ~ U[−1, 1], target u(t − 30) (memory capacity).
Tuning uses the fixed sequence of version 1 (generator seeds 1-4). In the final runs every seed also generates a **new sequence** (generator seed = 100 + final seed), so the test statistics describe variation over initialization and over sequences of the same process.

### 2.2 Arms
| Arm | Model | Trained parameters |
|---|---|---|
| `esn` | one leaky reservoir of 300 tanh units (density 0.1, spectral radius ρ), ridge readout on [state, 1] | 301 |
| `desn` | three stacked leaky reservoirs of 100 units (300 total); layer 1 reads the input, layer l reads layer l−1 (scale `inter_scale`); ridge readout on all states + 1 | 301 |
| `gru` | GRU, hidden 64, linear head; AdamW, cosine schedule, 1 500 steps, batch 32, windows of 100 steps (first 20 not in the loss), gradient clipping | about 12 900 (13 300 for Lorenz) |

The `gru` is not matched in trained parameters (it has about 43× more) but in order of magnitude of recurrent state (64 vs 300 units); this is the usual design of such comparisons and a stated asymmetry.

### 2.3 Tuning (equal budget)
12 random-search trials per (task, arm) with **independent** draws (own random stream per task and arm; sampler seed 20261223; v1 shared the quantile draws across arms); every trial is run with 3 tuning seeds (1000, 1001, 1002; reservoir or GRU initialization, tuning sequence) and scored by the mean validation nRMSE; selection by that score. `esn`: ρ U[0.3, 1.4], input scale log-U[0.05, 2], leak rate log-U[0.1, 1], ridge λ log-U[1e-9, 0.1]. `desn`: the same four plus inter-layer scale log-U[0.1, 2]. `gru`: lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.1], clip norm log-U[0.1, 10]. The arms thus have 4, 5 and 3 hyperparameters (a stated asymmetry). Final runs: seeds 0-9 with the best configuration per (task, arm), each seed on its own newly generated sequence.

### 2.4 Metrics
**Primary (one per task):** test nRMSE = RMSE / std of the test target, after the last training step. **Secondary:** seconds per run, trained parameters, diverged runs (scored 1.0, the nRMSE of predicting the mean).

### 2.5 Statistics
Analysis on log nRMSE per task and pair: Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 8 confirmatory comparisons, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference (the lower nRMSE wins); TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000018-r2-deep-reservoir-vs-rnn
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB (GRU only; reservoirs run on CPU in float64); uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic for the GRU.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). Test nRMSE (lower is better), 10 seeds per (task, arm), each final seed on its own newly generated sequence, 12 independent tuning trials per (task, arm) with 3 tuning seeds. 3 of the 120 final runs diverged (one per arm on NARMA-10, scored 1.0, kept in the analysis).

### 3.1 Main result

Median test nRMSE over the 10 seeds (std over seeds; seconds per run, GPU and CPU shared with other jobs, so times are indicative):

| Task | `esn` (1 x 300) | `desn` (3 x 100) | `gru` (hidden 64) |
|---|---|---|---|
| narma10 | 0.412 (0.188; 2.5 s) | 0.406 (0.190; 1.2 s) | **0.082** (0.291; 41.2 s) |
| mackey_glass (t + 40) | 0.0169 (0.0032; 2.1 s) | **0.0055** (0.0098; 1.2 s) | 0.0069 (0.0006; 37.8 s) |
| lorenz (x, t + 16) | 0.480 (0.022; 2.0 s) | 0.442 (0.031; 1.3 s) | **0.142** (0.053; 37.6 s) |
| memory30 | 0.944 (0.004; 2.5 s) | 0.944 (0.079; 1.2 s) | 0.919 (0.099; 38.5 s) |

Confirmatory comparisons (ratio of nRMSE = `desn` / baseline, geometric; Welch two-sided on logs; Holm over 8; TOST margin +-10%), with the version 1 result for each:

| Pair | Task | r2 ratio (95% CI) | d (log) | p (Holm) | p (TOST) | r2 verdict | v1 ratio | v1 verdict | agrees |
|---|---|---|---|---|---|---|---|---|---|
| `desn` / `gru` | narma10 | 4.10 [2.17, 7.73] | +2.19 | 0.0033 | 0.9996 | GRU better | 3.63 | GRU better | yes |
| `desn` / `gru` | mackey_glass | 0.87 [0.53, 1.43] | -0.28 | 1.0000 | 0.5751 | inconclusive | 0.60 | `desn` better | no |
| `desn` / `gru` | lorenz | 3.58 [2.49, 5.14] | +3.54 | 0.0002 | 1.0000 | GRU better | 2.74 | GRU better | yes |
| `desn` / `gru` | memory30 | 0.96 [0.88, 1.05] | -0.40 | 1.0000 | 0.0912 | inconclusive | 1.07 | equivalent | no |
| `desn` / `esn` | narma10 | 0.98 [0.75, 1.29] | -0.05 | 1.0000 | 0.2720 | inconclusive | 1.14 | `esn` better (weak) | no |
| `desn` / `esn` | mackey_glass | 0.39 [0.24, 0.66] | -1.79 | 0.0124 | 0.9979 | `desn` better | 0.37 | `desn` better | yes |
| `desn` / `esn` | lorenz | 0.93 [0.88, 0.98] | -1.22 | 0.0759 | 0.1610 | inconclusive | 0.82 | `desn` better | no |
| `desn` / `esn` | memory30 | 0.96 [0.90, 1.03] | -0.59 | 0.8641 | 0.0333 | equivalent | 1.00 | equivalent | yes |

**Not replicated** by the pre-registered criterion (at least 6 of 8 verdicts must agree): 4 of 8 agree. The GRU's wins on NARMA-10 and Lorenz and the deep reservoir's win over the single reservoir on Mackey-Glass replicate; the deep reservoir's Mackey-Glass win over the GRU, the depth gains on Lorenz and NARMA-10, and the memory-30 equivalence against the GRU do not.

### 3.2 Exploratory (uncorrected, labelled as such)
- **Tuning (validation nRMSE, 12 trials, mean over 3 tuning seeds; best / median):** GRU NARMA-10 0.084 / 0.248, Lorenz 0.155 / 0.171, Mackey-Glass 0.0063 / 0.0138; deep ESN NARMA-10 0.351 / 0.509, Lorenz 0.469 / 0.544, Mackey-Glass 0.0065 / 0.0485; single ESN 0.366 / 0.500, 0.513 / 0.705, 0.0181 / 0.0698. On Mackey-Glass the deep reservoir and the GRU have the same best validation score (0.0065 vs 0.0063), which already hinted that the v1 gap came from one sequence.
- **Spread across sequences:** on NARMA-10 the seed-to-seed std is 0.19-0.29 for every arm (v1: 0.002-0.07) because one run per arm diverged and the new sequences differ; on Mackey-Glass the deep reservoir ranges from 0.0031 to 0.0359 across seeds against 0.0063-0.0083 for the GRU.
- **Time:** reservoirs fit in 1.2-2.5 s and the GRU in 38-41 s on a GPU shared by five jobs (v1: 0.3 s and 3.5-5 s); the ratio, not the absolute time, is what carries over.

### 3.3 Negative and unexpected findings
- A deep-reservoir advantage over a trained GRU that looked large and tight on one fixed sequence (0.60, CI [0.54, 0.67]) becomes inconclusive (0.87, CI [0.53, 1.43]) once each seed has its own sequence: the version 1 interval described initialization variance only.
- The depth gain on Lorenz shrinks from 0.82 to 0.93 and is no longer significant after Holm, and depth does not help or hurt on NARMA-10 (0.98).
- NARMA-10 produced one diverged run per arm; a diverged run counts as nRMSE 1.0 and inflates the spread.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** Each final seed varies the initialization of the reservoir or GRU and the generated sequence (new input noise or initial conditions of the same process); the processes are synthetic, noise-free (NARMA-10, Mackey-Glass, Lorenz) or random (memory), so the result does not carry to real sequences. The tuning seeds vary the initialization only, on one tuning sequence with its fixed train/validation/test split.
- **Tuning.** 12 independent draws per (task, arm), 3 tuning seeds each. The arms tune **4 (ESN), 5 (deep ESN) and 3 (GRU)** hyperparameters: an extra tuned hyperparameter favors the deep ESN, and this is flagged, not corrected. Hyperparameters are tuned on the tuning sequence, not on each final sequence.
- **Scope.** A 300-unit reservoir (single or 3x100) against a hidden-64 GRU trained for only 1 500 steps with windows of 100; four tasks; conclusions apply to this setting only, not to a GRU trained to convergence, to other sizes or to real sequences. A GRU with a larger budget could change the comparison.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.

### 3.5 Findings registered
- **F-084 (mixed):** the trained GRU is better than the deep ESN on NARMA-10 (ratio 4.10, CI [2.17, 7.73], Holm p = 0.0033) and Lorenz (3.58, CI [2.49, 5.14], Holm p = 0.0002), as in version 1 (3.63 and 2.74).
- **F-085 (negative):** the deep ESN's advantage over the GRU on Mackey-Glass does not replicate (0.87, CI [0.53, 1.43], inconclusive, against 0.60 in v1); revises F-046.
- **F-086 (mixed):** deep against single reservoir: Mackey-Glass advantage replicates (0.39, Holm p = 0.012); Lorenz (0.93, Holm p = 0.076) and NARMA-10 (0.98) differences are not shown; revises F-047.

## 4. Paper draft

**Abstract.** Version 1 compared a 3 x 100-unit deep echo state network with a hidden-64 GRU on four synthetic sequence tasks, with one fixed sequence per task, and found the deep reservoir better on Mackey-Glass (ratio 0.60) and worse on NARMA-10 and Lorenz. With a new sequence for every seed, independent tuning draws and three tuning seeds, the GRU's wins on NARMA-10 (4.10) and Lorenz (3.58) hold, but the Mackey-Glass advantage becomes inconclusive (0.87, CI [0.53, 1.43]) and the depth gains on Lorenz and NARMA-10 are no longer shown. Version 1 is not replicated: 4 of 8 verdicts agree.

**Discussion.** Intervals computed on one fixed sequence per task describe only initialization variance; letting the data vary widened them enough to turn two of the three "deep reservoir better" results into inconclusive ones, while the large GRU advantages survived. Part of version 1's apparent depth benefit was therefore variation specific to its one sequence.

**Conclusion.** For small synthetic sequence tasks, a trained GRU is the safer choice on NARMA-10 and Lorenz; a deep reservoir is a cheap option on Mackey-Glass but its edge over a GRU is not established. Sequence-level variation should be part of any such comparison.

## 5. Relevance score

Both dates: 2026-12-23. ERS = **2.18** (N 1.0, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.5, C 2.5). Re-scored on 2026-12-27 (was 2.25): A applicability 2.0 to 1.5.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Deep ESN against gated RNN comparisons exist, including on Mackey-Glass and Lorenz-63 (Gallicchio et al., arXiv:1812.11527; a comparative study of gated RNNs and reservoirs on chaotic series; a 2025 deep residual ESN paper); none found with a new sequence per seed and equal tuning (2026-12-23, snippet-level, absence not proven). This is also a revision of our own E000018. |
| E evidence | 3.5 | 10 seeds per arm and task, each on its own generated sequence, 12 independent trials with 3 tuning seeds, Holm over 8 and TOST. Two effects are large and supported (GRU better on NARMA-10, ratio 4.10 with CI [2.17, 7.73], and on Lorenz, 3.58 with CI [2.49, 5.14]) and one depth effect is supported (Mackey-Glass 0.39), but 4 of 8 verdicts are inconclusive, 4 of 8 agree with v1, 3 of 120 final runs diverged and the tasks are synthetic. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 260fe65), generators deterministic from seeds, no download, about 2.2 h on one consumer GPU shared with other jobs; not run from a clean clone, GRU not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 1.5 | Practical message limited to small synthetic sequence tasks: a trained GRU beats small reservoirs on NARMA-10 and Lorenz, and the deep reservoir's lead on Mackey-Glass over a GRU is not reliable. Re-scored on 2026-12-27 from 2.0 to 1.5: version 1 is not replicated and the message is limited to small synthetic sequence tasks, with the deep reservoir's lead on Mackey-Glass not reliable, so the guidance is narrower than in version 1. |
| C timeliness | 2.5 | Reservoir computing and echo state networks are active but specialised topics; recurrent baselines such as the GRU are well established. |

Search queries: "deep echo state network versus GRU NARMA Mackey-Glass Lorenz forecasting equal tuning budget"; "reservoir computing replication study multiple generated sequences gated recurrent network baseline training budget".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000014-r2 | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.18 |
| E000015 | 0.5 | 4.0 | 2.5 | 3 | 1.25 | 3.0 | 3.5 | 2.43 |
| E000016 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 1.0 | 3.0 | 2.20 |
| E000017 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.0 | 2.35 |
| E000018 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.25 |
| **E000018-r2 (this)** | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.18 |

- WARN: T: justification text identical to E000015  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000018.
