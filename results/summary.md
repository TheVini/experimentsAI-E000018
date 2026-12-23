Test nRMSE per task and arm (median over 10 seeds; lower is better)

| Task | esn | desn | gru |
|---|---|---|---|
| narma10 | 0.4119 (s 0.1879; 2.5 s) | 0.4057 (s 0.1901; 1.2 s) | 0.0820 (s 0.2907; 41.2 s) |
| mackey_glass | 0.0169 (s 0.0032; 2.1 s) | 0.0055 (s 0.0098; 1.2 s) | 0.0069 (s 0.0006; 37.8 s) |
| lorenz | 0.4804 (s 0.0223; 2.0 s) | 0.4416 (s 0.0305; 1.3 s) | 0.1423 (s 0.0530; 37.6 s) |
| memory30 | 0.9435 (s 0.0042; 2.5 s) | 0.9442 (s 0.0786; 1.2 s) | 0.9194 (s 0.0987; 38.5 s) |

Ratio of test nRMSE, treatment / baseline (geometric; Holm over 8 comparisons; TOST margin ±10%)

| Pair | Task | median nRMSE (treat / base) | trained params (treat / base) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|---|---|
| desn_vs_gru | narma10 | 0.4057 / 0.0820 | 301 / 12929 | 4.10 [2.17, 7.73] | +2.19 | 0.0033 | 0.9996 | baseline better |
| desn_vs_gru | mackey_glass | 0.0055 / 0.0069 | 301 / 12929 | 0.87 [0.53, 1.43] | -0.28 | 1.0000 | 0.5751 | inconclusive |
| desn_vs_gru | lorenz | 0.4416 / 0.1423 | 301 / 13313 | 3.58 [2.49, 5.14] | +3.54 | 0.0002 | 1.0000 | baseline better |
| desn_vs_gru | memory30 | 0.9442 / 0.9194 | 301 / 12929 | 0.96 [0.88, 1.05] | -0.40 | 1.0000 | 0.0912 | inconclusive |
| desn_vs_esn | narma10 | 0.4057 / 0.4119 | 301 / 301 | 0.98 [0.75, 1.29] | -0.05 | 1.0000 | 0.2720 | inconclusive |
| desn_vs_esn | mackey_glass | 0.0055 / 0.0169 | 301 / 301 | 0.39 [0.24, 0.66] | -1.79 | 0.0124 | 0.9979 | treatment better |
| desn_vs_esn | lorenz | 0.4416 / 0.4804 | 301 / 301 | 0.93 [0.88, 0.98] | -1.22 | 0.0759 | 0.1610 | inconclusive |
| desn_vs_esn | memory30 | 0.9442 / 0.9435 | 301 / 301 | 0.96 [0.90, 1.03] | -0.59 | 0.8641 | 0.0333 | equivalent |
