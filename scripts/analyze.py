"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/ratio.png.
Per task and pair: log(test nRMSE), Welch, Cohen's d (pooled SD on log), TOST margin ln 1.10. Holm over all 8 comparisons."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA = 0.05
MARGIN = math.log(1.10)
TASKS = ["narma10", "mackey_glass", "lorenz", "memory30"]
PAIRS = [("desn", "gru"), ("desn", "esn")]          # (treatment, baseline); ratio = treatment / baseline


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_tost = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp,
            "p_raw": p, "p_tost": p_tost, "equivalent": bool(p_tost < ALPHA), "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    rows = []
    for tr, ba in PAIRS:
        for t in TASKS:
            if not (list((RES / "final").glob(f"{t}_{tr}_seed*.json")) and list((RES / "final").glob(f"{t}_{ba}_seed*.json"))):
                continue
            a, b = load(t, tr), load(t, ba)
            r = compare(a, b)
            r.update({"task": t, "pair": f"{tr}_vs_{ba}", "median_treatment": float(np.median(a)), "median_baseline": float(np.median(b)),
                      "params_treatment": int(load(t, tr, "params")[0]), "params_baseline": int(load(t, ba, "params")[0]),
                      "sec_treatment": float(load(t, tr, "train_seconds").mean()), "sec_baseline": float(load(t, ba, "train_seconds").mean()),
                      "diverged": int(load(t, tr, "diverged").sum() + load(t, ba, "diverged").sum())})
            rows.append(r)
    for r, ph in zip(rows, holm(np.array([r["p_raw"] for r in rows]))):
        r["p_holm"] = float(ph)
        r["verdict"] = (("treatment better" if r["ratio"] < 1 else "baseline better") if (r["p_holm"] < ALPHA and r["beyond_margin"])
                        else ("equivalent" if r["equivalent"] else "inconclusive"))
    lines = [f"Test nRMSE per task and arm (median over 10 seeds; lower is better)", "", "| Task | " + " | ".join(["esn", "desn", "gru"]) + " |", "|---|---|---|---|"]
    arm_med = {}
    for t in TASKS:
        cells = []
        for a in ["esn", "desn", "gru"]:
            x = load(t, a)
            arm_med[f"{t}_{a}"] = {"median": float(np.median(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)), "sec": float(load(t, a, "train_seconds").mean()),
                                   "params": int(load(t, a, "params")[0]), "diverged": int(load(t, a, "diverged").sum())}
            cells.append(f"{np.median(x):.4f} (s {x.std(ddof=1):.4f}; {arm_med[f'{t}_{a}']['sec']:.1f} s)")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines += ["", f"Ratio of test nRMSE, treatment / baseline (geometric; Holm over {len(rows)} comparisons; TOST margin ±10%)", "",
              "| Pair | Task | median nRMSE (treat / base) | trained params (treat / base) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['pair']} | {r['task']} | {r['median_treatment']:.4f} / {r['median_baseline']:.4f} | {r['params_treatment']} / {r['params_baseline']} | "
                     f"{r['ratio']:.2f} [{r['ratio_ci95'][0]:.2f}, {r['ratio_ci95'][1]:.2f}] | {r['cohens_d']:+.2f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {r['verdict']} |")
    tune = {}
    for p in (RES / "tune").glob("*_trial*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        tune.setdefault(f"{j['task']}_{j['arm']}", []).append(j["val_nrmse"])
    out = {"margin_ratio": 1.10, "comparisons": rows, "arms": arm_med,
           "tuning": {k: {"best_val": min(v), "median_val": float(np.median(v)), "trials": len(v)} for k, v in sorted(tune.items())}}
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.35
    for k, (tr, ba) in enumerate(PAIRS):
        rr = [r for r in rows if r["pair"] == f"{tr}_vs_{ba}"]
        ax.bar(np.arange(len(rr)) + k * w, [r["ratio"] for r in rr], w, label=f"{tr}/{ba}")
    ax.set_xticks(np.arange(len(TASKS)) + w / 2); ax.set_xticklabels(TASKS); ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.legend()
    ax.set_ylabel("test nRMSE ratio")
    fig.tight_layout(); fig.savefig(RES / "ratio.png", dpi=150)


if __name__ == "__main__":
    main()
