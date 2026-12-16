"""Margin-sensitivity and leave-one-cohort-out checks reported in the paper (Sections V-B and V-C).

Reads the per-cohort contrasts written by markov_blanket_qsvm_study.ipynb and re-pools them with
DerSimonian-Laird random effects, exactly as the notebook's pooled tables do. No model is refitted.

    python robustness_checks.py            # reads results/, writes results/robustness/

Outputs
    results/robustness/margin_sensitivity.csv    pooled TOST p at margins of 0.5, 1 and 2 points
    results/robustness/leave_one_cohort_out.csv  every pooled estimate with one cohort left out
Differences and confidence limits are in points of balanced accuracy.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = os.path.join(RESULTS, "robustness")


def pool(diff, se, margin=0.01):
    """DerSimonian-Laird random-effects pooling with a z-based TOST at +/- margin."""
    d = np.asarray(diff, float)
    v = np.asarray(se, float) ** 2
    w = 1 / v
    k = len(d)
    fixed = (w * d).sum() / w.sum()
    Q = (w * (d - fixed) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    mu = (ws * d).sum() / ws.sum()
    s = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    p = 2 * stats.norm.sf(abs(mu / s))
    tost = max(stats.norm.sf((mu + margin) / s), stats.norm.cdf((mu - margin) / s))
    return dict(diff=mu, se=s, lo=mu - 1.96 * s, hi=mu + 1.96 * s, p=p, tost_p=tost, tau2=tau2, I2=I2, Q=Q)


def main():
    per_ds = pd.read_csv(os.path.join(RESULTS, "contrasts_per_dataset.csv"))
    per_ds_k = pd.read_csv(os.path.join(RESULTS, "contrasts_per_dataset_by_k.csv"))
    os.makedirs(OUT, exist_ok=True)

    q, c = "QSVM (reps=2, full)", "Classical SVM"
    kernel_rows = [f"HITON-PC: {q} − {c}", f"HITON-PC: {q} − {c} on [0,π]",
                   f"HITON-PC: QSVM (reps=1, full) − {c}", f"HITON-PC: QSVM (reps=2, linear) − {c}",
                   f"MMPC: {q} − {c}", f"IAMB: {q} − {c}", f"Inter-IAMB: {q} − {c}",
                   f"PCA: {q} − {c}", f"PCA: {q} − {c} on [0,π]",
                   f"PCA: QSVM (reps=1, full) − {c}", f"PCA: QSVM (reps=2, linear) − {c}"]

    # Margin sensitivity (Table IV)
    rows = []
    for con in kernel_rows:
        s = per_ds[per_ds.contrast == con]
        out = {"contrast": con}
        for m in (0.005, 0.01, 0.02):
            out[f"tost_{m * 100:g}"] = pool(s["diff"], s.se, m)["tost_p"]
        r = pool(s["diff"], s.se)
        out.update(diff=r["diff"] * 100, lo=r["lo"] * 100, hi=r["hi"] * 100, tau2=r["tau2"], Q=r["Q"])
        rows.append(out)
    margin = pd.DataFrame(rows)
    margin.to_csv(os.path.join(OUT, "margin_sensitivity.csv"), index=False)

    # Leave one cohort out
    rows = []
    for con in kernel_rows[:2] + [f"PCA: {q} − {c}"]:
        s = per_ds[per_ds.contrast == con]
        for ds in s.dataset:
            t = s[s.dataset != ds]
            r = pool(t["diff"], t.se)
            rows.append(dict(contrast=con, left_out=ds, diff=r["diff"] * 100, lo=r["lo"] * 100,
                             hi=r["hi"] * 100, tost_p=r["tost_p"], I2=r["I2"]))
    for model in (c, q):
        con = f"{model}: MMPC − PCA"
        s = per_ds_k[(per_ds_k.contrast == con) & (per_ds_k.k == 4)]
        for ds in s.dataset:
            t = s[s.dataset != ds]
            r = pool(t["diff"], t.se)
            rows.append(dict(contrast=con + " (k=4)", left_out=ds, diff=r["diff"] * 100, lo=r["lo"] * 100,
                             hi=r["hi"] * 100, p=r["p"], tost_p=r["tost_p"], I2=r["I2"]))
    loco = pd.DataFrame(rows)
    loco.to_csv(os.path.join(OUT, "leave_one_cohort_out.csv"), index=False)

    pd.set_option("display.width", 200)
    print(margin.round(4).to_string(index=False))
    print()
    print(loco.groupby("contrast")
              .agg(diff_min=("diff", "min"), diff_max=("diff", "max"), tost_p_max=("tost_p", "max"))
              .round(3).to_string())
    print(f"\nWritten to {OUT}/")


if __name__ == "__main__":
    main()
