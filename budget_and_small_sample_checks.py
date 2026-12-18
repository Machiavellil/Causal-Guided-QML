"""Equal-budget and small-sample checks (reviewer round 2).

1. Equal tuning budget. The QSVM searched 10 bandwidths (140 settings), the RBF SVM 9 (126). Each split's
   sweep file stores, for every bandwidth, the best inner-CV score over C and class weight and the test score
   at that bandwidth, and the notebook picks the bandwidth with the highest inner score (first in grid order on
   a tie). So a QSVM restricted to 9 bandwidths can be re-selected exactly, without refitting. We drop each of
   the 10 bandwidths in turn and recompute every kernel contrast.
2. Hartung-Knapp. Every pooled contrast is re-pooled with the Hartung-Knapp variance and t(5) intervals, both
   as published (HK) and in the conservative form that does not let the scaling factor fall below 1 (mHK).
   For the Markov-blanket vs PCA contrasts at each k, Holm correction across k is recomputed with HK p-values.

    python budget_and_small_sample_checks.py      # reads all_fold_results.csv and results/, writes results/robustness/
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(ROOT, "results", "robustness")
MARGIN = 0.01
KEYS = ["dataset", "repeat", "fold", "k", "method", "model"]
C, QS = "Classical SVM", ["QSVM (reps=2, full)", "QSVM (reps=1, full)", "QSVM (reps=2, linear)"]
Q = QS[0]
QSVM_GAMMAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
K_LIST = [2, 4, 6, 8, 10, 12, 14]
MB = ["HITON-PC", "MMPC", "IAMB", "Inter-IAMB"]

KERNEL = {}
for meth in ["HITON-PC", "PCA"]:
    for q in QS:
        KERNEL[f"{meth}: {q} − {C}"] = (meth, q, C)
    KERNEL[f"{meth}: {Q} − {C} on [0,π]"] = (meth, Q, C + ", [0,π] input")
for mb in ["MMPC", "IAMB", "Inter-IAMB"]:
    KERNEL[f"{mb}: {Q} − {C}"] = (mb, Q, C)


def corrected_se(d, ntr, nte):
    return np.sqrt((1 / len(d) + nte / ntr) * np.var(d, ddof=1))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j])); a[j] = run
    return a


def pool(diff, se, m=MARGIN):
    """DerSimonian-Laird (normal, as in the paper) plus Hartung-Knapp (HK) and modified HK (mHK), t(k-1)."""
    d = np.asarray(diff, float); v = np.maximum(np.asarray(se, float), 1e-6) ** 2; w = 1 / v; k = len(d)
    fixed = (w * d).sum() / w.sum(); Qs = (w * (d - fixed) ** 2).sum(); c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Qs - (k - 1)) / c); ws = 1 / (v + tau2); mu = (ws * d).sum() / ws.sum(); s = np.sqrt(1 / ws.sum())
    out = dict(diff=mu * 100, lo=(mu - 1.96 * s) * 100, hi=(mu + 1.96 * s) * 100, p=2 * stats.norm.sf(abs(mu / s)),
               tost_p=max(stats.norm.sf((mu + m) / s), stats.norm.cdf((mu - m) / s)), tau2=tau2, Q=Qs)
    q = (ws * (d - mu) ** 2).sum() / (k - 1); tc = stats.t.ppf(0.975, k - 1)
    out["hk_scale"] = q
    for tag, qq in [("hk", q), ("mhk", max(1.0, q))]:
        sh = np.sqrt(qq / ws.sum())
        out.update({f"{tag}_lo": (mu - tc * sh) * 100, f"{tag}_hi": (mu + tc * sh) * 100,
                    f"{tag}_p": 2 * stats.t.sf(abs(mu / sh), k - 1),
                    f"{tag}_tost_p": max(stats.t.sf((mu + m) / sh, k - 1), stats.t.cdf((mu - m) / sh, k - 1))})
    return out


def kernel_table(res):
    """Per-cohort kernel contrasts averaged over k (as contrasts_per_dataset.csv), pooled over cohorts."""
    piv = res.pivot_table(index=["dataset", "repeat", "fold", "k"], columns=["method", "model"], values="balanced_accuracy")
    rows = []
    for gse in sorted(res.dataset.unique()):
        sub = res[res.dataset == gse]; ntr, nte = sub.n_train.mean(), sub.n_test.mean(); P = piv.loc[gse]
        for name, (meth, a, b) in KERNEL.items():
            d = (P[(meth, a)] - P[(meth, b)]).dropna().unstack("k").mean(axis=1)
            rows.append(dict(dataset=gse, contrast=name, diff=d.mean(), se=corrected_se(d, ntr, nte)))
    per_ds = pd.DataFrame(rows)
    return per_ds, pd.DataFrame([dict(contrast=c, **pool(g["diff"], g.se)) for c, g in per_ds.groupby("contrast", sort=False)])


def feature_table(res):
    """Markov-blanket minus PCA at each k, pooled, with Holm across k for DL, HK and mHK p-values."""
    piv = res.pivot_table(index=["dataset", "repeat", "fold", "k"], columns=["method", "model"], values="balanced_accuracy")
    rows = []
    for model in [C, Q]:
        for mb in MB:
            for k in K_LIST:
                dd, ss = [], []
                for gse in sorted(res.dataset.unique()):
                    sub = res[res.dataset == gse]; P = piv.loc[gse]
                    d = (P[(mb, model)] - P[("PCA", model)]).dropna().xs(k, level="k")
                    dd.append(d.mean()); ss.append(corrected_se(d, sub.n_train.mean(), sub.n_test.mean()))
                rows.append(dict(contrast=f"{model}: {mb} − PCA", k=k, **pool(dd, ss)))
    T = pd.DataFrame(rows)
    for col in ["p", "hk_p", "mhk_p"]:
        T[col + "_holm"] = T.groupby("contrast")[col].transform(lambda s: holm(s.values))
    return T


def main():
    os.makedirs(OUT, exist_ok=True)
    F = pd.read_csv(os.path.join(ROOT, "all_fold_results.csv"))
    res0 = F[F.method != "All filtered genes"].copy()

    # Sanity check: the rebuilt per-cohort contrasts equal the notebook's
    per_ds, base = kernel_table(res0)
    ref = pd.read_csv(os.path.join(ROOT, "results", "contrasts_per_dataset.csv")).merge(per_ds, on=["dataset", "contrast"])
    assert (ref.diff_x - ref.diff_y).abs().max() < 1e-9 and (ref.se_x - ref.se_y).abs().max() < 1e-9

    # 2. Hartung-Knapp
    base.to_csv(os.path.join(OUT, "hartung_knapp_kernel.csv"), index=False)
    feat = feature_table(res0)
    feat.to_csv(os.path.join(OUT, "hartung_knapp_mb_vs_pca_by_k.csv"), index=False)

    # 1. Equal budget: drop each QSVM bandwidth in turn
    sw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", "GSE*", "splits", "*_sweep.csv")))],
                   ignore_index=True)
    sw["order"] = sw.groupby(KEYS).cumcount()                     # rows are written in grid order
    sq = sw[sw.model.isin(QS)]
    pub = res0[res0.model.isin(QS)].set_index(KEYS)
    variants = []
    for g in QSVM_GAMMAS:
        t = sq[~np.isclose(sq.gamma, g)].sort_values(KEYS + ["order"])
        best = t.loc[t.groupby(KEYS)["inner_score"].idxmax()].set_index(KEYS)
        p = pub.loc[pub.index.intersection(best.index)]
        dropped = np.isclose(p.gamma, g)                          # only these folds change
        res = res0.set_index(KEYS)
        res.loc[p.index, "balanced_accuracy"] = p.balanced_accuracy.where(~dropped, best.loc[p.index, "test_ba"]).values
        _, T = kernel_table(res.reset_index())
        T.insert(0, "dropped_gamma", g); T["share_of_fits_reselected"] = dropped.mean()
        variants.append(T)
        feat_g = feature_table(res.reset_index()).query("k == 4")
        feat_g.insert(0, "dropped_gamma", g); variants.append(feat_g.assign(contrast=lambda x: x.contrast + " (k=4)"))
    EB = pd.concat(variants, ignore_index=True)
    EB.to_csv(os.path.join(OUT, "equal_budget_drop_one_gamma.csv"), index=False)
    summary = EB.groupby("contrast", sort=False).agg(
        diff_min=("diff", "min"), diff_max=("diff", "max"), lo_min=("lo", "min"), hi_max=("hi", "max"),
        tost_p_max=("tost_p", "max"), mhk_tost_p_max=("mhk_tost_p", "max"), p_holm_min=("p_holm", "min"), p_holm_max=("p_holm", "max"))
    summary.to_csv(os.path.join(OUT, "equal_budget_summary.csv"))

    pd.set_option("display.width", 220)
    print("Hartung-Knapp, kernel contrasts (points):")
    print(base[["contrast", "diff", "lo", "hi", "tost_p", "mhk_lo", "mhk_hi", "mhk_tost_p"]].round(3).to_string(index=False))
    print("\nMB - PCA at k = 4, Holm across k:")
    print(feat.query("k == 4")[["contrast", "diff", "p_holm", "hk_p_holm", "mhk_p_holm"]].round(3).to_string(index=False))
    print("\nEqual budget (126 QSVM settings), range over the 10 dropped bandwidths:")
    print(summary.round(3).to_string())
    print(f"\nWritten to {OUT}/")


if __name__ == "__main__":
    main()
