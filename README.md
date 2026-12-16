# Pipeline F, revised study: HITON-PC vs. PCA with classical and quantum-kernel SVMs (GSE33000)

`pipeline_f_v2_revised_study.ipynb` is the revised version of `pipeline_f_causal_vs_pca_study.ipynb`.
It keeps everything from the original design: the same data, the same 5 × 5 repeated CV splits (seeds 42–46),
the same DEG filter, the same HITON-PC code, the same tuning protocol and the same corrected t-tests.
It adds the analyses reviewers will ask for, listed one by one below.

> **Status:** the notebook runs end to end on synthetic data (`SMOKE_TEST = True`, about 30 seconds).
> It has **not** been run on GSE33000 yet, because the data couldn't be downloaded in the environment where
> it was written. Every number in your paper must come from your own full run.

---

## 1. Quick start

```bash
pip install numpy scipy pandas scikit-learn matplotlib causal-learn "kagglehub[pandas-datasets]"
pip install qiskit          # optional: only used to cross-check the quantum kernel
```

1. Open the notebook and run it as it is. `SMOKE_TEST = True` uses a small synthetic dataset and tiny grids.
   This checks that your environment works. It writes files that start with `smoke_`.
2. In §1, set `SMOKE_TEST = False` and run everything again. This is the real study.
3. Optional, but recommended for the paper: download the GEO files described in §3 below, set
   `GEO_SERIES_MATRIX_PATH` and `GPL_ANNOTATION_PATH`, and rerun. This gives you covariates, probe IDs and
   the DUX4 annotation.
4. Optional: prepare an external cohort (§9 below) and set `EXTERNAL_COHORT_PATH`.

**Resuming.** Results are saved row by row. If the run stops, just rerun the §8 cell (or the whole
notebook) and it continues where it left off. If you change any design setting in §1, delete the
`pipeline_f_v2_*` output files first.

**Runtime.** These were measured on a 2-core machine with 467 samples. One QSVM arm (10 γ values plus
diagnostics) takes about 7 s at k = 12, 15 s at k = 14 and 50 s at k = 16 for `reps=2`. A classical arm
takes about 4 s. With every option on, that comes to about 20 minutes per split, so **7–9 hours for
25 splits**. The confounding rerun adds roughly 1 more hour. Your original run took 106 minutes on your
machine for a smaller design, so plan an overnight run. Ways to cut the time:

| Setting | Effect |
|---|---|
| `QUANTUM_FOR_BASELINES = False` | No QSVM for the five baselines; saves about 40% at k = 14–16 |
| Remove `"QSVM (reps=2, linear)"` from `QSVM_CONFIGS` | Saves about 15% |
| `K_LIST = [2, 4, 8, 12, 16]` | Fewer sizes |
| `RUN_CONFOUNDING = False` on a first pass | Run §16 later; it reuses the same splits |

---

## 2. What changed, issue by issue

### 2.1 The feature map was too shallow → `reps = 2` is now the primary QSVM (§5)

**Problem.** A one-layer ZZ map is a diagonal phase applied to |+⟩ⁿ. Havlíček et al. (2019) used two
layers because they conjectured that kernels from circuits with two Hadamard layers are hard to estimate
classically. A one-layer map doesn't even come with that conjecture.

**What the notebook does now.** It uses a new statevector simulator that supports any number of
repetitions and any entanglement pattern:

| Model name | Map | Role |
|---|---|---|
| `QSVM (reps=2, full)` | 2 repetitions, all pairs entangled (Qiskit default) | **Primary** |
| `QSVM (reps=1, full)` | The original study's map | Continuity with the first report |
| `QSVM (reps=2, linear)` | 2 repetitions, nearest-neighbour chain | Hardware-friendly variant |

The kernel code is checked inside the notebook in two ways:
- at `reps=1` it reproduces your original closed-form kernel to about 1e-7;
- for `reps=1` and `reps=2`, with full and linear entanglement, it matches Qiskit's `zz_feature_map`
  statevectors.

`entangling_pairs()` also accepts an explicit list of (i, j) edges. That's the hook for the
causal-graph qubit-layout study later.

### 2.2 The bandwidth search hit the edge of the grid → wider grid and a full γ sweep (§1, §11)

- The quantum grid is now `QSVM_GAMMAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]`.
  The original grid started at 0.01. The RBF grid also gained one value at each end.
- γ is now searched one value at a time. For each γ the notebook records the inner-CV score, and the test
  score using that γ's best C. The final model is **still chosen on the inner-CV score only**, so the
  evaluation stays unbiased. The per-γ test scores are descriptive.
- §9 prints the share of fits that still chose the smallest γ. If that share is above 20%, extend the grid
  further down.
- **Figure `*_fig_gamma_sweep.png`:** balanced accuracy against γ for each QSVM, with the tuned classical
  SVM shown as a band. If accuracy drops as γ rises into the regime where the quantum kernel stops looking
  Gaussian, **this is your central figure**.

### 2.3 "Behaves classically" is now measured (§6, §12)

For every fold, k, feature method, QSVM model and γ, the notebook computes the following on the training
Gram matrix. Results go to `*_kernel_diagnostics.csv`.

| Column | Meaning | Reference |
|---|---|---|
| `offdiag_mean`, `offdiag_var` | Mean and variance of kernel values between different samples | Thanasilp et al. (2024) |
| `eff_dim_q`, `eff_dim_rbf` | Effective dimension (participation ratio of eigenvalues) of the quantum kernel and of the tuned RBF kernel | |
| `align_tuned_rbf` | Centered alignment between the quantum kernel and the tuned RBF kernel on the same [0, π] inputs | Cortes et al. (2012) |
| `align_best_rbf`, `best_rbf_gamma` | The Gaussian kernel (searched over 41 bandwidths) most similar to the quantum kernel, and how similar it is | |
| `g_cq_tuned_rbf`, `g_cq_best_rbf` | Geometric difference g(K_C ‖ K_Q) | Huang et al. (2021) |
| `kta_q`, `kta_rbf` | Centered kernel–target alignment (how well each kernel lines up with the labels) | |
| `spectrum_top20` | Top 20 normalised eigenvalues | |

`*_kernel_diagnostics_at_chosen_gamma.csv` keeps only the γ that inner CV actually chose.

**How to read them:**
- **Alignment with the best-matched RBF close to 1** at the chosen γ means the quantum Gram matrix is,
  for practical purposes, a Gaussian kernel. That's the measured version of the old Section 3.6.
- **g close to 1** means a classical kernel can match the quantum one for *any* labelling. Larger g leaves
  room for an advantage, though it doesn't guarantee one. g depends on the regulariser
  `GEOM_DIFF_LAMBDA` (default 1e-3): report the value you used, and ideally show that your conclusion
  holds at 1e-2 as well.
- **Low off-diagonal variance can mean two different things.** Check the mean to tell them apart:
  - at **small γ**, the mean is close to 1. Every sample looks almost the same, so the kernel is a slight
    perturbation of a constant. This is the "smooth, classical-like" regime.
  - at **large γ**, the mean is close to 0 (for an n-qubit kernel it heads toward about 2⁻ⁿ). This is
    exponential concentration.

  Don't call the small-γ case "concentration".

### 2.4 Formal equivalence testing (§10)

Every contrast now reports, alongside the corrected t-test:
- **TOST p-value:** two one-sided tests against ±`EQUIV_MARGIN`, using the same Nadeau–Bengio corrected
  standard error. TOST p < 0.05 means the difference is shown to lie inside the margin.
- **Bayesian correlated t-test** (Corani & Benavoli, 2015; Benavoli et al., 2017): posterior probabilities
  that the difference is below −m, inside the region of practical equivalence (ROPE), or above +m.

These are reported per k (with Holm correction) and averaged over k. They're saved to
`*_contrasts_by_k.csv` and `*_contrasts_averaged.csv`, and shown in a forest plot with the margin shaded
(`*_fig_contrasts.png`).

**Write in the paper:** "The ±0.01 equivalence margin was chosen after the initial analysis." It was.

### 2.5 Missing baselines (§4, §14)

Every method below goes through the same training-fold DEG filter and z-scoring, and is evaluated at every k:

| Method | How genes are chosen | What it tells you |
|---|---|---|
| `t-test top-k` | The k smallest Welch p-values (the first k of the DEG filter) | **The key comparison.** If HITON-PC doesn't beat this, the conditional-independence step adds no accuracy |
| `LASSO` | Order of entry along the L1 path (`enet_path` on the 0/1 label) | Standard sparse selector |
| `Elastic net` | Same, with `l1_ratio = 0.5` | Handles correlated genes better |
| `mRMR` | Greedy: highest F-statistic divided by mean absolute correlation with the genes already chosen | Relevance with low redundancy |
| `Random genes` | k random genes from the 1,500 filtered genes | Floor |
| Ceiling: `Logistic regression`, `Linear SVM` | All 1,500 filtered genes, tuned C | How much is lost by keeping only k features |

Baselines are run with the classical SVM and, if `QUANTUM_FOR_BASELINES = True`, with the primary QSVM.
Their contrasts appear in the "Baselines" and "Ceiling" families. Figure: `*_fig_baselines.png`.

**Notes.**
- LASSO and elastic net use a linear-probability path (regression on the 0/1 label). This is version-stable
  and common for ranking genes. If a reviewer asks, an L1-logistic path is a drop-in replacement.
- "Random genes" is drawn from the already filtered genes, so it measures the value of selection *beyond*
  the filter, not against all 39,280 probes.

### 2.6 Softer "causal" language and confounding (§16, §3)

**Language.** The method is now labelled **HITON-PC** everywhere, not "Causal FS". In the methods text it's
described as a "HITON-PC-style procedure that identifies a local predictive neighbourhood of the label;
we do not interpret it causally". Keep that wording in the paper, along with the implementation
differences already listed in your report: the backward step conditions on all selected genes, there's no
symmetry correction, the search stops at k genes, and the Fisher-z test is applied to a binary label.

**Confounding analysis (§16):**
1. **Cell-type marker scores** for neurons, astrocytes, oligodendrocytes, microglia and endothelial cells.
   Each score is the mean z-score of canonical markers, standardised with training-fold statistics. This is
   the marker-score approach of BRETIGEA (McKenzie et al., 2018). The notebook prints how each score
   differs between AD and controls.
2. **Classifiers with no genes at all**, using only the cell-type scores, only the covariates, or both.
   If composition alone reaches, say, 0.75 balanced accuracy, much of the "AD signature" is composition.
3. **HITON-PC rerun after regressing the cell-type scores (and covariates) out of every gene**, inside each
   training fold. The notebook compares accuracy before and after with paired tests, measures gene overlap
   (Jaccard), and lists which genes survive and whether they're cell-type markers. Output:
   `*_confound_results.csv`, `*_hiton_genes_adjusted_k*.csv`.

**Interpretation.** A drop after adjustment isn't a failure: it measures how much of the signal is
composition. Genes that are still selected after adjustment are the ones to discuss biologically.

**Covariates (§3).** Age, sex, PMI, pH, RIN, or whatever GEO provides, are used only if you supply the
series matrix (see §3 of this README). For the paper, a reference-based deconvolution (for example with a
single-nucleus reference) would be a stronger sensitivity analysis than marker scores.

### 2.7 Cleaner gene results (§15, §17)

- **IDs.** Every result row now stores the selected genes' column indices (`gene_idx`). Gene tables show
  the Kaggle label, a stable `col_#####` ID and, once GEO is matched, the **probe ID**.
- **Stability.** The Nogueira et al. (2018) index Φ (1 = the same genes in every fold, about 0 = random)
  and the mean pairwise Jaccard are computed for every selector and every k. Output:
  `*_selection_stability.csv`.
- **DUX4 / probe check (§17).** For the top HITON-PC genes and any DUX4 column, the notebook shows:
  - how many columns share the symbol
  - the expression level (percentile)
  - correlation with the neuronal score
  - the AUC of that probe on its own
  - the five columns it's most correlated with

  With the GPL table loaded, it also shows the full probe annotation (sequence, chromosome, gene
  assignments). Output: `*_probe_check.csv`, `*_probe_annotation.csv`.

  A "DUX4" probe that tracks neuronal genes, or has a weak or ambiguous annotation, should be reported as
  a probe ID, not interpreted as DUX4 biology.

### 2.8 External validation (§18)

The notebook includes the code, but you need the data. Because the platform differs, the trained model
isn't transferred. Instead:
1. HITON-PC is run once on all of GSE33000 at `K_HEADLINE`, which fixes the gene set (a t-test top-k set is
   also built for comparison);
2. in the external cohort, a new classical SVM and QSVM are trained and evaluated by repeated CV on those
   genes only;
3. `EXTERNAL_N_NULL_SETS` random gene sets of the same size give an empirical p-value.

Output: `*_external_results.csv`.

---

## 3. Optional GEO files (covariates, probe IDs, DUX4 annotation)

The Kaggle CSV has lost the probe IDs and the sample metadata. To recover them:

1. On the GEO page for **GSE33000** (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33000),
   download the **Series Matrix File** (`GSE33000_series_matrix.txt.gz`).
2. On the platform page for **GPL4372**, use **"Download full table"** to save the annotation as a text
   file. A `.soft` file also works.
3. Set the paths in §1:
   ```python
   GEO_SERIES_MATRIX_PATH = "GSE33000_series_matrix.txt.gz"
   GPL_ANNOTATION_PATH = "GPL4372_full_table.txt"
   ```

**How the matching works.** Each Kaggle sample is matched to its GEO sample by the Spearman correlation of
its whole profile, so it works even if the Kaggle values are on a different scale. The match must be
one-to-one with r ≥ 0.98. The notebook then checks that the Kaggle columns follow the GEO probe order
(median per-probe r ≥ 0.98) and assigns probe IDs. It also prints a cross-tabulation of GEO's disease status
against your labels. If any check fails, it says why and carries on without covariates or probe IDs.

**If the probe counts differ** (for example, the Kaggle uploader dropped some probes), the order check
can't be applied and the notebook stops matching. In that case, match by values, or ask the uploader how
the file was made.

---

## 4. External cohort format

The external cohort should be a CSV with one row per sample:
- one column per gene, named by gene symbol, already normalised and log-transformed;
- a label column (default name `label`) with 1 = AD and 0 = control.

Duplicate symbols are averaged. Natural choices:
- **AMP-AD RNA-seq: ROSMAP (DLPFC), Mayo (temporal cortex), MSBB (several regions).** These are available
  through Synapse after accepting a data use agreement. Use samples from a similar cortical region where
  possible, and harmonise the diagnosis definitions.
- **Another GEO series from the same brain bank (HBTRC):** check for donor overlap with GSE33000 first,
  because overlapping donors make it a non-independent test.

---

## 5. Output files (full run)

| File | Contents |
|---|---|
| `pipeline_f_v2_results.csv` | One row per split × k × method × model: all metrics, tuned settings, selected genes |
| `pipeline_f_v2_gamma_sweep.csv` | One row per γ for every arm: inner-CV score, test balanced accuracy, test AUC |
| `pipeline_f_v2_kernel_diagnostics.csv` | Kernel diagnostics for every γ (HITON-PC and PCA arms) |
| `pipeline_f_v2_kernel_diagnostics_at_chosen_gamma.csv` | The same, at the γ chosen by inner CV, averaged |
| `pipeline_f_v2_contrasts_by_k.csv`, `..._averaged.csv` | All paired contrasts: t-test, Holm, TOST, Bayesian probabilities |
| `pipeline_f_v2_selection_stability.csv` | Nogueira Φ and Jaccard per selector and k |
| `pipeline_f_v2_hiton_genes_k12.csv` | HITON-PC gene frequencies at the headline k, with IDs |
| `pipeline_f_v2_confound_results.csv`, `..._hiton_genes_adjusted_k12.csv` | Confounding analysis |
| `pipeline_f_v2_probe_check.csv`, `..._probe_annotation.csv` | Probe checks |
| `pipeline_f_v2_external_results.csv` | External validation |
| `pipeline_f_v2_fig_*.png` | Figures: γ sweep, kernel diagnostics, accuracy by k, contrast forest plot, baselines |
| `pipeline_f_v2_fs_cache.pkl` | Cached feature-selection paths (used when resuming) |

---

## 6. Things to report honestly in the paper

- The equivalence margin (±0.01) was chosen after the first run.
- The primary QSVM changed from `reps=1` to `reps=2` after the first analysis. Report both. They're both in
  the results.
- The headline size k = 12 was fixed before the first run. That hasn't changed.
- The quantum kernel is a noiseless, exact simulation: no shots and no hardware noise.
- HITON-PC is a modified, HITON-PC-style procedure, and the selection isn't a causal claim.
- Cell-type adjustment uses marker scores, not full deconvolution.

---

## 7. Tested with

Python 3.11+, numpy 2.5, scipy 1.18, pandas 3.0, scikit-learn 1.9, causal-learn 0.1.4.8, matplotlib 3.11,
qiskit 2.6 (optional). The code avoids version-specific APIs where it can. For example, the LASSO alpha grid
is built explicitly, and there are no `penalty=` arguments.

## References

- Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. *JMLR*, 18(77).
- Corani, G., & Benavoli, A. (2015). A Bayesian approach for comparing cross-validated algorithms on multiple data sets. *Machine Learning*, 100, 285–304.
- Cortes, C., Mohri, M., & Rostamizadeh, A. (2012). Algorithms for learning kernels based on centered alignment. *JMLR*, 13, 795–828.
- Havlíček, V., et al. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567, 209–212.
- Huang, H.-Y., et al. (2021). Power of data in quantum machine learning. *Nature Communications*, 12, 2631.
- McKenzie, A. T., et al. (2018). Brain cell type specific gene expression and co-expression network architectures. *Scientific Reports*, 8, 8868.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- Nogueira, S., Sechidis, K., & Brown, G. (2018). On the stability of feature selection algorithms. *JMLR*, 18(174).
- Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2024). Exponential concentration in quantum kernel methods. *Nature Communications*, 15, 5200.
