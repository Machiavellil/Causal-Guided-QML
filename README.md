# Feature Choice, Not Kernel Choice: A Multi-Cohort Evaluation Protocol for Quantum Kernels on Gene Expression

Code, per-fold results and statistical scripts for the paper by **Ahmed Hossam** and **Maha Metawei**.

The study asks two questions:

1. Does a quantum kernel improve the classification of gene-expression data once the evaluation is rigorous?
2. Does the choice of *which features to encode* matter more than the choice of kernel?

The model under test is a quantum support vector machine (QSVM) with a ZZ-feature-map fidelity kernel, computed by exact statevector simulation. It is compared with a tuned classical RBF SVM on six public microarray cohorts. Features (= qubits, k = 2, 4, …, 14) come from four Markov-blanket algorithms (HITON-PC, MMPC, IAMB, Inter-IAMB) or from PCA.

## Main findings

- **Single folds mislead.** Individual test folds show apparent quantum advantages of up to 18 points of balanced accuracy, but the classical kernel wins by similar margins just as often.
- **Under the protocol, the kernels are equivalent.** Pooled over six cohorts with HITON-PC features, the primary QSVM differs from the same-input RBF SVM by −0.10 points (95% CI −0.56 to +0.37; TOST p < 0.001 at ±1 point) and from the standard RBF SVM by −0.26 points (−0.85 to +0.34; TOST p = 0.007).
- **Kernel diagnostics explain why.** The QSVM is competitive only at small bandwidths, where its kernel behaves like a classical smooth kernel.
- **Feature choice matters more than kernel choice, but only at 2–4 qubits.** There, Markov-blanket methods lead PCA by 1.0–3.3 points. The largest gain, MMPC with the classical SVM at k = 4 (+3.3 points), survives Holm correction with DerSimonian–Laird pooling but not with the Hartung–Knapp interval, so it is suggestive. Averaged over all k, no method differs significantly from PCA.
- **Robustness.** The kernel equivalence survives leaving any cohort out, an equal tuning budget for both kernels, Hartung–Knapp pooling, changing the undersampling seed, using all samples of GSE25066, and fitting the preprocessing inside each training fold.

The conclusions are limited to these microarray cohorts, ZZ feature maps up to 14 qubits and noiseless exact simulation.

## Evaluation protocol

The paper proposes six items that a claim of quantum advantage on omics data should report:

| | Report | Guards against |
|---|---|---|
| P1 | A classical kernel tuned with the same budget, on the same features and input encoding | Crediting the quantum kernel for better tuning, features or scaling |
| P2 | Repeated, paired cross-validation with a corrected resampled test | Single-split noise |
| P3 | An equivalence test (TOST) with a margin set in advance, and its sensitivity to the margin | Reading "no significant difference" as "no difference" |
| P4 | Several cohorts, pooled with random effects; heterogeneity and leave-one-cohort-out results | A result that holds for one dataset only |
| P5 | A bandwidth sweep with concentration diagnostics | A truncated search; an untested mechanism |
| P6 | Feature-selection baselines, a confounding check and an external cohort | Signal from the encoding step, confounders or one cohort |

## Datasets

All cohorts are public on GEO. The notebook downloads the series matrices and platform annotations itself.

| Cohort | Task | Tissue | Platform | n before (pos/neg) | n after balancing |
|---|---|---|---|---|---|
| GSE132903 | Alzheimer's disease vs control | Brain | GPL10558 | 97/98 | 97/97 |
| GSE37250 | Active vs latent tuberculosis | Blood | GPL10558 | 195/167 | 167/167 |
| GSE63060 | Alzheimer's disease vs control | Blood | GPL6947 | 145/104 | 104/104 |
| GSE63061 | Alzheimer's disease vs control | Blood | GPL10558 | 139/134 | 134/134 |
| GSE25066 | Breast cancer pCR vs residual disease | Tumour | GPL96 | 99/389 | 99/99 |
| GSE99039 | Parkinson's disease vs control | Blood | GPL570 | 205/233 | 205/205 |

GSE33000 is still listed in the notebook's dataset table but is not in the paper. Its labels sit in the second channel of a two-colour array, which the loader did not read at the time of the run.

## Repository contents

| Path | What it is |
|---|---|
| `markov_blanket_qsvm_study.ipynb` | The full study: settings, GEO download and preprocessing, feature selection, quantum kernel (statevector simulator), kernel diagnostics, cross-validation, statistics, figures, confounding, external validation, probe check |
| `gse25066_balancing_check.ipynb` | The targeted check for undersampling and preprocessing leakage (paper, Section V-C and Table V) |
| `robustness_checks.py` | Margin sensitivity (Table IV) and leave-one-cohort-out pooling, recomputed from the saved contrasts |
| `budget_and_small_sample_checks.py` | Equal tuning budget (QSVM re-selected with each of its 10 bandwidths removed, 126 settings) and Hartung–Knapp pooling, from the saved sweeps and fold results |
| `all_fold_results.csv` | Every outer-fold result: cohort, repeat, fold, k, feature method, model, chosen hyperparameters and metrics |
| `results/<GSE>/splits/` | Per-split results, bandwidth sweeps and kernel diagnostics |
| `results/GSE132903/confound/` | Confounding analysis (cell-type composition) |
| `results/GSE25066/balancing_check/` | Per-fold results of the six data versions in the GSE25066 check, and `balancing_check_summary.csv` |
| `results/robustness/` | Output of `robustness_checks.py` |
| `results/contrasts_*.csv` | Per-cohort and pooled contrasts, overall and per k: difference, standard error, 95% CI, p and TOST p; per-cohort files add the Bayesian ROPE probability (overall) or Holm-adjusted p (per k), pooled files add τ² and I² |
| `results/selected_features.csv`, `selection_*.csv`, `pca_loadings.csv` | Which genes each method chose, overlap between methods, Nogueira stability |
| `results/kernel_diagnostics_at_chosen_gamma.csv` | Off-diagonal mean and variance, kernel alignment, effective dimension and geometric difference |
| `results/confounding_*.csv`, `external_validation.csv`, `probe_check.csv` | Supplementary analyses (paper, Section V-F) |
| `results/fig*.png` | Figures written by the notebook |

Not included, because they are regenerated: `geo_cache/` (raw GEO downloads, several over GitHub's 100 MB limit) and `results/<GSE>/data.npz` (preprocessed matrices).

## Reproducing the results

The analysis ran in Python 3.10.9. Install the tested versions:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Main study.** Open `markov_blanket_qsvm_study.ipynb` and run all cells. On the first run it downloads about 600 MB from GEO into `geo_cache/`. Each cohort takes 26–39 minutes on 8 CPU workers (`N_JOBS` in §1). Results are saved per split, so an interrupted run resumes where it stopped.
2. **Robustness checks.** `python robustness_checks.py` and `python budget_and_small_sample_checks.py` re-pool the saved results in seconds (no refitting) and write `results/robustness/`.
3. **GSE25066 check.** Run `gse25066_balancing_check.ipynb` from the repository root after step 1. It reuses the main notebook's code and data, and its first variant must reproduce the published per-fold rows. In our rerun, 834 of 840 rows matched exactly; the other 6 are QSVM fits at large C that differ by 1–3 test samples (floating-point effect). It takes about 12–14 minutes per undersampled variant and 26 minutes for all samples.

To check the statistics without rerunning any model, use the CSV files in `results/`: the paper's tables and figures are computed from them.

## Design and settings

All settings are in §1 of the notebook. The main ones:

| Setting | Value |
|---|---|
| Preprocessing (per cohort, before CV) | log2 where needed; drop probes with > 5% missing; median imputation; quantile normalisation; 20,000 most variable probes |
| Class balancing | Random undersampling of the larger class, seed 42; `class_weight` ∈ {None, balanced} also tuned |
| Outer CV | 3 × 5 repeated stratified CV; repeat r uses seed 42 + r |
| Inner CV | 5-fold, seed 42, balanced accuracy |
| Feature selection (inside each training fold) | t-test pre-filter to 1,500 genes; HITON-PC, MMPC, IAMB, Inter-IAMB (Fisher-z, α = 0.15, conditioning set ≤ 1) or PCA |
| Quantum kernel | ZZ feature map; primary 2 layers, full entanglement; also 1 layer and linear entanglement; input scaled to [0, π] times bandwidth γ |
| Tuning | C ∈ {0.1, 1, 3, 10, 30, 100, 300}; QSVM 10 values of γ (140 settings); RBF 9 values of γ (126 settings) |
| Classical baselines | Same-input RBF (on the [0, π] input) and standard RBF (on z-scored features) |
| Statistics | Nadeau–Bengio corrected t-test; TOST at ±1 point; DerSimonian–Laird pooling with a conservative Hartung–Knapp sensitivity check; Holm correction across k |

## Citation

If you use this code, please cite the paper (citation details will be added on publication):

> A. Hossam and M. Metawei, "Feature Choice, Not Kernel Choice: A Multi-Cohort Evaluation Protocol for Quantum Kernels on Gene Expression."

The GEO cohorts should be cited through their original publications, listed in the paper.
