# Methods Card: Classical Audit (`jaspAuditNeo` — Sampling, Estimation, Data & Algorithm Auditing)

> **Tier 2 Analysis Specification** — Maps QML options, Audit Risk Model equations, classical sampling plan search, record/monetary selection schemes, classical evaluation bounds and estimators, true-value estimation, Benford's Law, Simonsohn number bunching, algorithmic fairness parity tests, `@jasp.step` caching, tables, and Vega-Lite v6 plots across all 9 classical analyses in `jasp-audit` (`src/jasp_audit/`). For conjugate Bayesian audit models and the Bayesian extensions embedded inside Benford's Law and Fairness, see [AuditBayesian.md](AuditBayesian.md).

- **Module ID:** `jaspAuditNeo` (`jasp_audit`)
- **Analysis ID(s):** `auditClassicalWorkflow`, `auditClassicalPlanning`, `auditClassicalEvaluation`, `auditClassicalEstimation`, `auditSelection`, `auditClassicalBenfordsLaw`, `auditClassicalNumberBunching`, `auditClassicalFairness`, `auditClassicalFairnessWorkflow`
- **Python Source Files:** `src/jasp_audit/__init__.py`, `_common.py`, `sampling_options.py`, `_jfa_engine.py`, `_plots.py`, `workflow.py`, `planning.py`, `selection.py`, `evaluation.py`, `estimation.py`, `benfords_law.py`, `number_bunching.py`, `fairness.py`
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.moments` (`safe_mean`, `safe_std`, `safe_var`, `safe_mean_and_std`), `jasp_stats.quantiles` (`r_quantile` Type 7), `jasp_stats.correlations` (`safe_corrcoef_pair`) — see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02: Nonparametric, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md) — paired with the pure NumPy/SciPy `jfa` engine in `_jfa_engine.py` (`planning_classical`, `selection`, `evaluation`, `_stringer_bound`, `_classical_estimator_evaluation`, `evaluation_stratified`, `classical_estimation`, `digit_test`, `repeated_test`, `fairness_selection`, `model_fairness`). Embedded Bayesian plots in Benford's Law and Fairness additionally call `jaspbayes_rs.multinomial_bf`, `jaspbayes_rs.binomial_bf`, and `jaspbayes_rs.contingency_table_bf`.
- **Reference R Implementation:** `jaspAudit` + `jfa >= 0.7.5` (`planning`, `selection`, `evaluation`, `digit_test`, `repeated_test`, `fairness_selection`, `model_fairness`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Audit Risk Model & Classical Planning (`auditClassicalPlanning`, `auditClassicalWorkflow`)

Let $c \in (0, 1)$ be the target confidence level (`conf_level`), $M \in (0, 1)$ performance materiality (either relative `materiality_rel_val` or absolute `materiality_abs_val` divided by $N_{\mathrm{units}}$), $p_{\min}$ minimum precision (`min_precision_rel_val`), and $N = \lceil N_{\mathrm{units}} \rceil$ the integer population size. Under the Audit Risk Model (`compute_audit_risk_model`, defaults `high = 1.0`, `medium = (0.63, 0.52, 0.50)`, `low = (0.40, 0.34, 0.25)`):

```math
\mathrm{AR} = 1 - c = \mathrm{IR} \cdot \mathrm{CR} \cdot \mathrm{CAR} \cdot \mathrm{DR},
\qquad
\mathrm{DR} = \frac{\mathrm{AR}}{\mathrm{IR} \cdot \mathrm{CR} \cdot \mathrm{CAR}},
\qquad
c_{\mathrm{eff}} =
\begin{cases}
1 - \mathrm{DR}, & \text{if materiality\_test = True}, \\
c, & \text{otherwise.}
\end{cases}
\tag{1}
```

Given expected misstatements $x(n) = e \cdot n$ (`expected_rel`) or fixed $x(n) = e$ (`expected_abs`), `planning_classical` searches the smallest $n \in \lbrace \text{by}, 2\cdot\text{by}, \dots, \text{max} \rbrace$ (exponential bracket + binary search with 5-step discrete-jump guard when `by == 1` and search limit $> 200$) such that $\mathrm{UB}(n, x) < M$ (if materiality objective) and $\mathrm{UB}(n, x) - x/n \le p_{\min}$ (if minimum precision objective), using upper bounds (`_classical_ub_mle`, `_hypergeom_ub`):

```math
\mathrm{UB}(n, x) =
\begin{cases}
\dfrac{F_{\mathrm{Gamma}}^{-1}(c_{\mathrm{eff}};\, x + 1,\, 1)}{n}, & \text{Poisson (poisson)}, \\[10pt]
F_{\mathrm{Beta}}^{-1}(c_{\mathrm{eff}};\, x + 1,\, n - x), & \text{Binomial (binomial, } 1 \text{ if } x \ge n\text{)}, \\[10pt]
\dfrac{1}{N}\min\!\lbrace K \in \lbrace \lfloor x \rfloor, \dots, N \rbrace : F_{\mathrm{Hyp}}(\lfloor x \rfloor;\, N, K, n) \le 1 - c_{\mathrm{eff}} \rbrace, & \text{Hypergeometric (hypergeometric),}
\end{cases}
\tag{2}
```

where hypergeometric materiality planning also verifies the exact discrete test $F_{\mathrm{Hyp}}(\lfloor x \rfloor; N, \lceil MN \rceil, n) \le 1 - c_{\mathrm{eff}}$.

---

### 1.2 Audit Sample Selection (`auditSelection`, `auditClassicalWorkflow`)

`selection` operates on either **record units** (`units = "items"`, unit mass $w_i = 1$, $N_{\mathrm{units}} = N_{\mathrm{items}}$) or **monetary units** (`units = "values"`, positive book values $w_i = \max(b_i, 0)$, $N_{\mathrm{units}} = \sum w_i$). Rows are ordered by ascending `rank` (`mergesort`), a seeded random permutation (`randomize = True`), or dataset order, forming cumulative mass $C_i = \sum_{j=1}^{i} w_j$ and interval $I = N_{\mathrm{units}} / n$:

- **Fixed Interval (`interval`):** Starting point $s \in \lbrace 1, \dots, \lfloor I \rfloor \rbrace$ (`randomStart` or `fixedStart`); picks the first item with $C_i \ge s + (j - 1) I$ for $j = 1, \dots, n$.
- **Cell (`cell`):** Draws $U_j \sim \mathrm{Uniform}(0, I)$ independently per cell and selects at $C_i \ge (j - 1) I + U_j$.
- **Random (`random`):** Simple random sampling without replacement for record units (with replacement if $n > N_{\mathrm{items}}$), or $n$ i.i.d. uniform draws $U_j \sim \mathrm{Uniform}(0, N_{\mathrm{units}})$ mapped via $C_i \ge U_j$ for MUS.
- **Modified Sieve (`sieve`, MUS only):** Draws $U_i \sim \mathrm{Uniform}(10^{-12}, 1)$ per item and selects the $n$ positive-valued items with smallest sieve ratios $R_i = U_i / w_i$.

Repeated selections of the same item increment its multiplicity `times` ($m_i \ge 1$). Monetary `interval` and `cell` sampling report Top/Bottom stratum summaries with certainty threshold $I$ (`interval`) or $2I$ (`cell`).

---

### 1.3 Classical Evaluation & Stratified Combination (`auditClassicalEvaluation`, `auditClassicalWorkflow`)

Let $n = \sum m_i$ be total sampled units, $x$ the number of misstated items, $t_i = (b_i - a_i) / b_i$ the item taint ($t_i \in \lbrace 0, 1 \rbrace$ for binary audit values), and $t = \sum m_i t_i$ total taint (`evaluation`):

- **Parametric Attribute / Taint Bounds (`poisson`, `binomial`, `hypergeometric`):** Point estimate $\hat{\theta} = t / n$. For `alternative = "less"`, upper bounds match Eq. `(2)` with $x \leftarrow t$ and $p$ values $F_{\mathrm{Gamma}}^{\mathrm{sf}}(nM; t + 1, 1)$, $F_{\mathrm{Beta}}^{\mathrm{sf}}(M; t + 1, n - t)$, and $F_{\mathrm{Hyp}}(\lfloor t \rfloor; N, \lceil M N \rceil, n)$. For `"greater"`, lower bounds invert the lower tail ($F_{\mathrm{Gamma}}^{-1}(1 - c_{\mathrm{eff}}; t, 1)/n$, $F_{\mathrm{Beta}}^{-1}(1 - c_{\mathrm{eff}}; t, n - t + 1)$, `_hypergeom_lb`); for `"two.sided"`, both tails use $(1 - c_{\mathrm{eff}})/2$ and $p = \min(1, 2\min(p_{\mathrm{lo}}, p_{\mathrm{hi}}))$ (exact `binomtest` when $t$ is an integer under Binomial).
- **Stringer Bound (`stringer.binomial` / `stringer.lta`, `_stringer_bound`):** Sort expanded positive unit taints descending $t_{(1)}^+ \ge \dots \ge t_{(k_+)}^+ > 0$ and let $p_j = F_{\mathrm{Beta}}^{-1}(c_{\mathrm{eff}}; j + 1, n - j)$ ($j = 0, \dots, k_+$):
  ```math
  \mathrm{UB}_{\mathrm{Stringer}} = \mathrm{clip}\!\left(p_0 + \sum_{j=1}^{k_+} (p_j - p_{j-1})\, t_{(j)}^+ - \mathbf{1}_{\mathrm{LTA}}\,\frac{1}{n}\sum_{i:\, t_i < 0} |t_i|,\; 0,\; 1\right),
  \tag{3}
  ```
  where `lta = True` applies the Leslie–Teitlebaum–Anderson (1979) understatement offset.
- **Touw & Hoogduin (2011) Monetary Misstatement Estimators (`_classical_estimator_evaluation`):** With $t_{\mathrm{crit}} = t_{n-1, 1 - \alpha_{\mathrm{tail}}}$ and finite population correction $\mathrm{fpc} = \sqrt{(N - n)/(N - 1)}$:
  - `mpu`: taint mean $\bar{t}$ with precision $t_{\mathrm{crit}} (s_t / \sqrt{n}) \mathrm{fpc}$ (proportion scale).
  - `direct`, `difference`, `quotient`, `regression`: estimate true value $\hat{W}$ using the formulas in Eq. `(4)` below and report monetary misstatement $\widehat{\mathrm{MS}} = B - \hat{W}$ with precision $t_{\mathrm{crit}} s_{\mathrm{eff}} (N / \sqrt{n}) \mathrm{fpc}$.
- **Classical Poststratification (`evaluation_stratified`):** Evaluates each stratum $s = 1, \dots, S$ independently with stratum weights $w_s = N_{\mathrm{units}, s} / \sum N_{\mathrm{units}, r}$ (or $1/S$ when population weights are absent; $\lceil N_{\mathrm{units}, s} \rceil$ for Hypergeometric). For parametric methods (`poisson`, `binomial`, `hypergeometric`), computes $\hat{\theta}_{\mathrm{pop}} = \sum_{s=1}^{S} w_s \hat{\theta}_s$ and emulates the poststratified confidence distribution via $M = \max(100\,000, 10 \cdot \text{iter})$ independent stratum draws $\Theta_{\mathrm{pop}} = \sum_{s=1}^{S} w_s \Theta_s$ matching `jfa:::.mcmc_emulate` + `jfa:::.poststratification` ($\alpha = 1, \beta = 0$ for upper bounds; $\alpha = 0, \beta = 1$ for lower bounds) with precision $P_{\mathrm{pop}} = \mathrm{UB}_{\mathrm{pop}} - \hat{\theta}_{\mathrm{pop}}$ (or $\hat{\theta}_{\mathrm{pop}} - \mathrm{LB}_{\mathrm{pop}}$ for `"greater"`). Non-parametric/estimator methods (`stringer.*`, `mpu`, `direct`, `difference`, `quotient`, `regression`) report population results on the aggregated sample matching `jfa::evaluation()`.

---

### 1.4 Classical True Value Estimation (`auditClassicalEstimation`)

Given $n \ge 3$ audited items with audit values $w_i$ and book values $b_i$, population size $N$, total population book value $B$, two-sided $t_{\mathrm{crit}} = t_{n-1, 1 - (1 - c)/2}$, $\mathrm{fpc} = \sqrt{(N - n)/(N - 1)}$, and Pearson correlation $r = \mathrm{cor}(b, w)$ (`classical_estimation`):

```math
\begin{aligned}
\text{Direct (mpu):} \quad & \hat{Y} = N \bar{w}, & s_{\mathrm{eff}} &= s_w, \\
\text{Difference (difference):} \quad & \hat{Y} = B - N \bar{e} \;\; (e_i = b_i - w_i), & s_{\mathrm{eff}} &= s_e, \\
\text{Ratio (ratio):} \quad & \hat{Y} = q B \;\; (q = \bar{w} / \bar{b}), & s_{\mathrm{eff}} &= \sqrt{s_w^2 - 2 q r s_b s_w + q^2 s_b^2}, \\
\text{Regression (regression):} \quad & \hat{Y} = N \bar{w} + b_1 (B - N \bar{b}), & s_{\mathrm{eff}} &= s_w \sqrt{1 - r^2},
\end{aligned}
\tag{4}
```

where $b_1 = \sum (b_i - \bar{b})(w_i - \bar{w}) / \sum (b_i - \bar{b})^2$. The achieved precision, two-sided CI, and required sample size for target uncertainty $E$ (`requiredUncertainty`) are:

```math
P = t_{\mathrm{crit}}\, s_{\mathrm{eff}}\, \frac{N}{\sqrt{n}}\, \mathrm{fpc},
\qquad
\mathrm{CI}_c = \hat{Y} \pm P,
\qquad
n_{\mathrm{req}} = \left\lceil \frac{N}{1 + E^2 / (t_{\mathrm{crit}}^2 N s_{\mathrm{eff}}^2)} \right\rceil.
\tag{5}
```

---

### 1.5 Data Auditing: Benford's Law & Number Bunching (`auditClassicalBenfordsLaw`, `auditClassicalNumberBunching`)

1. **Benford's Law / Uniform Digit Analysis (`digit_test`):** Extracts leading digit `first` ($d \in \lbrace 1, \dots, 9 \rbrace$), leading pair `firsttwo` ($d \in \lbrace 10, \dots, 99 \rbrace$), or trailing non-zero digit `last` ($d \in \lbrace 1, \dots, 9 \rbrace$) — directly from exact Arrow `Decimal128` strings when present — and compares observed counts $O_d$ and proportions $\hat{p}_d = O_d / n$ against Benford $p_d = \log_{10}(1 + 1/d)$ or Uniform $p_d = 1/K$:
   ```math
   X^2 = \sum_{d} \frac{(O_d - n p_d)^2}{n p_d} \;\; (\mathrm{df} = K - 1),
   \qquad
   \mathrm{MAD} = \frac{1}{K} \sum_{d} |\hat{p}_d - p_d|,
   \qquad
   L^2 = \bar{C}_m^2 + \bar{S}_m^2, \quad p_{\mathrm{mantissa}} = e^{-n L^2},
   \tag{6}
   ```
   where $m_i = \log_{10}|x_i| \bmod 1$, $\bar{C}_m = n^{-1}\sum \cos(2\pi m_i)$, and $\bar{S}_m = n^{-1}\sum \sin(2\pi m_i)$ form Nigrini's (2012) Mantissa Arc Test. Per-digit rows report two-sided exact binomial $p$ values and Clopper–Pearson CIs (`scipy.stats.binomtest`). Omnibus Dirichlet–Multinomial and per-digit Beta(1, 1) Bayes factors are also reported (see [AuditBayesian.md](AuditBayesian.md)).

2. **Number Bunching (`repeated_test`, Simonsohn 2019):** Let $c_u$ denote the multiplicity of each unique observation ($p_u = c_u / n$). Computes Average Frequency and Shannon Entropy:
   ```math
   \mathrm{AF} = \frac{1}{n} \sum_{u} c_u^2,
   \qquad
   S = -\sum_{u} p_u \ln p_u.
   \tag{7}
   ```
   Under $H_0$ (independence of integer/prefix and trailing decimal digits), generates $B = \max(100, \text{noSamples})$ deterministic permutations shuffling the trailing `last` ($10$), `lasttwo` ($100$), or `all` ($10^d$, $d \in [1, 6]$) decimal digits onto fixed prefixes (with exact arbitrary-precision integer fallback when $\max|x| \cdot 10^d \ge 10^{15}$), giving one-sided permutation $p$ values $p_{\mathrm{AF}} = B^{-1}\sum \mathbf{1}(\mathrm{AF}_b^{\star} \ge \mathrm{AF})$ and $p_S = B^{-1}\sum \mathbf{1}(S_b^{\star} \le S)$. Also computes a two-sided Pearson $r$ assumption check between integer parts and the shuffle-mode-specific extracted decimal digits (`_extract_repeated_digits`, matching `jfa::repeated_test()` / `jfa:::.extract_digits(..., include.zero = TRUE)` for `last`, `lasttwo`, and `all`), and between simulated $\mathrm{AF}^{\star}$ and $S^{\star}$ when both metrics are selected.

---

### 1.6 Algorithmic Fairness & Workflow (`auditClassicalFairness`, `auditClassicalFairnessWorkflow`)

`fairness_selection` maps answers to four domain questions to one of 9 binary-classification confusion-matrix fairness metrics across protected groups $g \in \lbrace 1, \dots, G \rbrace$ (preserving `jasp.factor_levels()` order):

| Metric Code | Name | Successes / Denominator (`_metric_counts_from_cm`) |
|---|---|---|
| `pp` | Disparate Impact | $(\mathrm{TP} + \mathrm{FP}) / N$ (with 80% adverse-impact rule reference) |
| `prp` | Predictive Rate Parity | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP})$ (Precision) |
| `tprp` | Equal Opportunity | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN})$ (TPR) |
| `sp` | Specificity Parity | $\mathrm{TN} / (\mathrm{TN} + \mathrm{FP})$ (Specificity) |
| `npvp` | Negative Predictive Value Parity | $\mathrm{TN} / (\mathrm{TN} + \mathrm{FN})$ (NPV) |
| `ap` | Accuracy Parity | $(\mathrm{TP} + \mathrm{TN}) / N$ (Accuracy) |
| `fprp` | False Positive Rate Parity | $\mathrm{FP} / (\mathrm{TN} + \mathrm{FP})$ (FPR) |
| `fnrp` | False Negative Rate Parity | $\mathrm{FN} / (\mathrm{TP} + \mathrm{FN})$ (FNR) |
| `eo` | Equalized Odds | Dual evaluation of both `tprp` (TPR) and `fprp` (FPR) |

For each single metric (`_single_fairness_metric`):
- **Omnibus test:** Uncorrected Pearson $\chi^2$ (`scipy.stats.chi2_contingency(..., correction=False)`, $\mathrm{df} = G - 1$) across the $G \times 2$ table of group `(successes, failures)`.
- **Group estimates & pairwise parity:** Exact Clopper–Pearson CI $[\mathrm{LB}_g, \mathrm{UB}_g]$ (`scipy.stats.binomtest`) for each group rate $\hat{m}_g$; parity ratio relative to the privileged group $P$ is $\hat{m}_g / \hat{m}_P$ with scaled CI $[\mathrm{LB}_g / \hat{m}_P, \mathrm{UB}_g / \hat{m}_P]$ and uncorrected Fisher's exact test (`scipy.stats.fisher_exact`) on the $2 \times 2$ `(group g vs. privileged P)` table. Optional Bayesian fairness plots are documented in [AuditBayesian.md](AuditBayesian.md).

---

## 2. QML Option Mapping & Defaults

| Analysis | QML Option(s) | Python Field(s) | Defaults | Role & Dispatch |
|---|---|---|---|---|
| **Planning & Workflow** | `materiality_test`, `materiality_type`, `materiality_rel_val`, `materiality_abs_val`, `min_precision_test`, `min_precision_rel_val`, `conf_level`, `expected_type`, `expected_rel_val`, `expected_abs_val`, `n_items`, `n_units`, `ir`/`cr`/`car` (+ `Custom`), `likelihood`, `by`, `max` | Same fields in `ClassicalPlanningOptions` / `ClassicalWorkflowOptions` | `True`, `"materiality_rel"`, `0.01`, `0.0`, `False`, `0.02`, `0.95`, `"expected_rel"`, `0.0`, `0.0`, `0`, `0.0`, `"high"`, `"binomial"`, `1`, `5000` | Dispatches Eqs. `(1)`–`(2)` via `_step_plan_classical`. |
| **Selection** | `id`, `values`, `rank`, `variables`, `n`, `seed`, `randomize`, `units`, `sampling_method`, `startMethod`, `start`, `tableDescriptives`, `tableSample`, `tableSampleSort`, `tableSampleSortOrder`, `name_indicator`, `export_sample`, `export_dataset_title` | Same fields in `SelectionOptions` (`name_indicator` accepts `indicatorName` / `nameIndicator`) | `""`, `0`, `1`, `False`, `"items"`, `"interval"`, `"randomStart"`, `1`, all toggles `False` | Dispatches `_step_selection`, `output_column`, and `output_dataset`. |
| **Evaluation & Workflow** | `dataType`, `n`, `x`, `id`, `values`, `values.audit`, `times`, `stratum`, `method`, `lta`, `area`, `display`, `critical_negative`, `critical_action`, `tableTaints`, `tableCorrections`, `plotObjectives`, `plotEstimates`, `plotScatter`, `overallMateriality` (+ workflow stage flags `samplingChecked`, `executionChecked`, `pasteVariables`, `evaluationChecked`) | Same fields (`values_audit` aliased to `values.audit`) | `"stats"` (`"data"` in workflow), `"binomial"`, `True`, `"less"`, `"number"`, `True`, `"inspect"` | Dispatches `_step_eval_stats` / `_step_eval_data` (Eq. `(3)` and Touw–Hoogduin estimators). |
| **Estimation** | `bookValues`, `auditValues`, `confidence`, `populationSize`, `populationValue`, `estimator`, `explanatoryText`, `requiredSampleSizeTable`, `requiredUncertainty`, `correlationPlot` | Same fields in `ClassicalEstimationOptions` | `0.95`, `0`, `0.0`, `"regression"`, `True`, `False`, `1000.0`, `False` | Dispatches `_step_classical_estimation` (Eqs. `(4)`–`(5)`). |
| **Benford's Law** | `values`, `confidence`, `distribution`, `digits`, `bayesFactorType`, `summaryTable`, `confidenceInterval`, `expectedCounts`, `matchTable`, `match`, `benfordsLawPlot`, `robustnessPlot`, `sequentialPlot`, `concentration` | Same fields in `BenfordsLawOptions` | `0.95`, `"benford"`, `"first"`, `"BF10"`, `True`, `False`, `False`, `False`, `1`, plots `False`, `1.0` | Dispatches `_step_digit_test` (Eq. `(6)`). |
| **Number Bunching** | `values`, `avgFrequency`, `entropy`, `shuffle`, `confidence`, `correlationTable`, `summaryTable`, `numberBunchingSimulationPlots`, `numberBunchingHistogram`, `noHeads`, `noSamples`, `seed` | Same fields in `NumberBunchingOptions` | `True`, `False`, `"lasttwo"`, `0.95`, `True`, `False`, plots `False`, `0`, `500`, `1` | Dispatches `_step_repeated_test` (Eq. `(7)`). |
| **Fairness & Workflow** | `target`, `predictions`, `protected`, `conf_level`, `metric`, `privileged`, `positive`, `alternative`, `comparisonsTable`, `performanceTable`, `confusionTable` (+ `Proportions`, `Transposed`), `parityPlot`, `posteriorPlot`, `robustnessPlot`, `sequentialPlot`, `concentration`, `seed` (+ workflow questions `firstquestion`..`fourthquestion_caseC`, `workflowPlot`, `evaluationChecked`) | Same fields in `FairnessOptions` / `FairnessWorkflowOptions` | `0.95`, `"prp"`, `""`, `""`, `"two.sided"`, comparisons `True`, others `False`, `1.0`, `1` | Dispatches `fairness_selection` and `_step_fairness`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Exact Decimal128 & currency preservation (`_common.py`):** `exact_decimal_sum`, `exact_decimal_diffs`, and `exact_decimal_strings` preserve base-10 Arrow `Decimal128` precision for monetary population sums, book-minus-audit differences, and Benford digit extraction, attaching `ColumnFormatSpec` currency formatting when input columns carry `semantic == "currency"`.
2. **Factor-level preservation:** Both stratified evaluation (`_step_eval_data`) and algorithmic fairness (`_step_fairness`) preserve exact Arrow `pl.Enum` / dataset level ordering via `jasp.factor_levels()` rather than sorting alphabetically; fairness places the privileged group first followed by remaining groups in preserved factor order.
3. **Validation guardrails:**
   - Planning rejects materiality $\ge N_{\mathrm{units}}$, expected errors $\ge M$ or $\ge N_{\mathrm{units}}$, and $\mathrm{DR} \ge 1$.
   - Selection and Evaluation require unique Item IDs, drop rows missing required columns, enforce positive book value total for MUS, reject `size > N_units` for interval/cell sampling, reject `start > interval` for fixed start, and require `values` whenever `values.audit` is non-binary.
   - Estimation requires $n \ge 3$ complete finite rows, `populationSize > 0`, and non-zero `populationValue` (except `mpu`), warning if $n > N$ or sample book sum exceeds $B$.
   - Benford requires $\ge 2$ non-zero finite values and warns if any expected digit count $< 5$; Number Bunching requires $\ge 2$ observations with non-zero decimal parts; Fairness validates `privileged` and `positive` membership.
4. **D11 safety & `@jasp.step(cache="auto")` boundaries:** All displayed labels use `display_col_name` (`data.display_name` / `jasp.decode`), selected-item table schema keys use clean `col_<idx>` slugs, and compute steps (`_step_procedure_summary`, `_step_plan_classical`, `_step_selection`, `_step_eval_stats`, `_step_eval_data`, `_step_classical_estimation`, `_step_digit_test`, `_step_repeated_test`, `_step_fairness`, `max_rows = 500_000`) accept minimal `data.select(...)` projections.

---

## 4. Output Tables, Plots & Footnotes

- **Workflow / Planning / Selection / Evaluation:** `procedure_book_dist_table`, `audit_risk_model_table`, `planning_summary` (with distribution parameters and selection interval footnotes), `selection_summary`, `selection_interval` (Top/Bottom stratum), `selection_descriptives`, `selection_sample_items`, `evaluation_summary` (with method footnote and classical $p$ value for Poisson/Binomial/Hypergeometric), `evaluation_strata`, `evaluation_taints` (with exact Total row), `conclusion_corrections`, plus Vega-Lite v6 plots (`procedure_book_dist_plot`, `planning_compare_distributions`, `planning_compare_errors`, `planning_error_dist`, `evaluation_objectives_plot`, `evaluation_estimates_plot`, `evaluation_scatter_plot`) and live NEO `output_column` / `output_dataset` nodes.
- **Estimation:** `estimation_table` (*Direct/Difference/Ratio/Regression Estimator*), `required_sample_size`, and `estimation_scatter`.
- **Benford's Law:** `omnibus_test` (with Mantissa Arc $L^2$ and expected-count $< 5$ footnotes), `frequency_table`, `matched_rows`, and `benford_observed_expected_plot` (plus Bayesian robustness/sequential plots).
- **Number Bunching:** `repeated_values_test`, `assumption_checks`, `frequency_table`, `sim_frequency_plot`, `sim_entropy_plot`, and `individual_values_histogram`.
- **Fairness & Workflow:** `selected_fairness_measure` text, `fairness_workflow_plot`, `fairness_omnibus`, `fairness_comparisons` (split into TPR and FPR tables for `eo`, with 80% rule footnote for `pp`), `fairness_performance`, `fairness_confusion`, and `fairness_parity` (plus optional Bayesian plots).

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Area | `jaspAudit` R / `jfa >= 0.7.5` | NEO `jasp-audit` (`_jfa_engine.py`, `selection.py`, `workflow.py`) |
|---|---|---|
| **Sample export & workflow columns** | `jaspAudit` writes CSV files to disk via `FileSelector` / `write.csv` and mutates datasets via `jaspBase::.addColumn`. | Uses zero-disk-I/O NEO `report.output_dataset("audit_sample", ...)` for live workspace tabs and `report.output_column(..., commit="auto")` for critical items, selection indicators, and initial audit annotations. |
| **Exact monetary decimal arithmetic** | R `double` arithmetic can suffer 53-bit rounding drift on large monetary totals and trailing digits. | Preserves exact Arrow `Decimal128` base-10 sums, book-minus-audit differences, and Benford digit extraction (`exact_decimal_sum`, `exact_decimal_diffs`, `exact_decimal_strings`). |
| **Number bunching extreme-magnitude safety** | Fixed-width integer/floating scaling can overflow on huge monetary magnitudes during digit shuffling. | Automatically switches to exact arbitrary-precision Python integer prefix/suffix splitting when $\max\lvert x \rvert \cdot 10^d \ge 10^{15}$, with cancellation checks every 250 permutations. |
| **Classical audit plots** | Static `ggplot2` plots in R. | Theme-free interactive Vega-Lite v6 specifications with `_row_id` scatter tooltips, currency formatting, and clipped marks. |
