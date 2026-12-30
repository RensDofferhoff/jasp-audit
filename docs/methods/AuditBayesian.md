# Methods Card: Bayesian Audit (`jaspAuditNeo` — Sampling, Estimation & Bayesian Diagnostics)

> **Tier 2 Analysis Specification** — Maps QML options, conjugate prior construction, planning/evaluation/estimation equations, Bayesian Benford and Fairness extensions, `@jasp.step` caching, tables, Vega-Lite v6 plots, and footnotes across all Bayesian analyses and Bayesian components in `jasp-audit` (`src/jasp_audit/`) onto **`jaspBayesCore`** ([Chapter 02: Bayesian Correlation](../../../../../tmp/jaspbayes-rs/docs/methods/02-correlation.md) and [Chapter 05: Bayesian Frequencies](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)).

- **Module ID:** `jaspAuditNeo` (`jasp_audit`)
- **Primary Bayesian Audit Analyses (4):**
  1. `auditBayesianWorkflow` (`workflow.py`, chaining Procedure $\to$ Planning $\to$ Selection $\to$ Execution $\to$ Evaluation)
  2. `auditBayesianPlanning` (`planning.py`)
  3. `auditBayesianEvaluation` (`evaluation.py`)
  4. `auditBayesianEstimation` (`estimation.py`)
- **Hybrid Analyses with Embedded Bayesian Inference (3):**
  5. `auditClassicalBenfordsLaw` (`benfords_law.py` — omnibus Dirichlet-Multinomial BF & per-digit Beta(1, 1) BFs via `jaspbayes_rs`)
  6. `auditClassicalFairness` & `auditClassicalFairnessWorkflow` (`fairness.py` — independent-multinomial contingency BF, robustness, sequential BF & pairwise log-OR posterior plots via `jaspbayes_rs`)
- **Core Engine:** Pure-Python + SciPy conjugate `jfa` engine (`_jfa_engine.py`) paired with pure-Rust **`jaspBayesCore`** (`jaspbayes_rs.multinomial_bf` Ch. 05 Eq. `(2.1)` `@method:freq-multinomial-bf`, `jaspbayes_rs.binomial_bf` Ch. 05 Eq. `(1.1)` `@method:freq-binomial-bf`, `jaspbayes_rs.contingency_table_bf` Ch. 05 Eq. `(3.3)` `@method:freq-contingency-bf`, and `jaspbayes_rs.pearson_bf` Ch. 02 Eq. `(1.5)` `@method:corr-pearson-bf`).
- **Reference R Implementation:** `jaspAudit` + `jfa >= 0.7.5` (`auditPrior`, `planning`, `selection`, `evaluation`, `digit_test`, `model_fairness`, `fairness_selection`) + `BayesFactor 0.9.12-4.8`.

---

## 1. Statistical Models & Exact Equations

### 1.1 Conjugate Audit Sampling Models (`auditBayesianPlanning`, `auditBayesianEvaluation`, `auditBayesianWorkflow`)

Let $n$ denote sample size (sampling units), $x$ the number of misstated items, $t = \sum_{i} m_i (b_i - a_i) / b_i$ the total sample taint (with multiplicity $m_i$; $t = x$ for binary outcomes), $N$ the population size in units (`N_units`), $M \in (0, 1)$ performance materiality, and $c \in (0, 1)$ confidence/credibility level (`conf_level`).

#### Conjugate Prior–Posterior Families (`_jfa_engine.py :: audit_prior`, `planning_bayesian`, `evaluation`) — Eq. `(1)`

| Likelihood (`likelihood` / `method`) | Prior $p(\theta)$ | Posterior $p(\theta \mid n, t)$ | Mode / Upper Bound |
|---|---|---|---|
| `"poisson"` | $\mathrm{Gamma}(\alpha_0, \beta_0)$ *(rate $\beta_0$)* | $\mathrm{Gamma}(\alpha_0 + t, \beta_0 + n)$ | Mode $\max(0, (\alpha_p - 1)/\beta_p)$; UB $F_{\mathrm{Gamma}}^{-1}(c; \alpha_p, \beta_p)$ |
| `"binomial"` | $\mathrm{Beta}(\alpha_0, \beta_0)$ | $\mathrm{Beta}(\alpha_0 + t, \beta_0 + n - t)$ | Mode $(\alpha_p - 1)/(\alpha_p + \beta_p - 2)$ ($\alpha_p, \beta_p > 1$); UB $F_{\mathrm{Beta}}^{-1}(c; \alpha_p, \beta_p)$ |
| `"hypergeometric"` | $\mathrm{BetaBinomial}(N, \alpha_0, \beta_0)$ | $K_{\mathrm{rem}} \sim \mathrm{BetaBinomial}(N - n, \alpha_0 + k, \beta_0 + n - k)$ | $k = \lfloor t \rfloor$; total rate $(k + K_{\mathrm{rem}}) / N$; exact vectorized argmax mode (`_betabinom_mode`) |

```math
\mathrm{BF}_{10} =
\begin{cases}
\dfrac{P(H_1 \mid \text{data}) / P(H_0 \mid \text{data})}{P(H_1) / P(H_0)}, & \text{one-sided } (\text{`less`}: \theta < M;\ \text{`greater`}: \theta > M), \\[10pt]
\dfrac{p_{\mathrm{prior}}(\theta = M)}{p_{\mathrm{post}}(\theta = M)}, & \text{two-sided (Savage–Dickey density ratio at } M\text{)},
\end{cases}
\tag{1}
```

where for `"hypergeometric"` the materiality threshold is $K_M = \lceil M N \rceil$ with $H_{-}: K_{\mathrm{tot}} < K_M$ ($K_{\mathrm{rem}} \le K_M - 1 - k$) and two-sided PMF evaluated at $K_M - k$ (`_betabinom_hypotheses`, `_compute_bf`).

#### Six Prior Construction Methods (`audit_prior`) — Eq. `(2)`

| `prior_method` | Parameterization $(\alpha_0, \beta_0)$ |
|---|---|
| `"default"` | $\alpha_0 = 1,\ \beta_0 = 1$ (uniform Beta / $\mathrm{Gamma}(1, 1)$). |
| `"strict"` | Improper $\alpha_0 = 1,\ \beta_0 = 0$ (matches classical frequentist upper bounds). |
| `"param"` | User-specified $\alpha_0 = \max(10^{-9}, \alpha)$, $\beta_0 = \max(0, \beta)$. |
| `"sample"` | Implicit prior sample $(n_{\mathrm{prior}}, x_{\mathrm{prior}})$: $\alpha_0 = 1 + x_{\mathrm{prior}}$; $\beta_0 = n_{\mathrm{prior}}$ (Poisson) or $1 + \max(0, n_{\mathrm{prior}} - x_{\mathrm{prior}})$ (Beta / Beta-Binomial). |
| `"arm"` | Audit Risk Model $\mathrm{AR} = 1 - c = \mathrm{IR} \cdot \mathrm{CR} \cdot \mathrm{CAR} \cdot \mathrm{DR}$ with defaults `high = 1.0`, `medium = (0.63, 0.52, 0.50)`, `low = (0.40, 0.34, 0.25)` (`ARM_DEFAULTS`). Implicit sample size $n_{\mathrm{imp}} = \max(0, n_{\mathrm{classic}}(c) - n_{\mathrm{classic}}(1 - \mathrm{DR}))$ and $x_{\mathrm{imp}} = n_{\mathrm{imp}} \cdot \theta_{\mathrm{exp}}$ (`expected_pop_rate`) define $(\alpha_0, \beta_0)$ via Derks et al. (2021). |
| `"impartial"` | Calibrates $P_{\mathrm{prior}}(\theta < M) = 0.5$ with mode at $\theta_{\mathrm{exp}} \in [0, 0.999 M]$: closed-form $\beta_0 = \ln(2)/M$ (Poisson) or $\ln(0.5)/\ln(1 - M)$ (Binomial) when $\theta_{\mathrm{exp}} = 0$; otherwise solves $F(M; 1 + k \theta_{\mathrm{exp}}, \beta(k)) = 0.5$ via `scipy.optimize.brentq` (`xtol = 1e-10` continuous, `1e-8` Beta-Binomial). |

#### Planning Objective (`planning_bayesian`) & Extended Evaluation Models

- **Bayesian Planning:** Finds the smallest $n \in \lbrace \text{by}, 2\cdot\text{by}, \dots, \text{max} \rbrace$ (exponential bracket + binary search with 5-step discrete-jump guard when `by == 1` and limit $> 200$) satisfying posterior upper bound $< M$ (if `materiality_test`) and precision $\mathrm{UB} - \mathrm{mode} \le p_{\min}$ (`min_precision_rel_val`, if `min_precision_test`) under expected misstatements $x$.
- **Partial Projection (`separateMisstatement = True`, `planning_separate_misstatement`, `evaluation_separate_misstatement`):** Separates known sample overstatement $V_s = \sum (b_i - a_i)$ and critical-item error $V_{\mathrm{crit}}$ from unseen population value $V_{\mathrm{unseen}} = \max(0, N_{\mathrm{units}} - \sum b_i)$, updating $\mathrm{Beta}(\alpha_0 + t, \beta_0 + n - t)$ on the unseen fraction with adjusted materiality $M_{\mathrm{adj}} = M / (1 - f_{\mathrm{seen}})$ and projecting $V = V_{\mathrm{crit}} + V_s + \hat{\theta}_{\mathrm{mode}} V_{\mathrm{unseen}}$ and $V_c = V_{\mathrm{crit}} + V_s + F_{\mathrm{Beta}}^{-1}(c) V_{\mathrm{unseen}}$. Optional assumption check (`tableAssumptions`) tests negative correlation between book values and non-zero taints using `jaspbayes_rs.pearson_bf(..., kappa = 1.0, alternative = "less")` (`@method:corr-pearson-bf`, Ch. 02 Eq. `(1.5)`).
- **Hurdle-Beta (`hurdle = True`, `_hurdle_beta_evaluation`):** Two-stage pure-NumPy Monte Carlo (`max(4000, 2 * iter)` draws, fixed seed) combining misstatement incidence $p_{\mathrm{nz}} \sim \mathrm{Beta}(\alpha_0 + k_{\mathrm{nz}}, \beta_0 + n - k_{\mathrm{nz}})$ with conditional positive-taint severity $\mu_t \sim \mathrm{Beta}(1 + \sum t_+, 1 + \max(0, k_+ - \sum t_+))$ via $\theta = p_{\mathrm{nz}} \mu_t$.
- **Stratified Evaluation (`stratum` assigned, `evaluation_stratified`):** Draws $M = \max(20000, 10 \cdot \text{iter})$ posterior samples per stratum weighted by population stratum value shares $w_s$ (or equal weights $1/S$ if population weights unavailable). When `pooling = True` and $S \ge 2$, computes method-of-moments empirical-Bayes Beta hyperprior $(\alpha_{\mathrm{hier}}, \beta_{\mathrm{hier}})$ with concentration $\hat{\kappa} = \mathrm{clip}(\hat{\mu}(1 - \hat{\mu})/\max(10^{-4}, s_{\mathrm{between}}^2) - 1, 2, 200)$ and blends $\alpha_{\mathrm{eff}} = \frac{1}{2}(\alpha_0 + \alpha_{\mathrm{hier}})$, $\beta_{\mathrm{eff}} = \frac{1}{2}(\beta_0 + \beta_{\mathrm{hier}})$ across strata.

---

### 1.2 Bayesian True Value Estimation (`auditBayesianEstimation`) — Eqs. `(3)`–`(4)`

Given $n \ge 3$ audited items with audit values $y_i$, book values $x_i$, population size $N$, and total population book value $B$, `bayesian_estimation` applies conjugate Normal–Inverse-Gamma (NIG) updating yielding an exact shifted-and-scaled Student $t_{\nu_n}(\mu_Y, \sigma_Y)$ posterior for true population value $Y$:

- **Prior defaults (`priorSetup = "priorDefault"`):** Improper reference prior $\mu_0 = 0, \kappa_0 = 0, \sigma_0^2 = 0$ with $\nu_0 = -1$ (`mpu`, `difference`, `ratio`) or $\nu_0 = -2$ (`regression`). Custom setup (`priorSetup != "priorDefault"`) uses user $(\mu_0, \kappa_0, \sigma_0^2, \nu_0)$.
- **Univariate estimators (`mpu`: $z_i = y_i$; `difference`: $z_i = y_i - x_i$; `ratio`: $z_i = y_i / x_i$):**
  ```math
  \begin{aligned}
  \kappa_n &= \kappa_0 + n, \qquad \nu_n = \nu_0 + n, \qquad \mu_n = \frac{\kappa_0 \mu_0 + n \bar{z}}{\kappa_n}, \\[6pt]
  \sigma_n^2 &= \frac{1}{\nu_n}\left[\nu_0 \sigma_0^2 + (n - 1) s_z^2 + \frac{\kappa_0 n}{\kappa_n}(\bar{z} - \mu_0)^2\right],
  \end{aligned}
  \tag{3}
  ```
  mapping to population parameters $(\mu_Y, \sigma_Y)$ as $(N \mu_n,\ \sqrt{\sigma_n^2 (N + N^2 / \kappa_n)})$ for `mpu`, $(B + N \mu_n,\ \sqrt{\sigma_n^2 (N + N^2 / \kappa_n)})$ for `difference`, and $(B \mu_n,\ \sqrt{\sigma_n^2 (B + B^2 / \kappa_n)})$ for `ratio`.
- **Regression estimator (`regression`):** With $D = [\mathbf{1}_n,\ x]$, $\Lambda_0 = \mathrm{diag}(\kappa_0, \kappa_0)$, $\mu_0^{\mathrm{vec}} = (\mu_0, \mu_0)^\top$, $\Lambda_n = D^\top D + \Lambda_0$, $\mu_n = \Lambda_n^{-1}(D^\top y + \Lambda_0 \mu_0^{\mathrm{vec}})$, $\nu_n = \nu_0 + n$, $\sigma_n^2 = \nu_n^{-1}[\nu_0 \sigma_0^2 + \lVert y - D\mu_n \rVert_2^2 + (\mu_0^{\mathrm{vec}} - \mu_n)^\top \Lambda_0 (\mu_0^{\mathrm{vec}} - \mu_n)]$, and $a = (N, B)^\top$:
  ```math
  \mu_Y = a^\top \mu_n,
  \qquad
  \sigma_Y = \sqrt{\sigma_n^2 \bigl(a^\top \Lambda_n^{-1} a + N\bigr)},
  \qquad
  \mathrm{CrI}_c = \mu_Y \pm t_{\nu_n,\, 1 - (1 - c)/2}\,\sigma_Y.
  \tag{4}
  ```

---

### 1.3 Bayesian Benford's Law & Algorithmic Fairness (`benfords_law.py`, `fairness.py`)

- **Benford / Uniform Digit Auditing (`digit_test`):** Extracts `first` ($1$–$9$), `firsttwo` ($10$–$99$), or `last` ($1$–$9$) digits directly from exact Arrow `Decimal128` base-10 strings when present (avoiding IEEE-754 rounding) against Benford probabilities $\log_{10}(1 + 1/d)$ or Uniform $1/K$. Dispatches the omnibus test to `jaspbayes_rs.multinomial_bf` (`@method:freq-multinomial-bf`, Ch. 05 Eq. `(2.1)`) with symmetric $\mathrm{Dirichlet}(\alpha, \dots, \alpha)$ (`concentration`, default `1.0`) and each per-digit test to `jaspbayes_rs.binomial_bf(..., prior_a = 1.0, prior_b = 1.0)` (`@method:freq-binomial-bf`, Ch. 05 Eq. `(1.1)`). Robustness sweeps $\alpha \in [1, 50]$ (50 grid points + user $\alpha$); sequential analysis evaluates cumulative `multinomial_bf` trajectories (up to ~200 checkpoints) for user $\alpha$, $\alpha = 1$, and $\alpha = 10$.
- **Algorithmic Fairness (`model_fairness`):** Supports all 9 fairness metrics (`pp`, `eo` [dual TPR + FPR], `prp`, `tprp`, `sp`, `npvp`, `ap`, `fprp`, `fnrp`), preserving exact `jasp.factor_levels()` ordering. When any Bayesian plot (`posteriorPlot`, `robustnessPlot`, `sequentialPlot`) is enabled, dispatches the $G \times 2$ protected-group success/failure table to `jaspbayes_rs.contingency_table_bf(..., sampling = "indepMultiRows", prior_concentration = concentration)` (`@method:freq-contingency-bf`, Ch. 05 Eq. `(3.3)`), sweeps concentration in $[1, 20]$ for robustness, evaluates cumulative sequential BFs (~40 checkpoints), and draws 4,000 independent conjugate Beta draws $\mathrm{Beta}(\alpha + s_g, \alpha + f_g)$ per group to estimate pairwise log-odds ratio posteriors vs. the privileged group.

---

## 2. QML Option Mapping & Defaults

| Analysis / Group | UI / QML Options | Python Fields | Defaults | Role & Dispatch |
|---|---|---|---|---|
| **Planning & Workflow** | `materiality_test`, `materiality_type`, `materiality_rel_val`, `materiality_abs_val`, `min_precision_test`, `min_precision_rel_val`, `conf_level` | Same snake/camelCase fields in `BayesianPlanningOptions` / `BayesianWorkflowOptions` | `True`, `"materiality_rel"`, `0.01`, `0.0`, `False`, `0.02`, `0.95` | Sampling objectives (relative or absolute materiality $M$, minimum precision, credibility $c$). |
| **Bayesian Prior & ARM** | `prior_method`, `likelihood`, `alpha`, `beta`, `n_prior`, `x_prior`, `expected_pop_rate`, `ir`, `cr`, `car` (+ `*Custom`), `by`, `max` | Same fields | `"default"`, `"binomial"`, `1.0`, `1.0`, `1`, `0.0`, `0.0`, `"high"`, `1`, `5000` | Dispatches Eq. `(2)` prior construction and Eq. `(1)` conjugate family. |
| **Evaluation & Workflow Data** | `dataType`, `n`, `x`, `id`, `values`, `values.audit`, `times`, `stratum`, `method`, `area`, `separateMisstatement`, `hurdle`, `pooling`, `iter`, `warmup`, `chains`, `mcmc.seed` | `dataType`, `n`, `x`, `id`, `values`, `values_audit`, `times`, `stratum`, `method`, `area`, `separateMisstatement`, `hurdle`, `pooling`, `iter`, `warmup`, `chains`, `mcmc_seed` | `"stats"` (`"data"` in workflow), `"binomial"`, `"less"`, `False`, `2000`, `1000`, `4`, `1` | Supports summary stats (`"stats"`), sample data (`"data"`), and full population (`"pdata"`); workflow emits `report.output_column` for `critical`, `selected`, and `auditResult`. |
| **True Value Estimation** | `bookValues`, `auditValues`, `confidence`, `populationSize`, `populationValue`, `estimator`, `priorSetup`, `priorMu`, `priorKappa`, `priorSigma2`, `priorNu`, `correlationPlot`, `priorAndPosteriorPlot` | Same fields in `BayesianEstimationOptions` | `0.95`, `0`, `0.0`, `"regression"`, `"priorDefault"`, `0`, `0`, `0`, `-1`, `False`, `False` | Dispatches Eqs. `(3)`–`(4)` NIG Student $t$ posterior for `mpu`, `difference`, `ratio`, or `regression`. |
| **Benford & Fairness (Bayesian controls)** | `concentration`, `bayesFactorType`, `posteriorPlot`, `robustnessPlot`, `sequentialPlot`, `seed` | Same fields in `BenfordsLawOptions` / `FairnessOptions` | `1.0`, `"BF10"`, all plots `False`, `1` | Controls Dirichlet / Beta concentration $\alpha$, BF display recoding (`BF10`, `BF01`, `logBF10`), and Bayesian diagnostic plots. |

---

## 3. Data Preprocessing, Guardrails & `@jasp.step` Caching

1. **Exact decimal arithmetic & currency formatting:** Book-value sums (`exact_decimal_sum`), book-minus-audit differences (`exact_decimal_diffs`), and Benford digit extraction (`exact_decimal_strings`) operate directly on Arrow `Decimal128` strings when available, eliminating binary floating-point drift on monetary totals and trailing digits.
2. **Validation guardrails:**
   - Planning rejects materiality $\ge N_{\mathrm{units}}$, expected errors $\ge M$, $\mathrm{DR} \ge 1$ under ARM, impartial/ARM prior without materiality, and `expected_pop_rate >= materiality`.
   - Evaluation enforces unique Item IDs, requires `bookValues` when audit values are non-binary, rejects improper priors under `hurdle = True`, and respects `critical_negative` (`"inspect"` vs. `"remove"`).
   - Estimation requires $n \ge 3$ complete finite rows, positive `populationSize`, and non-zero `populationValue` (except `mpu`); emits warnings if $n > N$ or sample book sum exceeds $B$.
   - Fairness preserves Arrow/Enum level ordering via `jasp.factor_levels()` and validates `privileged` and `positive` membership.
3. **Granular `@jasp.step(cache="auto")` boundaries:** `_step_plan_bayesian`, `_step_procedure_summary`, `_step_eval_stats`, `_step_eval_data`, `_step_bayesian_estimation`, `_step_digit_test`, and `_step_fairness` isolate statistical computation on projected columns (`data.select(...)`, `max_rows = 500_000`) from table/plot formatting toggles.

---

## 4. Tables, Plots & Known Differences vs. `jaspAudit` / `jfa`

### Emitted Output Nodes
- **Planning & Workflow:** `planning_summary`, `planning_prior_posterior` (functional form, $H_{-}/H_{+}$ support, odds, $\mathrm{BF}$, mean, median, mode, UB, precision, and prior-to-posterior Shift row), sample-size comparison plots (`planning_compare_distributions`, `planning_compare_errors`), `planning_prior_posterior_plot`, and `planning_prior_predictive`.
- **Evaluation:** `evaluation_summary` (with $\mathrm{BF}_{-+}$ / $\mathrm{BF}_{+-}$ / $\mathrm{BF}_{10}$), `evaluation_strata`, `evaluation_taints`, `evaluation_assumptions` (Pearson $r$ + $\mathrm{BF}_{-0}$), `evaluation_prior_posterior`, `conclusion_corrections`, plus Vega-Lite v6 plots (`evaluation_prior_posterior_plot`, `evaluation_posterior_predictive`, `evaluation_objectives_plot`, `evaluation_estimates_plot`, `evaluation_scatter_plot`, `evaluation_sequential_plot`).
- **Estimation:** `bayesian_estimation_table` (`Posterior mode`, `Precision`, `CrI Lower`, `CrI Upper`), `bayesian_estimation_scatter`, and `bayesian_estimation_prior_posterior`.
- **Benford & Fairness:** Omnibus & per-digit tables (`omnibus_test`, `frequency_table`, `matched_rows`), fairness omnibus/comparisons/performance/confusion tables, and Bayesian plots (`benford_robustness_plot`, `benford_sequential_plot`, `fairness_posterior`, `fairness_robustness`, `fairness_sequential`).

### Known Differences vs. `jaspAudit` R and `jfa`

| Area | `jaspAudit` R / `jfa` (`rstan` / `BayesFactor`) | NEO `jasp-audit` (`_jfa_engine.py` + `jaspBayesCore`) |
|---|---|---|
| **Hurdle-Beta & Stratified Partial Pooling** | `jfa` compiles and runs Stan HMC models (`rstan`) for hurdle-beta and hierarchical pooled strata. | Uses fast deterministic conjugate/empirical-Bayes Monte Carlo samplers in pure NumPy (`_hurdle_beta_evaluation`, `evaluation_stratified` with method-of-moments Beta concentration $\hat{\kappa}$ blended 50/50 with user prior) — zero Stan dependency, instant interactive response. |
| **Benford, Fairness & Partial Projection BFs** | `jfa` uses R `BayesFactor::contingencyTableBF`, `jfa` internal log-gamma ratios, and `BayesFactor::correlationBF`. | Delegates directly to pure-Rust log-space `jaspbayes_rs` (`multinomial_bf`, `binomial_bf`, `contingency_table_bf`, `pearson_bf`) for underflow-free exact evaluation across arbitrarily large audit populations. |
| **Workflow column output** | `jaspAudit` mutates the dataset via legacy `jaspBase::.addColumn`. | Uses NEO `report.output_column(..., commit="auto")` for critical indicators, selection counters, and initial audit annotations without side-effect disk I/O. |
| **Exact decimal monetary precision** | Standard R `double` arithmetic can drift on large sums and last-digit Benford extraction. | Preserves exact Arrow `Decimal128` base-10 arithmetic for population totals, book-minus-audit differences, and digit extraction. |
