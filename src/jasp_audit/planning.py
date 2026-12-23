"""Classical and Bayesian Audit Planning analyses (`auditClassicalPlanning`, `auditBayesianPlanning`)."""

from __future__ import annotations

import math
from typing import Any

import jasp

from ._common import add_arm_section, audit_section, compute_audit_risk_model, make_footnotes
from ._jfa_engine import audit_prior, planning_bayesian, planning_classical
from ._plots import (
    plot_audit_prior_posterior,
    plot_classical_error_dist,
    plot_predictive_dist,
    plot_sample_size_distributions,
    plot_sample_size_errors,
)
from .sampling_options import BayesianPlanningOptions, ClassicalPlanningOptions


# ---------------------------------------------------------------------------
# Cached `@jasp.step` computations (minimal scalar params -> high CAS reuse)
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _step_plan_classical(
    conf_level: float,
    materiality: float | None,
    min_precision: float | None,
    expected: float,
    expected_type: str,
    likelihood: str,
    N_units: float,
    by: int,
    max_n: int,
) -> dict[str, Any]:
    return planning_classical(
        conf_level=conf_level,
        materiality=materiality,
        min_precision=min_precision,
        expected=expected,
        expected_type=expected_type,
        likelihood=likelihood,
        N_units=N_units if N_units > 0 else None,
        by=by,
        max_n=max_n,
    )


@jasp.step(cache="auto")
def _step_plan_bayesian(
    prior_method: str,
    likelihood: str,
    conf_level: float,
    materiality: float | None,
    min_precision: float | None,
    expected: float,
    expected_type: str,
    expected_pop_rate: float,
    N_units: float,
    ir: float,
    cr_eff: float,
    n_prior: int,
    x_prior: float,
    alpha: float,
    beta: float,
    by: int,
    max_n: int,
) -> dict[str, Any]:
    prior = audit_prior(
        method=prior_method,
        likelihood=likelihood,
        conf_level=conf_level,
        materiality=materiality,
        expected=expected_pop_rate,
        N_units=N_units if N_units > 0 else None,
        ir=ir,
        cr=cr_eff,
        n_prior=n_prior,
        x_prior=x_prior,
        alpha=alpha,
        beta=beta,
    )
    return planning_bayesian(
        prior=prior,
        conf_level=conf_level,
        materiality=materiality,
        min_precision=min_precision,
        expected=expected,
        expected_type=expected_type,
        N_units=N_units if N_units > 0 else None,
        by=by,
        max_n=max_n,
    )


# ---------------------------------------------------------------------------
# Shared report builder (also reused by workflow planning stage)
# ---------------------------------------------------------------------------


def build_prior_posterior_table(
    sec: Any,
    *,
    node_id: str,
    title: str,
    prior: dict[str, Any],
    posterior: dict[str, Any],
    conf_level: float,
    materiality: float | None,
    materiality_test: bool,
    area: str,
    N_units: float,
) -> None:
    """Emit the Prior and (Expected) Posterior Descriptive Statistics table."""
    likelihood = prior["likelihood"]
    p_d = prior["description"]
    po_d = posterior["description"]
    if po_d.get("density") != "MCMC":
        if likelihood == "poisson":
            form_pr = f"gamma(\u03b1 = {p_d['alpha']:.3g}, \u03b2 = {p_d['beta']:.3g})"
            form_po = f"gamma(\u03b1 = {po_d['alpha']:.3g}, \u03b2 = {po_d['beta']:.3g})"
        elif likelihood == "binomial":
            form_pr = f"beta(\u03b1 = {p_d['alpha']:.3g}, \u03b2 = {p_d['beta']:.3g})"
            form_po = f"beta(\u03b1 = {po_d['alpha']:.3g}, \u03b2 = {po_d['beta']:.3g})"
        else:
            form_pr = f"beta-binomial(N = {p_d.get('N', 0)}, \u03b1 = {p_d['alpha']:.3g}, \u03b2 = {p_d['beta']:.3g})"
            form_po = f"beta-binomial(N = {po_d.get('N', 0)}, \u03b1 = {po_d['alpha']:.3g}, \u03b2 = {po_d['beta']:.3g})"
    else:
        form_pr = "Nonparametric"
        form_po = "Nonparametric"

    show_hyp = materiality_test and area != "two.sided" and materiality is not None and materiality > 0
    cols = [
        jasp.TableColumn(key="v", label="", type="string"),
        jasp.TableColumn(key="form", label="Functional form", type="string"),
    ]
    if show_hyp:
        cols.extend(
            [
                jasp.TableColumn(key="hMin", label="Support H\u208b", type="number"),
                jasp.TableColumn(key="hPlus", label="Support H\u208a", type="number"),
                jasp.TableColumn(key="odds", label="Ratio H\u208b / H\u208a", type="number"),
            ]
        )
    cols.extend(
        [
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="median", label="Median", type="number"),
            jasp.TableColumn(key="mode", label="Mode", type="number"),
            jasp.TableColumn(key="bound", label=f"{conf_level * 100:.0f}% Upper bound", type="number"),
            jasp.TableColumn(key="precision", label="Precision", type="number"),
        ]
    )

    pr_s = prior["statistics"]
    po_s = posterior["statistics"]

    def _diff(a: float, b: float) -> float | None:
        if a is None or b is None or math.isnan(a) or math.isnan(b):
            return float("nan")
        return a - b

    def _ratio(a: float, b: float) -> float | None:
        if a is None or b is None or math.isnan(a) or math.isnan(b):
            return float("nan")
        if b == 0.0:
            return float("inf") if a > 0 else float("nan")
        return a / b

    row_pr: dict[str, Any] = {
        "v": "Prior",
        "form": form_pr,
        "mean": pr_s["mean"],
        "median": pr_s["median"],
        "mode": pr_s["mode"],
        "bound": pr_s["ub"],
        "precision": pr_s["precision"],
    }
    row_po: dict[str, Any] = {
        "v": "Posterior",
        "form": form_po,
        "mean": po_s["mean"],
        "median": po_s["median"],
        "mode": po_s["mode"],
        "bound": po_s["ub"],
        "precision": po_s["precision"],
    }
    row_sh: dict[str, Any] = {
        "v": "Shift",
        "form": "",
        "mean": _diff(po_s["mean"], pr_s["mean"]),
        "median": _diff(po_s["median"], pr_s["median"]),
        "mode": _diff(po_s["mode"], pr_s["mode"]),
        "bound": _diff(po_s["ub"], pr_s["ub"]),
        "precision": None,
    }

    fns: list[str] = []
    if show_hyp:
        pr_h = prior["hypotheses"]
        po_h = posterior["hypotheses"]
        row_pr["hMin"] = pr_h["p_h1"]
        row_pr["hPlus"] = pr_h["p_h0"]
        row_pr["odds"] = pr_h["odds_h1"]
        row_po["hMin"] = po_h["p_h1"]
        row_po["hPlus"] = po_h["p_h0"]
        row_po["odds"] = po_h["odds_h1"]
        row_sh["hMin"] = _ratio(po_h["p_h1"], pr_h["p_h1"])
        row_sh["hPlus"] = _ratio(po_h["p_h0"], pr_h["p_h0"])
        row_sh["odds"] = po_h["bf_h1"]
        if likelihood != "hypergeometric":
            fns.append(f"H\u208b: \u03b8 < {materiality:.3f} vs. H\u208a: \u03b8 > {materiality:.3f}.")
        else:
            km = int(math.ceil(materiality * N_units)) if N_units > 0 else 0
            fns.append(f"H\u208b: \u03b8 < {km} vs. H\u208a: \u03b8 \u2265 {km}.")

    sec.table(node_id, title, columns=cols, rows=[row_pr, row_po, row_sh], footnotes=make_footnotes(fns, prefix=f"{node_id}_fn"))


def run_planning_stage(
    report: jasp.Report,
    opts: ClassicalPlanningOptions | BayesianPlanningOptions,
    *,
    bayesian: bool,
    N_units_override: float | None = None,
    workflow: bool = False,
    book_values: Any = None,
) -> dict[str, Any] | None:
    """Shared planning stage renderer used by standalone Planning and Workflow analyses."""
    arm = compute_audit_risk_model(
        opts.conf_level,
        ir=opts.ir,
        ir_custom=opts.irCustom,
        cr=opts.cr,
        cr_custom=opts.crCustom,
        car=opts.car,
        car_custom=opts.carCustom,
    )
    N_units = float(N_units_override) if N_units_override is not None else float(opts.n_units)
    mat_val: float | None = None
    if opts.materiality_test:
        if opts.materiality_type == "materiality_rel":
            mat_val = float(opts.materiality_rel_val)
        else:
            mat_val = (float(opts.materiality_abs_val) / N_units) if N_units > 0 else 0.0
    min_prec = float(opts.min_precision_rel_val) if opts.min_precision_test else None
    exp_val = float(opts.expected_rel_val) if opts.expected_type == "expected_rel" else float(opts.expected_abs_val)

    # Procedure section (for standalone planning)
    if not workflow and opts.explanatoryText:
        with audit_section(report, "procedure", "Procedure") as psec:
            if not opts.materiality_test and not opts.min_precision_test:
                psec.text(
                    "procedure_text",
                    "Select one or both sampling objectives (performance materiality or minimum precision) to begin planning an audit sample.",
                )
            else:
                conf_disp = opts.conf_level if bayesian else (1.0 - arm["dr"])
                mat_lbl = (
                    f"{mat_val * 100:.2f}%"
                    if (opts.materiality_type == "materiality_rel" and mat_val is not None)
                    else f"{opts.materiality_abs_val:,.2f}"
                )
                parts = []
                if opts.materiality_test and not opts.min_precision_test:
                    parts.append(
                        f"The objective of this sampling procedure is to show with {conf_disp * 100:.2f}% confidence "
                        f"that the misstatement in the population is lower than the performance materiality of {mat_lbl}."
                    )
                elif not opts.materiality_test and opts.min_precision_test:
                    parts.append(
                        f"The objective of this sampling procedure is to estimate the misstatement in the population "
                        f"with {conf_disp * 100:.2f}% confidence and a minimum precision of {(min_prec or 0) * 100:.2f}%."
                    )
                else:
                    parts.append(
                        f"The objective of this sampling procedure is to show with {conf_disp * 100:.2f}% confidence "
                        f"and a precision of {(min_prec or 0) * 100:.2f}% that the misstatement in the population "
                        f"is lower than the performance materiality of {mat_lbl}."
                    )
                if bayesian:
                    parts.append(
                        "In a Bayesian analysis, the misstatement parameter \u03b8 is assigned a prior probability distribution "
                        "incorporating available audit information."
                    )
                psec.text("procedure_text", " ".join(parts))

    if not opts.materiality_test and not opts.min_precision_test:
        return None

    # ARM section when applicable
    if not workflow and opts.materiality_test and opts.prior_method == "arm":
        add_arm_section(report, arm=arm, explanatory_text=opts.explanatoryText)

    # Validate inputs
    ready = True
    error_msg: str | None = None
    if opts.materiality_test:
        if opts.materiality_type == "materiality_abs":
            if opts.materiality_abs_val <= 0 or N_units <= 0:
                ready = False
            elif opts.materiality_abs_val >= N_units:
                error_msg = "Analysis not possible: The materiality is higher than, or equal to, the total value of the population."
        else:
            if opts.materiality_rel_val <= 0:
                ready = False
    if ready and error_msg is None:
        if opts.expected_type == "expected_abs" and N_units > 0:
            if exp_val >= N_units:
                error_msg = "Analysis not possible: Expected errors are equal to, or higher than, the number of units in the population."
            elif opts.materiality_test and mat_val and exp_val > 0 and exp_val >= math.ceil(mat_val * N_units):
                error_msg = "Analysis not possible: Expected errors exceed the performance materiality."
        elif opts.expected_type == "expected_rel" and opts.materiality_test and mat_val and exp_val >= mat_val:
            error_msg = "Analysis not possible: Expected errors exceed or equal the performance materiality."
        if (not bayesian or opts.prior_method == "arm") and arm["dr"] >= 1.0:
            error_msg = "The sampling risk is equal to or higher than 100%. Adjust the risk assessments or confidence level."
        if bayesian and not opts.materiality_test and opts.prior_method in ("impartial", "arm"):
            error_msg = "Cannot use impartial or risk-assessment prior without a performance materiality objective."
        if bayesian and opts.materiality_test and mat_val and opts.prior_method in ("impartial", "arm"):
            exp_pop = getattr(opts, "expected_pop_rate", 0.0)
            if exp_pop >= mat_val:
                error_msg = "The prior expected misstatement rate in the population is larger than or equal to the performance materiality."

    plan_state: dict[str, Any] | None = None
    with audit_section(report, "planning", "Planning") as sec:
        if error_msg is not None:
            sec.diagnostic(level="error", code="planning_invalid_options", message=error_msg)
            return None

        if ready:
            try:
                if not bayesian:
                    conf_eff = 1.0 - arm["dr"] if opts.materiality_test else opts.conf_level
                    plan_state = _step_plan_classical(
                        conf_level=conf_eff,
                        materiality=mat_val,
                        min_precision=min_prec,
                        expected=exp_val,
                        expected_type=opts.expected_type,
                        likelihood=opts.likelihood,
                        N_units=N_units,
                        by=opts.by,
                        max_n=opts.max,
                    )
                else:
                    if opts.separateMisstatement and book_values is not None and len(book_values) > 0:
                        from ._jfa_engine import planning_separate_misstatement

                        pr = audit_prior(
                            method=opts.prior_method,
                            likelihood="binomial",
                            conf_level=opts.conf_level,
                            materiality=mat_val,
                            expected=getattr(opts, "expected_pop_rate", 0.0),
                            N_units=N_units if N_units > 0 else None,
                            ir=arm["ir"],
                            cr=arm["cr"] * arm["car"],
                            n_prior=getattr(opts, "n_prior", 1),
                            x_prior=getattr(opts, "x_prior", 0.0),
                            alpha=getattr(opts, "alpha", 1.0),
                            beta=getattr(opts, "beta", 1.0),
                        )
                        plan_state = planning_separate_misstatement(
                            book_values=book_values,
                            prior=pr,
                            conf_level=opts.conf_level,
                            materiality=mat_val,
                            min_precision=min_prec,
                            expected=exp_val,
                            expected_type=opts.expected_type,
                            by=opts.by,
                            max_n=opts.max,
                        )
                    else:
                        plan_state = _step_plan_bayesian(
                            prior_method=opts.prior_method,
                            likelihood=opts.likelihood,
                            conf_level=opts.conf_level,
                            materiality=mat_val,
                            min_precision=min_prec,
                            expected=exp_val,
                            expected_type=opts.expected_type,
                            expected_pop_rate=getattr(opts, "expected_pop_rate", 0.0),
                            N_units=N_units,
                            ir=arm["ir"],
                            cr_eff=arm["cr"] * arm["car"],
                            n_prior=getattr(opts, "n_prior", 1),
                            x_prior=getattr(opts, "x_prior", 0.0),
                            alpha=getattr(opts, "alpha", 1.0),
                            beta=getattr(opts, "beta", 1.0),
                            by=opts.by,
                            max_n=opts.max,
                        )
            except Exception as exc:
                sec.diagnostic(level="error", code="planning_failed", message=str(exc))
                return None

        # Explanatory text
        if opts.explanatoryText and plan_state is not None:
            dist_lbl = (
                {"poisson": "gamma", "binomial": "beta", "hypergeometric": "beta-binomial"}.get(opts.likelihood, opts.likelihood)
                if bayesian
                else opts.likelihood
            )
            sec.text(
                "planning_explanation",
                (
                    f"The minimum sample size required under the {dist_lbl} distribution, "
                    f"assuming {plan_state['x']:.3g} tolerable misstatements, is n = {plan_state['n']}."
                ),
            )

        # Planning Summary Table
        cols: list[jasp.TableColumn] = [jasp.TableColumn(key="label", label="", type="string")]
        if opts.materiality_test:
            cols.append(jasp.TableColumn(key="materiality", label="Performance materiality", type="number"))
        if opts.min_precision_test:
            cols.append(jasp.TableColumn(key="precision", label="Min. precision", type="number"))
        if opts.materiality_test and opts.prior_method == "arm":
            cols.extend(
                [
                    jasp.TableColumn(key="ir", label="Inherent risk", type="number"),
                    jasp.TableColumn(key="cr", label="Control risk", type="number"),
                    jasp.TableColumn(key="car", label="Analytical risk", type="number"),
                    jasp.TableColumn(key="dr", label="Sampling risk", type="number"),
                ]
            )
        else:
            cols.append(jasp.TableColumn(key="ar", label="Audit risk", type="number"))
        cols.append(
            jasp.TableColumn(key="x", label="Tolerable misstatements", type="string" if opts.expected_type == "expected_all" else "number")
        )
        cols.append(jasp.TableColumn(key="n", label="Minimum sample size", type="int"))

        row: dict[str, Any] = {"label": "Value"}
        if opts.materiality_test:
            row["materiality"] = mat_val
        if opts.min_precision_test:
            row["precision"] = min_prec
        if opts.materiality_test and opts.prior_method == "arm":
            row["ir"] = arm["ir"]
            row["cr"] = arm["cr"]
            row["car"] = arm["car"]
            row["dr"] = arm["dr"]
        else:
            row["ar"] = arm["ar"]

        fns: list[str] = []
        if plan_state is None:
            row["x"] = None
            row["n"] = None
            fns.append("Insufficient information: specify materiality (and population units for absolute materiality).")
        else:
            row["x"] = f"0 - {plan_state['n']}" if opts.expected_type == "expected_all" else plan_state["x"]
            row["n"] = plan_state["n"]
            if not bayesian:
                if opts.likelihood == "poisson" and mat_val:
                    fns.append(f"Minimum sample size based on Poisson distribution (\u03bb = {mat_val * plan_state['n']:.4f}).")
                elif opts.likelihood == "binomial" and mat_val:
                    fns.append(f"Minimum sample size based on binomial distribution (p = {mat_val:.4f}).")
                elif opts.likelihood == "hypergeometric" and mat_val:
                    fns.append(
                        f"Minimum sample size based on hypergeometric distribution "
                        f"(N = {int(math.ceil(N_units))}, K = {int(math.ceil(N_units * mat_val))})."
                    )
            else:
                pd = plan_state["prior"]["description"]
                fns.append(
                    f"Minimum sample size based on {pd['density']} distribution "
                    f"(\u03b1 = {pd['alpha']:.3f}, \u03b2 = {pd['beta']:.3f})."
                )
            if N_units > 0:
                if plan_state["n"] > N_units:
                    fns.append(f"Warning: Minimum sample size ({plan_state['n']}) exceeds population units ({int(math.ceil(N_units))}).")
                else:
                    fns.append(f"Based on this sample size, the selection interval spans {N_units / plan_state['n']:.2f} units.")

        sec.table("planning_summary", "Planning Summary", columns=cols, rows=[row], footnotes=make_footnotes(fns, prefix="plan_fn"))

        if plan_state is None:
            return None

        # Bayesian Prior & Expected Posterior Table
        if bayesian and opts.tablePrior and plan_state.get("prior") and plan_state.get("posterior"):
            build_prior_posterior_table(
                sec,
                node_id="planning_prior_posterior",
                title="Descriptive Statistics for Prior and Expected Posterior Distribution",
                prior=plan_state["prior"],
                posterior=plan_state["posterior"],
                conf_level=opts.conf_level,
                materiality=mat_val,
                materiality_test=opts.materiality_test,
                area="less",
                N_units=N_units,
            )

        # Sample Size Comparison Plots
        if opts.plotSampleSizes and opts.materiality_test and not opts.separateMisstatement:
            liks = ["poisson", "binomial", "hypergeometric"] if N_units > 0 else ["poisson", "binomial"]
            lbls = (
                (["Gamma", "Beta", "Beta-binomial"] if N_units > 0 else ["Gamma", "Beta"])
                if bayesian
                else (["Poisson", "Binomial", "Hypergeometric"] if N_units > 0 else ["Poisson", "Binomial"])
            )
            comp_n: list[int] = []
            comp_k: list[float] = []
            comp_lbls: list[str] = []
            for lk, lb in zip(liks, lbls):
                try:
                    if not bayesian:
                        conf_eff = 1.0 - arm["dr"]
                        st_c = _step_plan_classical(
                            conf_eff, mat_val, min_prec, exp_val, opts.expected_type, lk, N_units, opts.by, opts.max
                        )
                    else:
                        st_c = _step_plan_bayesian(
                            opts.prior_method,
                            lk,
                            opts.conf_level,
                            mat_val,
                            min_prec,
                            exp_val,
                            opts.expected_type,
                            getattr(opts, "expected_pop_rate", 0.0),
                            N_units,
                            arm["ir"],
                            arm["cr"] * arm["car"],
                            getattr(opts, "n_prior", 1),
                            getattr(opts, "x_prior", 0.0),
                            getattr(opts, "alpha", 1.0),
                            getattr(opts, "beta", 1.0),
                            opts.by,
                            opts.max,
                        )
                    comp_lbls.append(lb)
                    comp_n.append(st_c["n"])
                    comp_k.append(st_c["x"])
                except Exception:
                    pass
            if comp_lbls:
                sec.plot(
                    "planning_compare_distributions",
                    "Minimum Sample Sizes Across Probability Distributions",
                    plot_sample_size_distributions(comp_lbls, comp_n, comp_k),
                )

            err_ks: list[int] = []
            err_ns: list[int] = []
            for k_err in range(4):
                try:
                    if not bayesian:
                        st_e = _step_plan_classical(
                            1.0 - arm["dr"], mat_val, min_prec, float(k_err), "expected_abs", opts.likelihood, N_units, opts.by, opts.max
                        )
                    else:
                        st_e = _step_plan_bayesian(
                            opts.prior_method,
                            opts.likelihood,
                            opts.conf_level,
                            mat_val,
                            min_prec,
                            float(k_err),
                            "expected_abs",
                            getattr(opts, "expected_pop_rate", 0.0),
                            N_units,
                            arm["ir"],
                            arm["cr"] * arm["car"],
                            getattr(opts, "n_prior", 1),
                            getattr(opts, "x_prior", 0.0),
                            getattr(opts, "alpha", 1.0),
                            getattr(opts, "beta", 1.0),
                            opts.by,
                            opts.max,
                        )
                    err_ks.append(k_err)
                    err_ns.append(st_e["n"])
                except Exception:
                    pass
            if err_ks:
                sec.plot(
                    "planning_compare_errors",
                    "Minimum Sample Sizes Across Expected Errors",
                    plot_sample_size_errors(err_ks, err_ns),
                )

        # Classical Implied Error Distribution Plot
        if not bayesian and opts.plotErrorDist and mat_val is not None and mat_val > 0:
            lk_title = {"poisson": "Poisson", "binomial": "Binomial", "hypergeometric": "Hypergeometric"}.get(
                opts.likelihood, opts.likelihood
            )
            sec.plot(
                "planning_error_dist",
                f"Presumed {lk_title} Distribution",
                plot_classical_error_dist(
                    likelihood=opts.likelihood,
                    n=plan_state["n"],
                    x_expected=plan_state["x"],
                    materiality=mat_val,
                    N_units=N_units,
                ),
            )

        # Bayesian Prior & Expected Posterior Plot
        if bayesian and opts.plotPrior and plan_state.get("prior"):
            p_title = "Prior and Expected Posterior Distribution" if opts.plotPriorWithPosterior else "Prior Distribution"
            sec.plot(
                "planning_prior_posterior_plot",
                p_title,
                plot_audit_prior_posterior(
                    prior=plan_state["prior"],
                    posterior=plan_state.get("posterior"),
                    materiality=mat_val,
                    conf_level=opts.conf_level,
                    alternative="less",
                    show_posterior=opts.plotPriorWithPosterior,
                    show_info=False,
                ),
            )

        # Bayesian Prior Predictive Plot
        if bayesian and opts.plotPriorPredictive and opts.likelihood != "hypergeometric" and plan_state.get("prior"):
            sec.plot(
                "planning_prior_predictive",
                "Prior Predictive Distribution",
                plot_predictive_dist(dist_obj=plan_state["prior"], size=plan_state["n"], title_prefix="Prior"),
            )

    return plan_state


# ---------------------------------------------------------------------------
# Registered NEO Analyses
# ---------------------------------------------------------------------------


@jasp.analysis("auditClassicalPlanning", options_model=ClassicalPlanningOptions)
def run_classical_planning(opts: ClassicalPlanningOptions) -> jasp.Report:
    report = jasp.Report()
    run_planning_stage(report, opts, bayesian=False, workflow=False)
    return report


@jasp.analysis("auditBayesianPlanning", options_model=BayesianPlanningOptions)
def run_bayesian_planning(opts: BayesianPlanningOptions) -> jasp.Report:
    report = jasp.Report()
    run_planning_stage(report, opts, bayesian=True, workflow=False)
    return report
