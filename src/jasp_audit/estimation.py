"""Classical and Bayesian True Value Estimation analyses (`auditClassicalEstimation`, `auditBayesianEstimation`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

import jasp

from ._common import (
    audit_section,
    coerce_prob,
    coerce_single_var,
    currency_column_meta,
    currency_format_spec,
    display_col_name,
    exact_decimal_sum,
    make_footnotes,
)
from ._jfa_engine import bayesian_estimation, classical_estimation
from ._plots import plot_book_audit_scatter, plot_estimation_prior_posterior


class ClassicalEstimationOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    bookValues: str = jasp.Var(min_numeric_levels=1)
    auditValues: str = jasp.Var(min_numeric_levels=1)
    confidence: float = 0.95
    populationSize: int = 0
    populationValue: float = 0.0
    estimator: str = "regression"
    explanatoryText: bool = True
    requiredSampleSizeTable: bool = False
    requiredUncertainty: float = 1000.0
    correlationPlot: bool = False

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        d = dict(raw)
        for k in ("bookValues", "auditValues"):
            if k in d:
                d[k] = coerce_single_var(d[k])
        if "confidence" in d:
            d["confidence"] = coerce_prob(d["confidence"], default=0.95)
        return d


class BayesianEstimationOptions(ClassicalEstimationOptions):
    priorSetup: str = "priorDefault"
    priorMu: float = 0.0
    priorKappa: float = 0.0
    priorSigma2: float = 0.0
    priorNu: float = -1.0
    priorAndPosteriorPlot: bool = False


@jasp.step(cache="auto", max_rows=500_000)
def _step_classical_estimation(
    view: jasp.DatasetView,
    book_col: str,
    audit_col: str,
    estimator: str,
    N: int,
    B: float,
    confidence: float,
    required_uncertainty: float,
) -> dict[str, Any]:
    cols = [c for c in [book_col, audit_col] if c]
    df = view.to_polars(include_row_id=True).drop_nulls(cols)
    audit_arr = df[audit_col].cast(pl.Float64).to_numpy()
    book_arr = df[book_col].cast(pl.Float64).to_numpy() if book_col else None
    if not np.all(np.isfinite(audit_arr)) or (book_arr is not None and not np.all(np.isfinite(book_arr))):
        raise ValueError("Variables contain non-finite values.")
    res = classical_estimation(
        estimator=estimator,
        audit_values=audit_arr,
        book_values=book_arr,
        N=N,
        B=B,
        confidence=confidence,
        required_uncertainty=required_uncertainty,
    )
    res["audit_arr"] = audit_arr
    res["book_arr"] = book_arr
    res["row_ids"] = df["__row_id"].to_list()
    res["sample_book_sum"] = exact_decimal_sum(df[book_col])[0] if book_col else 0.0
    return res


@jasp.step(cache="auto", max_rows=500_000)
def _step_bayesian_estimation(
    view: jasp.DatasetView,
    book_col: str,
    audit_col: str,
    estimator: str,
    N: int,
    B: float,
    confidence: float,
    prior_setup: str,
    prior_mu: float,
    prior_kappa: float,
    prior_sigma2: float,
    prior_nu: float,
) -> dict[str, Any]:
    cols = [c for c in [book_col, audit_col] if c]
    df = view.to_polars(include_row_id=True).drop_nulls(cols)
    audit_arr = df[audit_col].cast(pl.Float64).to_numpy()
    book_arr = df[book_col].cast(pl.Float64).to_numpy() if book_col else None
    if not np.all(np.isfinite(audit_arr)) or (book_arr is not None and not np.all(np.isfinite(book_arr))):
        raise ValueError("Variables contain non-finite values.")
    res = bayesian_estimation(
        estimator=estimator,
        audit_values=audit_arr,
        book_values=book_arr,
        N=N,
        B=B,
        confidence=confidence,
        prior_setup=prior_setup,
        prior_mu=prior_mu,
        prior_kappa=prior_kappa,
        prior_sigma2=prior_sigma2,
        prior_nu=prior_nu,
    )
    res["n"] = len(audit_arr)
    res["audit_arr"] = audit_arr
    res["book_arr"] = book_arr
    res["row_ids"] = df["__row_id"].to_list()
    res["sample_book_sum"] = exact_decimal_sum(df[book_col])[0] if book_col else 0.0
    return res


_EST_TITLES = {
    "mpu": "Direct Estimator",
    "difference": "Difference Estimator",
    "ratio": "Ratio Estimator",
    "regression": "Regression Estimator",
}


def _estimation_ready(data: jasp.Dataset, opts: ClassicalEstimationOptions) -> bool:
    if not opts.auditValues or opts.auditValues not in data.columns or opts.populationSize <= 0:
        return False
    if opts.estimator == "mpu":
        return True
    return bool(opts.bookValues and opts.bookValues in data.columns and opts.populationValue != 0)


@jasp.analysis("auditClassicalEstimation", options_model=ClassicalEstimationOptions)
def run_classical_estimation(data: jasp.Dataset, opts: ClassicalEstimationOptions) -> jasp.Report:
    report = jasp.Report()
    title = _EST_TITLES.get(opts.estimator, "Estimation")
    ci_pct = f"{opts.confidence * 100:.0f}%"
    curr_meta = currency_column_meta(data, opts.bookValues, opts.auditValues)
    book_meta = currency_column_meta(data, opts.bookValues) or curr_meta
    audit_meta = currency_column_meta(data, opts.auditValues) or curr_meta
    curr_fmt = currency_format_spec(data, opts.bookValues, opts.auditValues)
    cols = [
        jasp.TableColumn(key="estimate", label="Point estimate", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="uncertainty", label="Precision", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="lower", label=f"{ci_pct} CI Lower", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="upper", label=f"{ci_pct} CI Upper", type="number", format_spec=curr_fmt),
    ]

    if not _estimation_ready(data, opts):
        fn = (
            "Please specify the population size and your audit values."
            if opts.estimator == "mpu"
            else "Please specify the population size, population value, and your sample variables."
        )
        report.table("estimation_table", title, columns=cols, rows=[], footnotes=make_footnotes([fn], prefix="est_fn"))
        return report

    needed = [c for c in [opts.bookValues, opts.auditValues] if c and c in data.columns]
    view = data.select(list(dict.fromkeys(needed)))
    try:
        res = _step_classical_estimation(
            view,
            opts.bookValues if opts.bookValues in data.columns else "",
            opts.auditValues,
            opts.estimator,
            int(opts.populationSize),
            float(opts.populationValue),
            float(opts.confidence),
            float(opts.requiredUncertainty),
        )
    except Exception as exc:
        report.diagnose(level="error", code="estimation_error", message=str(exc))
        return report

    if opts.explanatoryText:
        with audit_section(report, "calculations", "Calculations") as sec:
            sec.text(
                "calc_summary",
                (
                    f"Using the {title.lower()} with N = {res['N']}, n = {res['n']}, "
                    f"and {ci_pct} confidence (t = {res['t_val']:.3f}), the estimated true population value is "
                    f"{res['estimate']:,.2f} \u00b1 {res['uncertainty']:,.2f} "
                    f"(CI: [{res['lower']:,.2f}, {res['upper']:,.2f}])."
                ),
            )

    fns: list[str] = []
    if opts.explanatoryText:
        fns.append("Displayed numbers are exact and may differ slightly from rounded numbers in explanatory text.")
    if res["n"] > opts.populationSize:
        fns.append("Warning: The number of items in the population is lower than the number of items in the sample.")
    if opts.estimator != "mpu" and res["sample_book_sum"] > opts.populationValue:
        fns.append("Warning: The sum of sample book values exceeds the specified population value.")

    report.table(
        "estimation_table",
        title,
        columns=cols,
        rows=[
            {
                "estimate": res["estimate"],
                "uncertainty": res["uncertainty"],
                "lower": res["lower"],
                "upper": res["upper"],
            }
        ],
        footnotes=make_footnotes(fns, prefix="est_fn"),
    )

    if opts.requiredSampleSizeTable:
        report.table(
            "required_sample_size",
            "Required Sample Size",
            columns=[
                jasp.TableColumn(key="realUncertainty", label="Achieved precision", type="number", format_spec=curr_fmt),
                jasp.TableColumn(key="ncurrent", label="Current n", type="int"),
                jasp.TableColumn(key="uncertainty", label="Required precision", type="number", format_spec=curr_fmt),
                jasp.TableColumn(key="n", label="Required n", type="int"),
                jasp.TableColumn(key="nextra", label="Additional n", type="int"),
            ],
            rows=[
                {
                    "realUncertainty": res["uncertainty"],
                    "ncurrent": res["n"],
                    "uncertainty": res["required_uncertainty"],
                    "n": res["required_n"],
                    "nextra": res["additional_n"],
                }
            ],
        )

    if opts.correlationPlot and opts.estimator != "mpu" and res["book_arr"] is not None:
        report.plot(
            "estimation_scatter",
            "Scatter Plot",
            plot_book_audit_scatter(
                book_values=res["book_arr"],
                audit_values=res["audit_arr"],
                row_ids=res["row_ids"],
                show_correlation=True,
                book_label=display_col_name(data, opts.bookValues) or "Book values",
                audit_label=display_col_name(data, opts.auditValues) or "Audit values",
                book_meta=book_meta,
                audit_meta=audit_meta,
            ),
        )
    return report


@jasp.analysis("auditBayesianEstimation", options_model=BayesianEstimationOptions)
def run_bayesian_estimation(data: jasp.Dataset, opts: BayesianEstimationOptions) -> jasp.Report:
    report = jasp.Report()
    title = f"Bayesian {_EST_TITLES.get(opts.estimator, 'Estimation')}"
    ci_pct = f"{opts.confidence * 100:.0f}%"
    curr_meta = currency_column_meta(data, opts.bookValues, opts.auditValues)
    book_meta = currency_column_meta(data, opts.bookValues) or curr_meta
    audit_meta = currency_column_meta(data, opts.auditValues) or curr_meta
    curr_fmt = currency_format_spec(data, opts.bookValues, opts.auditValues)
    cols = [
        jasp.TableColumn(key="estimate", label="Posterior mode", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="uncertainty", label="Precision", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="lower", label=f"{ci_pct} CrI Lower", type="number", format_spec=curr_fmt),
        jasp.TableColumn(key="upper", label=f"{ci_pct} CrI Upper", type="number", format_spec=curr_fmt),
    ]

    if not _estimation_ready(data, opts):
        fn = (
            "Please specify the population size and your audit values."
            if opts.estimator == "mpu"
            else "Please specify the population size, population value, and your sample variables."
        )
        report.table("bayesian_estimation_table", title, columns=cols, rows=[], footnotes=make_footnotes([fn], prefix="best_fn"))
        return report

    needed = [c for c in [opts.bookValues, opts.auditValues] if c and c in data.columns]
    view = data.select(list(dict.fromkeys(needed)))
    try:
        res = _step_bayesian_estimation(
            view,
            opts.bookValues if opts.bookValues in data.columns else "",
            opts.auditValues,
            opts.estimator,
            int(opts.populationSize),
            float(opts.populationValue),
            float(opts.confidence),
            opts.priorSetup,
            float(opts.priorMu),
            float(opts.priorKappa),
            float(opts.priorSigma2),
            float(opts.priorNu),
        )
    except Exception as exc:
        report.diagnose(level="error", code="bayesian_estimation_error", message=str(exc))
        return report

    fns: list[str] = []
    if res["n"] > opts.populationSize:
        fns.append("Warning: The number of items in the population is lower than the number of items in the sample.")
    if opts.estimator != "mpu" and res["sample_book_sum"] > opts.populationValue:
        fns.append("Warning: The sum of sample book values exceeds the specified population value.")

    report.table(
        "bayesian_estimation_table",
        title,
        columns=cols,
        rows=[
            {
                "estimate": res["estimate"],
                "uncertainty": res["uncertainty"],
                "lower": res["lower"],
                "upper": res["upper"],
            }
        ],
        footnotes=make_footnotes(fns, prefix="best_fn"),
    )

    if opts.correlationPlot and opts.estimator != "mpu" and res["book_arr"] is not None:
        report.plot(
            "bayesian_estimation_scatter",
            "Scatter Plot",
            plot_book_audit_scatter(
                book_values=res["book_arr"],
                audit_values=res["audit_arr"],
                row_ids=res["row_ids"],
                show_correlation=True,
                book_label=display_col_name(data, opts.bookValues) or "Book values",
                audit_label=display_col_name(data, opts.auditValues) or "Audit values",
                book_meta=book_meta,
                audit_meta=audit_meta,
            ),
        )

    if opts.priorAndPosteriorPlot:
        report.plot(
            "bayesian_estimation_prior_posterior",
            "Prior and Posterior Distribution",
            plot_estimation_prior_posterior(res, value_meta=curr_meta),
        )

    return report
