"""Benford's Law and Uniform Digit Auditing analysis (`auditClassicalBenfordsLaw`).

Powered by `jaspbayes_rs.multinomial_bf` & `jaspbayes_rs.binomial_bf` for exact
Dirichlet-Multinomial and per-digit Beta(1, 1) Bayes factors.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

import jasp

from ._common import (
    audit_section,
    bf_column_title,
    coerce_prob,
    coerce_single_var,
    currency_format_spec,
    display_col_name,
    exact_decimal_strings,
    format_bf_value,
    format_pval_text,
    make_footnotes,
)
from ._jfa_engine import digit_test
from ._plots import (
    plot_benford_observed_expected,
    plot_bf_robustness_concentration,
    plot_sequential_bf,
)


class BenfordsLawOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    values: str = jasp.Var(min_numeric_levels=1)
    confidence: float = 0.95
    distribution: str = "benford"
    digits: str = "first"
    bayesFactorType: str = "BF10"
    explanatoryText: bool = True
    summaryTable: bool = True
    confidenceInterval: bool = False
    expectedCounts: bool = False
    matchTable: bool = False
    match: int = 1
    benfordsLawPlot: bool = False
    robustnessPlot: bool = False
    sequentialPlot: bool = False
    concentration: float = 1.0

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        d = dict(raw)
        if "values" in d:
            d["values"] = coerce_single_var(d["values"])
        if "confidence" in d:
            d["confidence"] = coerce_prob(d["confidence"], default=0.95)
        return d


@jasp.step(cache="auto", max_rows=500_000)
def _step_digit_test(
    view: jasp.DatasetView,
    val_col: str,
    check: str,
    reference: str,
    conf_level: float,
    concentration: float,
) -> dict[str, Any]:
    df = view.to_polars(include_row_id=True).drop_nulls([val_col])
    exact_strs = exact_decimal_strings(df[val_col])
    vals = df[val_col].cast(pl.Float64).to_numpy()
    if not np.all(np.isfinite(vals)):
        raise ValueError("Selected variable contains non-finite values.")
    res = digit_test(
        vals,
        check=check,
        reference=reference,
        conf_level=conf_level,
        concentration=concentration,
        exact_strings=exact_strs,
    )
    res["raw_values"] = vals
    res["rows_1based"] = (df["__row_id"].to_numpy() + 1).tolist()
    return res


@jasp.analysis("auditClassicalBenfordsLaw", options_model=BenfordsLawOptions)
def run_benfords_law(data: jasp.Dataset, opts: BenfordsLawOptions) -> jasp.Report:
    report = jasp.Report()
    dist_title = "Benford's Law" if opts.distribution == "benford" else "Uniform Distribution"
    dist_prose = "Benford's law" if opts.distribution == "benford" else "the uniform distribution"
    digit_col_title = {"first": "Leading digit", "firsttwo": "Leading digits", "last": "Last digit"}.get(opts.digits, "Digit")

    if opts.explanatoryText:
        alpha_pct = f"{(1.0 - opts.confidence) * 100:.2f}%"
        with audit_section(report, "procedure", "Procedure") as psec:
            if opts.distribution == "benford":
                psec.text(
                    "procedure_text",
                    (
                        "Benford's law states that in many naturally occurring collections of numerical observations, "
                        "the leading significant digit is likely to be small. The goal of this procedure is to test "
                        f"whether the selected digits follow Benford's law at a type-I error rate of {alpha_pct}."
                    ),
                )
            else:
                psec.text(
                    "procedure_text",
                    (
                        "The uniform distribution assigns equal probability to all possible digits. "
                        "The goal of this procedure is to test whether the selected digits follow "
                        f"the uniform distribution at a type-I error rate of {alpha_pct}."
                    ),
                )

    ready = bool(opts.values and opts.values in data.columns)
    bf_title = bf_column_title(opts.bayesFactorType)
    sec_title = "Assessing Benford's Law" if opts.distribution == "benford" else "Assessing the Uniform Distribution"

    res: dict[str, Any] | None = None
    with audit_section(report, "benfords_law", sec_title) as sec:
        if ready:
            try:
                res = _step_digit_test(
                    data.select([opts.values]),
                    opts.values,
                    opts.digits,
                    opts.distribution,
                    float(opts.confidence),
                    float(opts.concentration),
                )
            except Exception as exc:
                sec.diagnostic(level="error", code="benford_error", message=str(exc))
                return report

        # Table 1: Omnibus Test
        omni_cols = [
            jasp.TableColumn(key="test", label="", type="string"),
            jasp.TableColumn(key="N", label="n", type="int"),
            jasp.TableColumn(key="mad", label="MAD", type="number"),
            jasp.TableColumn(key="value", label="X\u00b2", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
            jasp.TableColumn(key="bf", label=bf_title, type="number"),
        ]
        omni_fns = [
            f"The null hypothesis specifies that the digits ({'10 - 99' if opts.digits == 'firsttwo' else '1 - 9'}) follow {dist_prose}."
        ]
        omni_rows: list[dict[str, Any]] = []
        if res is not None:
            val_label = display_col_name(data, opts.values)
            omni_rows.append(
                {
                    "test": val_label,
                    "N": res["n"],
                    "mad": res["mad"],
                    "value": res["chi2"],
                    "df": res["df"],
                    "pvalue": res["pvalue"],
                    "bf": format_bf_value(res["bf10"], opts.bayesFactorType),
                }
            )
            k_sub = "\u2089\u2089" if opts.digits == "firsttwo" else "\u2089"
            omni_fns.append(
                f"Bayes factor computed using a Dirichlet(\u03b1\u2081, ..., \u03b1{k_sub}) prior with \u03b1 = {opts.concentration:g}. "
                f"Mantissa arc test L\u00b2 = {res['mantissa_l2']:.4f} (p = {format_pval_text(res['mantissa_p'])})."
            )
            if any(e < 5.0 for e in res["expected"]):
                omni_fns.append("Warning: The p-value may be unreliable because some expected counts are lower than 5.")

        sec.table(
            "omnibus_test",
            f"Omnibus Test - {dist_title}",
            columns=omni_cols,
            rows=omni_rows,
            footnotes=make_footnotes(omni_fns, prefix="benf_omni_fn"),
        )

        # Table 2: Frequency Table
        if opts.summaryTable:
            f_cols = [
                jasp.TableColumn(key="digit", label=digit_col_title, type="int"),
                jasp.TableColumn(key="count", label="Count", type="int"),
                jasp.TableColumn(key="obs", label="Relative frequency", type="number"),
            ]
            if opts.confidenceInterval:
                ci_lbl = f"{opts.confidence * 100:.0f}% CI"
                f_cols.append(jasp.TableColumn(key="lb", label=f"{ci_lbl} Lower", type="number"))
                f_cols.append(jasp.TableColumn(key="ub", label=f"{ci_lbl} Upper", type="number"))
            if opts.expectedCounts:
                f_cols.append(jasp.TableColumn(key="exp_count", label="Expected count", type="number"))
            f_cols.extend(
                [
                    jasp.TableColumn(key="exp", label=dist_title, type="number"),
                    jasp.TableColumn(key="pval", label="p", type="pvalue"),
                    jasp.TableColumn(key="bf", label=bf_title, type="number"),
                ]
            )
            f_rows: list[dict[str, Any]] = []
            f_fns = [f"Null hypothesis: each digit's relative frequency equals its expected frequency under {dist_prose}."]
            if res is not None:
                for pr in res["per_digit"]:
                    rr: dict[str, Any] = {
                        "digit": pr["digit"],
                        "count": pr["count"],
                        "obs": pr["obs"],
                        "exp": pr["exp"],
                        "pval": pr["pval"],
                        "bf": format_bf_value(pr["bf10"], opts.bayesFactorType),
                    }
                    if opts.confidenceInterval:
                        rr["lb"] = pr["lb"]
                        rr["ub"] = pr["ub"]
                    if opts.expectedCounts:
                        rr["exp_count"] = pr["exp_count"]
                    f_rows.append(rr)
                f_fns.append("Per-digit Bayes factors use a Beta(1, 1) prior; p-values and CIs use exact binomial tests.")
            sec.table("frequency_table", "Frequency Table", columns=f_cols, rows=f_rows, footnotes=make_footnotes(f_fns, prefix="benf_freq_fn"))

        # Table 3: Matched Rows
        if opts.matchTable:
            curr_fmt = currency_format_spec(data, opts.values) if ready else None
            m_cols = [
                jasp.TableColumn(key="row", label="Row", type="int"),
                jasp.TableColumn(key="value", label="Value", type="number", format_spec=curr_fmt),
            ]
            m_rows: list[dict[str, Any]] = []
            m_fns: list[str] = []
            if opts.digits != "firsttwo" and not (1 <= opts.match <= 9):
                m_fns.append("Warning: The requested digit must be between 1 and 9.")
            elif opts.digits == "firsttwo" and not (10 <= opts.match <= 99):
                m_fns.append("Warning: The requested digit must be between 10 and 99.")
            elif res is not None:
                d_all = res["digits_all"]
                raw_v = res["raw_values"]
                r_1b = res["rows_1based"]
                for idx in np.where(d_all == opts.match)[0].tolist():
                    m_rows.append({"row": int(r_1b[idx]), "value": float(raw_v[idx])})
            sec.table(
                "matched_rows",
                f"Rows Matched to {digit_col_title} {opts.match}",
                columns=m_cols,
                rows=m_rows,
                footnotes=make_footnotes(m_fns, prefix="benf_match_fn"),
            )

        # Plots
        if res is not None:
            if opts.benfordsLawPlot:
                sec.plot(
                    "benford_observed_expected_plot",
                    "Observed vs. Expected Relative Frequencies",
                    plot_benford_observed_expected(
                        digits=res["digits"],
                        obs_props=res["obs_props"],
                        exp_props=res["exp_props"],
                        reference_label=dist_title,
                        digit_label=digit_col_title,
                    ),
                )
            if opts.robustnessPlot:
                sec.plot(
                    "benford_robustness_plot",
                    "Bayes Factor Robustness Plot",
                    plot_bf_robustness_concentration(
                        concentrations=res["robustness"]["concentration"],
                        bf10_vals=res["robustness"]["bf10"],
                        user_concentration=opts.concentration,
                        bf_type=opts.bayesFactorType,
                    ),
                )
            if opts.sequentialPlot:
                seq = res["sequential"]
                sec.plot(
                    "benford_sequential_plot",
                    "Sequential Analysis Plot",
                    plot_sequential_bf(
                        n_vals=seq["n"],
                        bf_vals=seq["bf10_user"],
                        bf_type=opts.bayesFactorType,
                        extra_series={"Uniform (\u03b1 = 1)": seq["bf10_a1"], "Concentrated (\u03b1 = 10)": seq["bf10_a10"]},
                    ),
                )

    if res is not None and opts.explanatoryText:
        with audit_section(report, "conclusion", "Conclusion") as csec:
            rej = res["pvalue"] < (1.0 - opts.confidence)
            bf01 = (1.0 / res["bf10"]) if res["bf10"] > 0 else float("inf")
            csec.text(
                "conclusion_text",
                (
                    f"The p-value is {format_pval_text(res['pvalue'])} and the null hypothesis that the digits "
                    f"follow {dist_prose} {'is rejected' if rej else 'is not rejected'}. "
                    f"The Bayes factor indicates the data are {bf01:.3g} times more likely under the null "
                    "hypothesis than under the alternative hypothesis."
                ),
            )

    return report
