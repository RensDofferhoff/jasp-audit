"""Repeated Values / Number Bunching Analysis (`auditClassicalNumberBunching`).

Implements Simonsohn (2019) number-bunching forensic test (average frequency & entropy)
with cancellation-safe deterministic decimal-shuffling permutation testing.
"""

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
    format_pval_text,
    make_footnotes,
)
from ._jfa_engine import repeated_test
from ._plots import plot_number_bunching_sim, plot_number_bunching_values


class NumberBunchingOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    values: str = jasp.Var(min_numeric_levels=1)
    avgFrequency: bool = True
    entropy: bool = False
    shuffle: str = "lasttwo"
    explanatoryText: bool = True
    confidence: float = 0.95
    correlationTable: bool = True
    summaryTable: bool = False
    numberBunchingSimulationPlots: bool = False
    numberBunchingHistogram: bool = False
    noHeads: int = 0
    noSamples: int = 500
    seed: int = 1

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
def _step_repeated_test(
    view: jasp.DatasetView,
    val_col: str,
    shuffle: str,
    no_samples: int,
    seed: int,
) -> dict[str, Any]:
    df = view.to_polars().drop_nulls([val_col])
    arr = df[val_col].cast(pl.Float64).to_numpy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("Selected variable contains non-finite values.")
    return repeated_test(arr, shuffle=shuffle, samples=no_samples, seed=seed)


@jasp.analysis("auditClassicalNumberBunching", options_model=NumberBunchingOptions)
def run_number_bunching(data: jasp.Dataset, opts: NumberBunchingOptions) -> jasp.Report:
    report = jasp.Report()

    if opts.explanatoryText:
        alpha_pct = f"{(1.0 - opts.confidence) * 100:.2f}%"
        with audit_section(report, "procedure", "Procedure") as psec:
            psec.text(
                "procedure_text",
                (
                    "This procedure analyzes the frequency with which entire numerical values repeat within a dataset "
                    "(number-bunching; Simonsohn, 2019). The null hypothesis of no unexpected excess of repeated values "
                    f"is tested at a type-I error rate of {alpha_pct}, assuming integer and decimal parts are independent."
                ),
            )

    ready = bool(opts.values and opts.values in data.columns)
    res: dict[str, Any] | None = None

    with audit_section(report, "number_bunching", "Assessing Repeated Values") as sec:
        if ready:
            try:
                res = _step_repeated_test(
                    data.select([opts.values]),
                    opts.values,
                    opts.shuffle,
                    int(opts.noSamples),
                    int(opts.seed),
                )
            except Exception as exc:
                sec.diagnostic(level="error", code="number_bunching_error", message=str(exc))
                return report

        # Table 1: Repeated Values Test
        t_cols = [
            jasp.TableColumn(key="name", label="", type="string"),
            jasp.TableColumn(key="N", label="n", type="int"),
        ]
        if opts.avgFrequency:
            t_cols.extend(
                [
                    jasp.TableColumn(key="avgFreq", label="Average frequency", type="number"),
                    jasp.TableColumn(key="pvalue1", label="p (Frequency)", type="pvalue"),
                ]
            )
        if opts.entropy:
            t_cols.extend(
                [
                    jasp.TableColumn(key="entropy", label="Entropy (S)", type="number"),
                    jasp.TableColumn(key="pvalue2", label="p (Entropy)", type="pvalue"),
                ]
            )
        t_rows: list[dict[str, Any]] = []
        if res is not None:
            row: dict[str, Any] = {"name": display_col_name(data, opts.values), "N": res["n"]}
            if opts.avgFrequency:
                row["avgFreq"] = res["avg_frequency"]
                row["pvalue1"] = res["pvalue_af"]
            if opts.entropy:
                row["entropy"] = res["entropy"]
                row["pvalue2"] = res["pvalue_entropy"]
            t_rows.append(row)

        sec.table(
            "repeated_values_test",
            "Repeated Values Test",
            columns=t_cols,
            rows=t_rows,
            footnotes=make_footnotes(
                [f"Displayed p-values are one-sided and computed from {opts.noSamples} shuffled samples."],
                prefix="nb_test_fn",
            ),
        )

        # Table 2: Assumption Checks
        if opts.correlationTable:
            c_cols = [
                jasp.TableColumn(key="pair", label="Pair", type="string"),
                jasp.TableColumn(key="n", label="n", type="int"),
                jasp.TableColumn(key="cor", label="r", type="number"),
                jasp.TableColumn(key="t", label="t", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
            ]
            c_rows: list[dict[str, Any]] = []
            if res is not None:
                vc = res["value_cor"]
                c_rows.append(
                    {
                        "pair": "Integer values - Decimal values",
                        "n": vc["n"],
                        "cor": vc["r"],
                        "t": vc["t"],
                        "df": vc["df"],
                        "pvalue": vc["p"],
                    }
                )
                if opts.avgFrequency and opts.entropy:
                    sc = res["sim_cor"]
                    c_rows.append(
                        {
                            "pair": "Samples frequency - Samples entropy",
                            "n": sc["n"],
                            "cor": sc["r"],
                            "t": sc["t"],
                            "df": sc["df"],
                            "pvalue": sc["p"],
                        }
                    )
            sec.table(
                "assumption_checks",
                "Assumption Checks",
                columns=c_cols,
                rows=c_rows,
                footnotes=make_footnotes(["Two-sided test against H\u2080: r = 0."], prefix="nb_cor_fn"),
            )

        # Table 3: Frequency Table of Unique Values
        if opts.summaryTable:
            curr_fmt = currency_format_spec(data, opts.values)
            f_cols = [
                jasp.TableColumn(key="values", label="Value", type="number", format_spec=curr_fmt),
                jasp.TableColumn(key="counts", label="Count", type="int"),
                jasp.TableColumn(key="percentage", label="Percentage", type="number"),
            ]
            f_rows: list[dict[str, Any]] = []
            if res is not None:
                u_vals = res["unique_values"]
                u_cnts = res["unique_counts"]
                n_tot = float(res["n"])
                order = np.lexsort((u_vals, -u_cnts))
                for idx in order.tolist():
                    f_rows.append(
                        {
                            "values": float(u_vals[idx]),
                            "counts": int(u_cnts[idx]),
                            "percentage": float(u_cnts[idx]) / n_tot,
                        }
                    )
            sec.table("frequency_table", "Frequency Table", columns=f_cols, rows=f_rows)

        # Plots
        if res is not None:
            if opts.numberBunchingSimulationPlots:
                if opts.avgFrequency:
                    sec.plot(
                        "sim_frequency_plot",
                        "Observed vs. Expected Average Frequency",
                        plot_number_bunching_sim(
                            simulated=res["bs_af"],
                            observed=res["avg_frequency"],
                            x_label="Average frequency",
                        ),
                    )
                if opts.entropy:
                    sec.plot(
                        "sim_entropy_plot",
                        "Observed vs. Expected Entropy",
                        plot_number_bunching_sim(
                            simulated=res["bs_entropy"],
                            observed=res["entropy"],
                            x_label="Entropy",
                        ),
                    )
            if opts.numberBunchingHistogram:
                sec.plot(
                    "individual_values_histogram",
                    "Histogram of Individual Values",
                    plot_number_bunching_values(
                        unique_values=res["unique_values"],
                        unique_counts=res["unique_counts"],
                        value_label=display_col_name(data, opts.values) or "Value",
                        no_heads=int(opts.noHeads),
                        value_meta=currency_column_meta(data, opts.values),
                    ),
                )

    if res is not None and opts.explanatoryText:
        with audit_section(report, "conclusion", "Conclusion") as csec:
            rej = res["pvalue_af"] < (1.0 - opts.confidence)
            csec.text(
                "conclusion_text",
                (
                    f"The average-frequency p-value is {format_pval_text(res['pvalue_af'])} and the null hypothesis "
                    f"that the data do not contain an unexpected amount of repeated values "
                    f"{'is rejected' if rej else 'is not rejected'}."
                ),
            )

    return report
