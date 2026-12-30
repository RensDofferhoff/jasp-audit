"""Classical and Bayesian Audit Sampling Workflow analyses (`auditClassicalWorkflow`, `auditBayesianWorkflow`).

Chains the 4 audit workflow stages (Procedure -> Planning -> Selection -> Execution -> Evaluation)
with NEO `report.output_column(...)` for critical-item indicators and sample selection counters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

import jasp
import jasp_stats as js

from ._common import (
    add_arm_section,
    audit_section,
    compute_audit_risk_model,
    currency_column_meta,
    currency_format_spec,
    display_col_name,
    exact_decimal_sum,
)
from ._plots import plot_book_distribution
from .evaluation import render_evaluation_stage
from .planning import run_planning_stage
from .sampling_options import BayesianWorkflowOptions, ClassicalWorkflowOptions
from .selection import render_selection_stage


@jasp.step(cache="auto", max_rows=500_000)
def _step_procedure_summary(
    view: jasp.DatasetView,
    id_col: str,
    val_col: str,
) -> dict[str, Any]:
    cols = [c for c in [id_col, val_col] if c]
    df = view.to_polars(include_row_id=True).drop_nulls(cols)
    n_items = df.height
    n_unique = df[id_col].cast(pl.Utf8).n_unique() if id_col else 0
    out: dict[str, Any] = {
        "N_items": n_items,
        "N_unique": int(n_unique),
        "N_units": float(n_items),
        "row_ids": df["__row_id"].to_list(),
        "book_values": None,
    }
    if val_col:
        ser = df[val_col]
        n_units_val, n_units_exact = exact_decimal_sum(ser, absolute=False)
        n_units_abs, _ = exact_decimal_sum(ser, absolute=True)
        vals = jasp.series_to_numeric(ser).to_numpy()
        out["book_values"] = vals
        out["N_units"] = n_units_val
        out["N_units_exact"] = n_units_exact
        out["N_units_abs"] = n_units_abs
        mean_v, sd_v = js.safe_mean_and_std(vals, ddof=1)
        out["mean"] = mean_v
        out["sd"] = sd_v
        q1, q2, q3 = js.r_quantile(vals, [0.25, 0.50, 0.75], qtype=7).tolist() if len(vals) > 0 else (float("nan"),) * 3
        out["quartiles"] = (float(q1), float(q2), float(q3))
    return out


def _run_workflow(
    data: jasp.Dataset,
    opts: ClassicalWorkflowOptions | BayesianWorkflowOptions,
    *,
    bayesian: bool,
) -> jasp.Report:
    report = jasp.Report()
    arm = compute_audit_risk_model(
        opts.conf_level,
        ir=opts.ir,
        ir_custom=opts.irCustom,
        cr=opts.cr,
        cr_custom=opts.crCustom,
        car=opts.car,
        car_custom=opts.carCustom,
    )

    has_id = bool(opts.id and opts.id in data.columns)
    has_val = bool(opts.values and opts.values in data.columns)

    proc: dict[str, Any] = {"N_items": 0, "N_unique": 0, "N_units": 0.0, "book_values": None, "row_ids": []}
    if has_id:
        cols_p = [opts.id, opts.values] if has_val else [opts.id]
        proc = _step_procedure_summary(data.select(cols_p), opts.id, opts.values if has_val else "")

    # 1. Procedure Stage
    with audit_section(report, "procedure", "Procedure") as psec:
        if opts.explanatoryText:
            if not opts.materiality_test and not opts.min_precision_test:
                psec.text(
                    "procedure_text",
                    "Select one or both sampling objectives (performance materiality or minimum precision) to begin the audit workflow.",
                )
            else:
                conf_disp = opts.conf_level if bayesian else (1.0 - arm["dr"])
                mat_lbl = (
                    f"{opts.materiality_rel_val * 100:.2f}%"
                    if opts.materiality_type == "materiality_rel"
                    else f"{opts.materiality_abs_val:,.2f}"
                )
                psec.text(
                    "procedure_text",
                    (
                        f"This audit sampling workflow guides you through Planning, Selection, Execution, and Evaluation "
                        f"at {conf_disp * 100:.2f}% confidence"
                        + (f" with performance materiality {mat_lbl}" if opts.materiality_test else "")
                        + (f" and minimum precision {opts.min_precision_rel_val * 100:.2f}%" if opts.min_precision_test else "")
                        + "."
                    ),
                )

        curr_fmt = currency_format_spec(data, opts.values) if has_val else None
        curr_meta = currency_column_meta(data, opts.values) if has_val else None

        if opts.tableBookDist and has_val and proc["book_values"] is not None:
            q1, q2, q3 = proc["quartiles"]
            psec.table(
                "procedure_book_dist_table",
                "Descriptive Statistics for Book Values",
                columns=[
                    jasp.TableColumn(key="N", label="Population size", type="int"),
                    jasp.TableColumn(key="val", label="Value", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="absval", label="Absolute value", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="mean", label="Mean", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="sigma", label="Std. deviation", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="q1", label="Q1", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="q2", label="Median", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="q3", label="Q3", type="number", format_spec=curr_fmt),
                ],
                rows=[
                    {
                        "N": proc["N_items"],
                        "val": proc["N_units"],
                        "absval": proc["N_units_abs"],
                        "mean": proc["mean"],
                        "sigma": proc["sd"],
                        "q1": q1,
                        "q2": q2,
                        "q3": q3,
                    }
                ],
            )

        if opts.plotBookDist and has_val and proc["book_values"] is not None:
            psec.plot(
                "procedure_book_dist_plot",
                "Distribution of Book Values",
                plot_book_distribution(
                    proc["book_values"],
                    mean=proc["mean"],
                    sd=proc["sd"],
                    quartiles=proc["quartiles"],
                    value_label=display_col_name(data, opts.values) or "Book value",
                    value_meta=curr_meta,
                ),
            )

    if opts.materiality_test and opts.prior_method == "arm":
        add_arm_section(report, arm=arm, explanatory_text=opts.explanatoryText)

    # Check if ready for planning
    ready_plan = (
        (opts.materiality_test and ((opts.materiality_type == "materiality_rel" and opts.materiality_rel_val > 0) or (opts.materiality_type == "materiality_abs" and opts.materiality_abs_val > 0)))
        or (opts.min_precision_test and opts.min_precision_rel_val > 0)
    )
    if not ready_plan:
        return report

    # Emit critical transactions indicator column via NEO `report.output_column(...)`
    if has_id and has_val and opts.critical_negative and opts.critical_name and proc["book_values"] is not None:
        crit_ind = (proc["book_values"] < 0).astype(np.int64)
        report.output_column(
            "critical_items",
            name=opts.critical_name,
            values=pl.Series(opts.critical_name, crit_ind, dtype=pl.Int64),
            target=data,
            column_type="ordinal",
            row_ids=proc["row_ids"],
            description="Indicator for critical items (negative book values).",
            commit="auto",
        )

    # 2. Planning Stage
    plan_state = run_planning_stage(
        report,
        opts,
        bayesian=bayesian,
        N_units_override=proc["N_units"],
        workflow=True,
        book_values=proc["book_values"],
    )
    if not opts.samplingChecked or plan_state is None:
        return report

    # 3. Selection Stage
    start_override = int(plan_state["start"]) if "start" in plan_state else opts.start
    start_method_eff = "fixedStart" if "start" in plan_state else opts.startMethod
    sel_state = render_selection_stage(
        report,
        data,
        id_col=opts.id,
        val_col=opts.values,
        rank_col=opts.rank,
        extra_cols=opts.variables,
        size=int(plan_state["n"]),
        units=opts.units,
        method=opts.sampling_method,
        start=start_override,
        start_method=start_method_eff,
        randomize=opts.randomize,
        seed=opts.seed,
        explanatory_text=opts.explanatoryText,
        table_descriptives=opts.tableDescriptives,
        table_sample=opts.tableSample,
        table_sample_sort=opts.tableSampleSort,
        table_sample_sort_order=opts.tableSampleSortOrder,
        name_indicator=opts.indicator_col if opts.executionChecked else "",
        export_sample=False,
    )
    if sel_state is None:
        return report

    # 4. Execution Stage: emit initial audit result column if pasteVariables is enabled & column not yet in data
    if opts.executionChecked and opts.pasteVariables and opts.variable_col and opts.variable_col not in data.columns:
        init_vals: list[float | None] = []
        ind_arr = sel_state["indicator"]
        bv_arr = proc["book_values"]
        for i in range(len(ind_arr)):
            if ind_arr[i] > 0:
                if opts.annotation == "continuous" and bv_arr is not None:
                    init_vals.append(float(bv_arr[i]))
                else:
                    init_vals.append(0.0)
            else:
                init_vals.append(None)
        report.output_column(
            "audit_result_init",
            name=opts.variable_col,
            values=pl.Series(opts.variable_col, init_vals, dtype=pl.Float64),
            target=data,
            column_type="scale" if opts.annotation == "continuous" else "ordinal",
            row_ids=sel_state["row_ids_all"],
            description="Initial audit annotation column for selected items.",
            commit="auto",
        )

    if not opts.evaluationChecked:
        return report

    # 5. Evaluation Stage
    # Use existing indicator_col in dataset if present (e.g., after execution round-trip), else evaluate on selected subset
    times_col_eval: str | None = opts.indicator_col if (opts.indicator_col and opts.indicator_col in data.columns) else None
    eval_opts = opts
    if bayesian and not opts.method:
        eval_opts = opts.model_copy(update={"method": opts.likelihood})
    render_evaluation_stage(
        report,
        data,
        eval_opts,
        bayesian=bayesian,
        workflow=True,
        workflow_N_units=proc["N_units"],
        workflow_N_items=proc["N_items"],
        workflow_times_col=times_col_eval,
    )
    return report


@jasp.analysis("auditClassicalWorkflow", options_model=ClassicalWorkflowOptions)
def run_classical_workflow(data: jasp.Dataset, opts: ClassicalWorkflowOptions) -> jasp.Report:
    return _run_workflow(data, opts, bayesian=False)


@jasp.analysis("auditBayesianWorkflow", options_model=BayesianWorkflowOptions)
def run_bayesian_workflow(data: jasp.Dataset, opts: BayesianWorkflowOptions) -> jasp.Report:
    return _run_workflow(data, opts, bayesian=True)
