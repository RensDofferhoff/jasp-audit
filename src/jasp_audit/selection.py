"""Audit Selection analysis (`auditSelection`) with NEO Dataset & Column Outputs.

CRITICAL NEO RULE #6:
- Zero disk writes (`write.csv` / `FileSelector` completely removed).
- Selection indicator column attached to active dataset via `report.output_column(...)`.
- Sample export creates a live linked workspace dataset via `report.output_dataset(...)`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

import jasp

from ._common import audit_section, currency_format_spec, display_col_name, exact_decimal_sum, make_footnotes
from ._jfa_engine import selection
from .sampling_options import SelectionOptions


@jasp.step(cache="auto", max_rows=500_000)
def _step_selection(
    view: jasp.DatasetView,
    id_col: str,
    val_col: str,
    rank_col: str,
    extra_cols: tuple[str, ...],
    size: int,
    units: str,
    method: str,
    start: int,
    start_method: str,
    randomize: bool,
    seed: int,
) -> dict[str, Any]:
    cols_keep = [c for c in [id_col, val_col, rank_col, *extra_cols] if c]
    cols_unique = list(dict.fromkeys(cols_keep))
    df = view.to_polars(include_row_id=True).drop_nulls(cols_unique)

    # Check unique IDs
    ids_str = df[id_col].cast(pl.Utf8).to_list()
    if len(ids_str) != len(set(ids_str)):
        raise ValueError("You must specify unique item IDs. The row numbers of the data set are sufficient.")

    values_arr = df[val_col].cast(pl.Float64).to_numpy() if val_col else None
    rank_arr = df[rank_col].cast(pl.Float64).to_numpy() if rank_col else None

    sel = selection(
        n_rows=df.height,
        size=size,
        units=units,
        method=method,
        values=values_arr,
        rank=rank_arr,
        start=start,
        start_method=start_method,
        randomize=randomize,
        seed=seed,
    )
    sel["row_ids_all"] = df["__row_id"].to_list()
    sel["selected_df"] = df[sel["selected_idx0"].tolist()]
    if val_col and isinstance(df[val_col].dtype, pl.Decimal):
        pop_sum, _ = exact_decimal_sum(df[val_col], absolute=False)
        sel_sum, _ = exact_decimal_sum(sel["selected_df"][val_col], absolute=False)
        sel["selection_value"] = sel_sum
        if pop_sum != 0.0:
            sel["percentage"] = sel_sum / pop_sum
    return sel


def render_selection_stage(
    report: jasp.Report,
    data: jasp.Dataset,
    *,
    id_col: str,
    val_col: str,
    rank_col: str,
    extra_cols: list[str],
    size: int,
    units: str,
    method: str,
    start: int,
    start_method: str,
    randomize: bool,
    seed: int,
    explanatory_text: bool,
    table_descriptives: bool,
    table_sample: bool,
    table_sample_sort: bool,
    table_sample_sort_order: str,
    name_indicator: str = "",
    export_sample: bool = False,
    export_dataset_title: str = "",
    section_id: str = "selection",
    section_title: str = "Selection",
) -> dict[str, Any] | None:
    """Shared selection stage used by `auditSelection` and the Classical/Bayesian Workflows."""
    with audit_section(report, section_id, section_title) as sec:
        if not id_col or size <= 0 or (units == "values" and not val_col):
            sec.table(
                f"{section_id}_summary",
                "Selection Summary",
                columns=[
                    jasp.TableColumn(key="size", label="No. units", type="int"),
                    jasp.TableColumn(key="items", label="No. items", type="int"),
                    jasp.TableColumn(key="percentage", label="% of population size", type="number"),
                ],
                rows=[],
                footnotes=make_footnotes(
                    ["Specify an Item ID variable (and Book values for monetary unit sampling) and a positive sample size."],
                    prefix=f"{section_id}_empty_fn",
                ),
            )
            return None

        needed = list(dict.fromkeys([c for c in [id_col, val_col, rank_col, *extra_cols] if c and c in data.columns]))
        view = data.select(needed)

        try:
            sel = _step_selection(
                view,
                id_col,
                val_col if val_col in data.columns else "",
                rank_col if rank_col in data.columns else "",
                tuple(c for c in extra_cols if c in data.columns),
                int(size),
                units,
                method,
                int(start),
                start_method,
                bool(randomize),
                int(seed),
            )
        except Exception as exc:
            sec.diagnostic(level="error", code="selection_error", message=str(exc))
            return None

        id_lbl = display_col_name(data, id_col)
        val_lbl = display_col_name(data, val_col) if val_col else ""

        if explanatory_text:
            m_lbl = {"random": "random", "interval": "fixed interval", "cell": "cell", "sieve": "modified sieve"}.get(
                sel["method"], sel["method"]
            )
            u_lbl = "monetary units" if sel["units"] == "values" else "items"
            scheme = f"{m_lbl} monetary unit sampling" if sel["units"] == "values" else f"{m_lbl} record sampling"
            rand_lbl = "randomized" if randomize else "non-randomized"
            var_lbl = f"book values ({val_lbl})" if sel["units"] == "values" else f"ID variable ({id_lbl})"
            msg = (
                f"From the population of {sel['N_items']} {rand_lbl} items, {sel['n_units']} sampling units ({u_lbl}) "
                f"were selected from the {var_lbl} using the {scheme} method."
            )
            if sel["n_units"] > sel["n_items"]:
                msg += (
                    f" Note: The selected sample ({sel['n_items']} unique items) contains fewer items than the planned "
                    f"sample size ({sel['n_units']}) because some items were selected more than once."
                )
            sec.text(f"{section_id}_explanation", msg)

        curr_fmt = currency_format_spec(data, val_col) if val_col else None

        # Table 1: Selection Summary
        sum_cols = [
            jasp.TableColumn(key="size", label="No. units", type="int"),
            jasp.TableColumn(key="items", label="No. items", type="int"),
        ]
        sum_row: dict[str, Any] = {"size": sel["n_units"], "items": sel["n_items"]}
        if sel["units"] == "values":
            sum_cols.append(jasp.TableColumn(key="value", label="Selection value", type="number", format_spec=curr_fmt))
            sum_cols.append(jasp.TableColumn(key="percentage", label="% of population value", type="number"))
            sum_row["value"] = sel["selection_value"]
            sum_row["percentage"] = sel["percentage"]
        else:
            sum_cols.append(jasp.TableColumn(key="percentage", label="% of population size", type="number"))
            sum_row["percentage"] = sel["percentage"]

        if sel["method"] == "interval":
            seed_part = f" using seed {seed}" if start_method == "randomStart" else ""
            fn_msg = f"From each of the intervals of size {sel['interval']:.2f}, unit {sel['start']} is selected{seed_part}."
        elif sel["method"] == "cell":
            fn_msg = f"The sample is drawn with seed {seed} and intervals of size {sel['interval']:.2f}."
        elif sel["method"] == "sieve":
            fn_msg = f"Modified sieve random numbers generated with seed {seed}."
        else:
            fn_msg = f"The sample is drawn with seed {seed}."
        sec.table(
            f"{section_id}_summary",
            "Selection Summary",
            columns=sum_cols,
            rows=[sum_row],
            footnotes=make_footnotes([fn_msg], prefix=f"{section_id}_sum_fn"),
        )

        # Table 2: Information about Monetary Interval Selection (Top/Bottom stratum)
        if sel["stratum_info"] is not None:
            factor_lbl = "twice the" if sel["method"] == "cell" else "a single"
            sec.table(
                f"{section_id}_interval",
                "Information about Monetary Interval Selection",
                columns=[
                    jasp.TableColumn(key="stratum", label="", type="string"),
                    jasp.TableColumn(key="N_items", label="Items", type="int"),
                    jasp.TableColumn(key="N_units", label="Value", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="n_items", label="Selected items", type="int"),
                    jasp.TableColumn(key="n_units", label="Selected units", type="int"),
                    jasp.TableColumn(key="value", label="Selection value", type="number", format_spec=curr_fmt),
                    jasp.TableColumn(key="percentage", label="% of total value", type="number"),
                ],
                rows=sel["stratum_info"],
                footnotes=make_footnotes(
                    [f"The top stratum consists of all items with a book value larger than {factor_lbl} interval."],
                    prefix=f"{section_id}_int_fn",
                ),
            )

        sel_df: pl.DataFrame = sel["selected_df"]

        # Table 3: Descriptive Statistics for Sample
        if table_descriptives:
            desc_vars = list(dict.fromkeys([c for c in [rank_col, val_col, *extra_cols] if c and c in sel_df.columns]))
            desc_rows: list[dict[str, Any]] = [
                {
                    "name": "Items",
                    "cases": sel["n_items"],
                    "mean": None,
                    "median": None,
                    "sd": None,
                    "var": None,
                    "range": None,
                    "minimum": None,
                    "maximum": None,
                }
            ]
            for v in desc_vars:
                ser = sel_df[v]
                v_lbl = display_col_name(data, v)
                row_d: dict[str, Any] = {
                    "name": v_lbl,
                    "cases": int(ser.drop_nulls().len()),
                    "mean": None,
                    "median": None,
                    "sd": None,
                    "var": None,
                    "range": None,
                    "minimum": None,
                    "maximum": None,
                }
                if ser.dtype.is_numeric():
                    arr = ser.drop_nulls().cast(pl.Float64).to_numpy()
                    if len(arr) > 0:
                        row_d["mean"] = float(np.mean(arr))
                        row_d["median"] = float(np.median(arr))
                        row_d["sd"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else None
                        row_d["var"] = float(np.var(arr, ddof=1)) if len(arr) > 1 else None
                        mn, mx = float(np.min(arr)), float(np.max(arr))
                        row_d["range"] = mx - mn
                        row_d["minimum"] = mn
                        row_d["maximum"] = mx
                desc_rows.append(row_d)

            sec.table(
                f"{section_id}_descriptives",
                "Descriptive Statistics for Sample",
                columns=[
                    jasp.TableColumn(key="name", label="", type="string"),
                    jasp.TableColumn(key="cases", label="Valid cases", type="int"),
                    jasp.TableColumn(key="mean", label="Mean", type="number"),
                    jasp.TableColumn(key="median", label="Median", type="number"),
                    jasp.TableColumn(key="sd", label="Std. deviation", type="number"),
                    jasp.TableColumn(key="var", label="Variance", type="number"),
                    jasp.TableColumn(key="range", label="Range", type="number"),
                    jasp.TableColumn(key="minimum", label="Minimum", type="number"),
                    jasp.TableColumn(key="maximum", label="Maximum", type="number"),
                ],
                rows=desc_rows,
            )

        # Table 4: Selected Items
        if table_sample:
            disp_cols = list(dict.fromkeys([c for c in [id_col, val_col, rank_col, *extra_cols] if c and c in sel_df.columns]))
            # Use clean slugged column keys so D11 tokens NEVER appear in table schema keys!
            col_defs = [
                jasp.TableColumn(key="row", label="Row", type="int"),
                jasp.TableColumn(key="selected", label="Selected", type="int"),
            ]
            col_key_map: list[tuple[str, str, bool]] = []
            for idx_c, c in enumerate(disp_cols):
                ckey = f"col_{idx_c}"
                clbl = display_col_name(data, c)
                is_num = sel_df[c].dtype.is_numeric() and c != id_col
                c_fmt = currency_format_spec(data, c) if is_num else None
                col_defs.append(
                    jasp.TableColumn(
                        key=ckey,
                        label=clbl,
                        type="number" if is_num else "string",
                        format_spec=c_fmt,
                    )
                )
                col_key_map.append((ckey, c, is_num))

            order_pos = np.arange(sel_df.height, dtype=np.int64)
            if table_sample_sort and val_col and val_col in sel_df.columns:
                v_arr = sel_df[val_col].cast(pl.Float64).to_numpy()
                order_pos = np.argsort(-v_arr if table_sample_sort_order == "descending" else v_arr, kind="mergesort")

            sample_rows: list[dict[str, Any]] = []
            rows_1b = sel["rows_1based"]
            times_arr = sel["times"]
            for p in order_pos.tolist():
                r_dict: dict[str, Any] = {"row": int(rows_1b[p]), "selected": int(times_arr[p])}
                for ckey, c, is_num in col_key_map:
                    val = sel_df[c][p]
                    r_dict[ckey] = float(val) if (is_num and val is not None) else (str(val) if val is not None else "")
                sample_rows.append(r_dict)

            sec.table(f"{section_id}_sample_items", "Selected Items", columns=col_defs, rows=sample_rows)

    # NEO Column Output: Selection Indicator attached to active dataset (NO disk writes!)
    if name_indicator and name_indicator.strip():
        report.output_column(
            "selection_indicator",
            name=name_indicator.strip(),
            values=pl.Series(name_indicator.strip(), sel["indicator"], dtype=pl.Int64),
            target=data,
            column_type="ordinal",
            row_ids=sel["row_ids_all"],
            description="Number of times each item was selected into the audit sample.",
            commit="auto",
        )

    # NEO Dataset Output: Live linked Audit Sample workspace tab (REPLACES FileSelector + write.csv!)
    if export_sample:
        ind_col_name = name_indicator.strip() if name_indicator.strip() else "selected"
        export_dict: dict[str, Any] = {
            "Row": sel["rows_1based"].astype(np.int64),
            ind_col_name: sel["times"].astype(np.int64),
        }
        col_types: dict[str, Any] = {"Row": "nominal", ind_col_name: "ordinal"}
        used_names = {"Row", ind_col_name}
        export_cols = list(dict.fromkeys([c for c in [id_col, val_col, rank_col, *extra_cols] if c and c in sel_df.columns]))
        for c in export_cols:
            clean_name = display_col_name(data, c)
            if clean_name in used_names:
                clean_name = f"{clean_name}_val"
            used_names.add(clean_name)
            ser = sel_df[c]
            export_dict[clean_name] = ser.to_list()
            col_types[clean_name] = "scale" if (ser.dtype.is_numeric() and c != id_col) else "nominal"
        # Empty auditResult column ready for auditor annotation
        audit_res_name = "auditResult" if "auditResult" not in used_names else "auditResult_val"
        export_dict[audit_res_name] = pl.Series(audit_res_name, [None] * sel_df.height, dtype=pl.Float64)
        col_types[audit_res_name] = "scale"

        sample_out_df = pl.DataFrame(export_dict)
        ds_title = export_dataset_title.strip() if export_dataset_title.strip() else "Audit Sample"
        report.output_dataset(
            "audit_sample",
            title=ds_title,
            data=sample_out_df,
            description=(
                f"Selected audit sample ({sel['n_items']} unique items, {sel['n_units']} sampling units; "
                f"method={sel['method']}, units={sel['units']}, seed={seed})."
            ),
            column_types=col_types,
            commit="auto",
        )

    return sel


@jasp.analysis("auditSelection", options_model=SelectionOptions)
def run_selection(data: jasp.Dataset, opts: SelectionOptions) -> jasp.Report:
    report = jasp.Report()
    render_selection_stage(
        report,
        data,
        id_col=opts.id,
        val_col=opts.values,
        rank_col=opts.rank,
        extra_cols=opts.variables,
        size=opts.n,
        units=opts.units,
        method=opts.sampling_method,
        start=opts.start,
        start_method=opts.startMethod,
        randomize=opts.randomize,
        seed=opts.seed,
        explanatory_text=opts.explanatoryText,
        table_descriptives=opts.tableDescriptives,
        table_sample=opts.tableSample,
        table_sample_sort=opts.tableSampleSort,
        table_sample_sort_order=opts.tableSampleSortOrder,
        name_indicator=opts.name_indicator,
        export_sample=opts.export_sample,
        export_dataset_title=opts.export_dataset_title,
    )
    return report
