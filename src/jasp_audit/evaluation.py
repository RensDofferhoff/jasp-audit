"""Classical and Bayesian Audit Evaluation analyses (`auditClassicalEvaluation`, `auditBayesianEvaluation`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

import jasp
import jaspbayes_rs as jb

from ._common import (
    audit_section,
    compute_audit_risk_model,
    currency_column_meta,
    currency_format_spec,
    display_col_name,
    exact_decimal_diffs,
    exact_decimal_sum,
    make_footnotes,
)
from ._jfa_engine import (
    audit_prior,
    evaluation,
    evaluation_separate_misstatement,
    evaluation_sequential_bf,
    evaluation_stratified,
)
from ._plots import (
    plot_audit_prior_posterior,
    plot_book_audit_scatter,
    plot_estimates,
    plot_evaluation_objectives,
    plot_predictive_dist,
    plot_sequential_bf,
)
from .planning import build_prior_posterior_table
from .sampling_options import BayesianEvaluationOptions, ClassicalEvaluationOptions


# ---------------------------------------------------------------------------
# Cached compute steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _step_eval_stats(
    bayesian: bool,
    n: int,
    x: float,
    method: str,
    conf_level: float,
    materiality: float | None,
    alternative: str,
    N_units: float,
    N_items: int,
    prior_method: str,
    expected_pop_rate: float,
    ir: float,
    cr_eff: float,
    n_prior: int,
    x_prior: float,
    alpha: float,
    beta: float,
) -> dict[str, Any]:
    pr = (
        audit_prior(
            method=prior_method,
            likelihood=method,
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
            alternative=alternative,
        )
        if bayesian
        else None
    )
    return evaluation(
        n=n,
        x=int(math.ceil(x)),
        t=float(x),
        method=method,
        conf_level=conf_level,
        materiality=materiality,
        alternative=alternative,
        N_units=N_units if N_units > 0 else None,
        N_items=N_items if N_items > 0 else None,
        prior=pr,
    )


@jasp.step(cache="auto", max_rows=500_000)
def _step_eval_data(
    view: jasp.DatasetView,
    id_col: str,
    val_col: str,
    audit_col: str,
    times_col: str,
    stratum_col: str,
    data_type: str,
    bayesian: bool,
    method: str,
    lta: bool,
    hurdle: bool,
    pooling: bool,
    separate_misstatement: bool,
    critical_negative: bool,
    critical_action: str,
    conf_level: float,
    materiality_test: bool,
    materiality_type: str,
    materiality_rel_val: float,
    materiality_abs_val: float,
    min_precision_rel_val: float,
    alternative: str,
    N_units_opt: float,
    N_items_opt: int,
    prior_method: str,
    expected_pop_rate: float,
    ir: float,
    cr_eff: float,
    n_prior: int,
    x_prior: float,
    alpha: float,
    beta: float,
    mcmc_iter: int,
    mcmc_seed: int,
) -> dict[str, Any]:
    df_full = view.to_polars(include_row_id=True)
    # Compute population N_items / N_units when data_type == "pdata"
    strata_N_units: dict[str, float] = {}
    strata_N_items: dict[str, int] = {}
    strata_levels: list[str] = []

    if stratum_col and stratum_col in df_full.columns:
        strata_levels = jasp.factor_levels(df_full[stratum_col])

    N_units_exact_str: str | None = None
    if data_type == "pdata":
        if val_col and val_col in df_full.columns:
            valid_pop = df_full.drop_nulls([val_col])
            N_items_eff = valid_pop.height
            N_units_eff, N_units_exact_str = exact_decimal_sum(valid_pop[val_col])
            if stratum_col and stratum_col in valid_pop.columns:
                valid_ps = valid_pop.drop_nulls([stratum_col])
                for lv in strata_levels:
                    sub_lv = valid_ps.filter(pl.col(stratum_col).cast(pl.Utf8) == lv)
                    strata_N_items[lv] = sub_lv.height
                    s_units, _ = exact_decimal_sum(sub_lv[val_col])
                    strata_N_units[lv] = s_units
        else:
            valid_pop = df_full.drop_nulls([id_col])
            N_items_eff = valid_pop.height
            N_units_eff = float(N_items_eff)
            if stratum_col and stratum_col in valid_pop.columns:
                valid_ps = valid_pop.drop_nulls([stratum_col])
                for lv in strata_levels:
                    c_lv = valid_ps.filter(pl.col(stratum_col).cast(pl.Utf8) == lv).height
                    strata_N_items[lv] = c_lv
                    strata_N_units[lv] = float(c_lv)
    else:
        N_items_eff = int(N_items_opt)
        N_units_eff = float(N_units_opt)

    req_cols = [c for c in [id_col, val_col, audit_col, times_col, stratum_col] if c and c in df_full.columns]
    sample_df = df_full.drop_nulls(req_cols)
    if times_col and times_col in sample_df.columns:
        sample_df = sample_df.filter(pl.col(times_col).cast(pl.Float64) > 0)
    if critical_negative and critical_action == "remove" and val_col and val_col in sample_df.columns:
        sample_df = sample_df.filter(pl.col(val_col).cast(pl.Float64) >= 0)

    if sample_df.height == 0:
        raise ValueError("No valid sample observations found after filtering.")

    # Check unique IDs
    ids_list = sample_df[id_col].cast(pl.Utf8).to_list()
    if len(ids_list) != len(set(ids_list)):
        raise ValueError("You must specify unique item IDs. The row numbers of the data set are sufficient.")

    mat_val: float | None = None
    if materiality_test:
        if materiality_type == "materiality_rel":
            mat_val = float(materiality_rel_val)
        else:
            if N_units_eff <= 0:
                raise ValueError("Absolute materiality requires positive population value (N.units).")
            if materiality_abs_val >= N_units_eff:
                raise ValueError(
                    f"Analysis not possible: The materiality ({materiality_abs_val}) is higher than, "
                    f"or equal to, the total value of the population ({N_units_eff})."
                )
            mat_val = float(materiality_abs_val) / N_units_eff

    audit_arr = sample_df[audit_col].cast(pl.Float64).to_numpy()
    unique_audit = set(np.unique(audit_arr).tolist())
    is_binary = unique_audit.issubset({0.0, 1.0}) and (not val_col or val_col not in sample_df.columns or unique_audit.issubset({0.0, 1.0}))
    # Careful: if book values are given and audit values are monetary (not just 0/1), treat as continuous
    if val_col and val_col in sample_df.columns and not unique_audit.issubset({0.0, 1.0}):
        is_binary = False
    if not is_binary and (not val_col or val_col not in sample_df.columns):
        raise ValueError("Non-binary audit values require a Book Values variable.")

    times_arr = (
        sample_df[times_col].cast(pl.Int64).to_numpy()
        if (times_col and times_col in sample_df.columns)
        else np.ones(sample_df.height, dtype=np.int64)
    )
    book_arr = sample_df[val_col].cast(pl.Float64).to_numpy() if (val_col and val_col in sample_df.columns) else None
    dec_diffs = (
        exact_decimal_diffs(sample_df[val_col], sample_df[audit_col])
        if (not is_binary and val_col and val_col in sample_df.columns)
        else None
    )

    pr = (
        audit_prior(
            method=prior_method,
            likelihood=method,
            conf_level=conf_level,
            materiality=mat_val,
            expected=expected_pop_rate,
            N_units=N_units_eff if N_units_eff > 0 else None,
            ir=ir,
            cr=cr_eff,
            n_prior=n_prior,
            x_prior=x_prior,
            alpha=alpha,
            beta=beta,
            alternative=alternative,
        )
        if bayesian
        else None
    )

    # Stratified evaluation path
    if stratum_col and stratum_col in sample_df.columns:
        present_levels = [lv for lv in strata_levels if sample_df.filter(pl.col(stratum_col).cast(pl.Utf8) == lv).height > 0]
        strata_data: dict[str, dict[str, Any]] = {}
        weights_list: list[float] = []
        for lv in present_levels:
            sdf = sample_df.filter(pl.col(stratum_col).cast(pl.Utf8) == lv)
            a_s = sdf[audit_col].cast(pl.Float64).to_numpy()
            tm_s = (
                sdf[times_col].cast(pl.Int64).to_numpy()
                if (times_col and times_col in sdf.columns)
                else np.ones(sdf.height, dtype=np.int64)
            )
            b_s = sdf[val_col].cast(pl.Float64).to_numpy() if (val_col and val_col in sdf.columns) else None
            if is_binary:
                n_s = int(np.sum(tm_s))
                x_s = int(np.sum((a_s == 1.0) * tm_s))
                t_s = float(x_s)
            else:
                assert b_s is not None
                dec_s = exact_decimal_diffs(sdf[val_col], sdf[audit_col])
                if dec_s is not None:
                    d_s_arr = np.array(dec_s[0], dtype=np.float64)
                    taints_s = np.where(b_s != 0.0, d_s_arr / b_s, 0.0)
                    x_s = int(sum(1 for flag in dec_s[1] if flag))
                else:
                    taints_s = np.where(b_s != 0.0, (b_s - a_s) / b_s, 0.0)
                    x_s = int(np.sum(np.abs(b_s - a_s) > 1e-12))
                n_s = int(np.sum(tm_s))
                t_s = float(np.sum(taints_s * tm_s))
            strata_data[lv] = {
                "n": n_s,
                "x": x_s,
                "t": t_s,
                "N_units": strata_N_units.get(lv, 0.0),
                "N_items": strata_N_items.get(lv, 0),
                "book_values": b_s,
                "audit_values": a_s,
                "times": tm_s,
            }
            weights_list.append(strata_N_units.get(lv, 0.0))

        w_arr = np.array(weights_list, dtype=np.float64) if (data_type == "pdata" and sum(weights_list) > 0) else None
        ev = evaluation_stratified(
            strata_levels=present_levels,
            strata_data=strata_data,
            strata_weights=w_arr,
            method=method,
            conf_level=conf_level,
            materiality=mat_val,
            alternative=alternative,
            prior=pr,
            pooling=pooling and bayesian,
            mcmc_iter=mcmc_iter,
            mcmc_seed=mcmc_seed,
        )
    elif bayesian and separate_misstatement and (not is_binary) and book_arr is not None:
        assert pr is not None
        crit_err = 0.0
        if critical_negative and critical_action == "inspect":
            neg_mask = book_arr < 0
            if np.any(neg_mask):
                crit_err = float(np.sum(book_arr[neg_mask] - audit_arr[neg_mask]))
        ev = evaluation_separate_misstatement(
            book_values=book_arr,
            audit_values=audit_arr,
            times=times_arr,
            prior=pr,
            N_units=N_units_eff,
            conf_level=conf_level,
            materiality=mat_val,
            min_precision=min_precision_rel_val,
            critical_error=crit_err,
        )
    else:
        if is_binary:
            n_eff = int(np.sum(times_arr))
            x_eff = int(np.sum((audit_arr == 1.0) * times_arr))
            t_eff = float(x_eff)
        else:
            assert book_arr is not None
            if dec_diffs is not None:
                d_arr = np.array(dec_diffs[0], dtype=np.float64)
                taints = np.where(book_arr != 0.0, d_arr / book_arr, 0.0)
                x_eff = int(sum(1 for flag in dec_diffs[1] if flag))
            else:
                taints = np.where(book_arr != 0.0, (book_arr - audit_arr) / book_arr, 0.0)
                x_eff = int(np.sum(np.abs(book_arr - audit_arr) > 1e-12))
            n_eff = int(np.sum(times_arr))
            t_eff = float(np.sum(taints * times_arr))

        eff_method = "stringer.lta" if (method == "stringer.binomial" and lta) else method
        ev = evaluation(
            n=n_eff,
            x=x_eff,
            t=t_eff,
            method=eff_method,
            conf_level=conf_level,
            materiality=mat_val,
            alternative=alternative,
            N_units=N_units_eff if N_units_eff > 0 else None,
            N_items=N_items_eff if N_items_eff > 0 else None,
            prior=pr,
            lta=lta,
            hurdle=hurdle and bayesian,
            book_values=book_arr if not is_binary else None,
            audit_values=audit_arr if not is_binary else None,
            times=times_arr,
            mcmc_iter=mcmc_iter,
            mcmc_seed=mcmc_seed,
        )

    # Misstated items detail
    misstated_rows: list[dict[str, Any]] = []
    if is_binary:
        err_mask = audit_arr == 1.0
        for idx in np.where(err_mask)[0].tolist():
            r_m: dict[str, Any] = {
                "id": ids_list[idx],
                "taint": 1.0,
                "times": f"x{int(times_arr[idx])}",
                "times_num": int(times_arr[idx]),
            }
            if book_arr is not None:
                r_m["values"] = float(book_arr[idx])
            misstated_rows.append(r_m)
    else:
        assert book_arr is not None
        if dec_diffs is not None:
            diffs_list, mis_flags, total_diff_exact, total_diff_exact_str = dec_diffs
            err_indices = [idx for idx, flag in enumerate(mis_flags) if flag]
            for idx in err_indices:
                bv = float(book_arr[idx])
                av = float(audit_arr[idx])
                diff = float(diffs_list[idx])
                tnt = (diff / bv) if bv != 0.0 else 0.0
                misstated_rows.append(
                    {
                        "id": ids_list[idx],
                        "values": bv,
                        "values_audit": av,
                        "diff": diff,
                        "taint": tnt,
                        "times": f"x{int(times_arr[idx])}",
                        "times_num": int(times_arr[idx]),
                    }
                )
        else:
            total_diff_exact = None
            total_diff_exact_str = None
            err_mask = np.abs(book_arr - audit_arr) > 1e-12
            for idx in np.where(err_mask)[0].tolist():
                bv = float(book_arr[idx])
                av = float(audit_arr[idx])
                diff = bv - av
                tnt = (diff / bv) if bv != 0.0 else 0.0
                misstated_rows.append(
                    {
                        "id": ids_list[idx],
                        "values": bv,
                        "values_audit": av,
                        "diff": diff,
                        "taint": tnt,
                        "times": f"x{int(times_arr[idx])}",
                        "times_num": int(times_arr[idx]),
                    }
                )

    # Expanded unit-level taints for sequential BF
    if is_binary:
        taints_exp = np.repeat((audit_arr == 1.0).astype(np.float64), np.maximum(1, times_arr))
    else:
        assert book_arr is not None
        if dec_diffs is not None:
            t_raw = np.where(book_arr != 0.0, np.array(dec_diffs[0], dtype=np.float64) / book_arr, 0.0)
        else:
            t_raw = np.where(book_arr != 0.0, (book_arr - audit_arr) / book_arr, 0.0)
        taints_exp = np.repeat(t_raw, np.maximum(1, times_arr))

    ev["is_binary"] = is_binary
    ev["misstated_rows"] = misstated_rows
    if not is_binary and dec_diffs is not None:
        ev["total_diff_exact"] = total_diff_exact
        ev["total_diff_exact_str"] = total_diff_exact_str
    if N_units_exact_str is not None:
        ev["N_units_exact_str"] = N_units_exact_str
    ev["taints_expanded"] = taints_exp
    ev["book_values"] = book_arr
    ev["audit_values"] = audit_arr
    ev["item_ids"] = ids_list
    ev["row_ids"] = sample_df["__row_id"].to_list()
    ev["N_units_eff"] = N_units_eff
    ev["N_items_eff"] = N_items_eff
    return ev


# ---------------------------------------------------------------------------
# Shared Evaluation Stage Renderer (standalone & workflow)
# ---------------------------------------------------------------------------


def render_evaluation_stage(
    report: jasp.Report,
    data: jasp.Dataset | None,
    opts: ClassicalEvaluationOptions | BayesianEvaluationOptions,
    *,
    bayesian: bool,
    workflow: bool = False,
    workflow_N_units: float | None = None,
    workflow_N_items: int | None = None,
    workflow_times_col: str | None = None,
) -> dict[str, Any] | None:
    arm = compute_audit_risk_model(
        opts.conf_level,
        ir=opts.ir,
        ir_custom=opts.irCustom,
        cr=opts.cr,
        cr_custom=opts.crCustom,
        car=opts.car,
        car_custom=opts.carCustom,
    )
    conf_eff = opts.conf_level if bayesian else (1.0 - arm["dr"] if opts.materiality_test else opts.conf_level)
    times_col = workflow_times_col if workflow_times_col is not None else opts.times
    N_units_opt = float(workflow_N_units) if workflow_N_units is not None else float(opts.n_units)
    N_items_opt = int(workflow_N_items) if workflow_N_items is not None else int(opts.n_items)

    # Check readiness & input validation
    with audit_section(report, "evaluation", "Evaluation") as sec:
        if not opts.materiality_test and not opts.min_precision_test:
            sec.diagnostic(level="warning", code="no_objective", message="Select at least one sampling objective.")
            return None

        if not bayesian and arm["dr"] >= 1.0:
            sec.diagnostic(
                level="error",
                code="invalid_arm",
                message="The sampling risk is equal to or higher than 100%. Adjust your risk assessments or confidence.",
            )
            return None

        if opts.dataType == "stats":
            if opts.n <= 0:
                sec.table(
                    "evaluation_summary",
                    "Evaluation Summary",
                    columns=[
                        jasp.TableColumn(key="label", label="", type="string"),
                        jasp.TableColumn(key="n", label="Sample size", type="int"),
                        jasp.TableColumn(key="x", label="Misstatements", type="int"),
                    ],
                    rows=[],
                    footnotes=make_footnotes(["Specify sample size n > 0 to evaluate summary statistics."], prefix="eval_empty"),
                )
                return None
            if opts.materiality_test and opts.materiality_type == "materiality_abs":
                if N_units_opt <= 0:
                    sec.diagnostic(level="error", code="missing_n_units", message="Absolute materiality requires population units > 0.")
                    return None
                if opts.materiality_abs_val >= N_units_opt:
                    sec.diagnostic(level="error", code="mat_exceeds_pop", message="Materiality cannot equal or exceed population value.")
                    return None
                mat_val: float | None = float(opts.materiality_abs_val) / N_units_opt
            elif opts.materiality_test:
                mat_val = float(opts.materiality_rel_val) if opts.materiality_rel_val > 0 else None
            else:
                mat_val = None

            if opts.materiality_test and mat_val is None:
                return None

            try:
                ev = _step_eval_stats(
                    bayesian=bayesian,
                    n=int(opts.n),
                    x=float(opts.x),
                    method=opts.method,
                    conf_level=conf_eff,
                    materiality=mat_val,
                    alternative=opts.area,
                    N_units=N_units_opt,
                    N_items=N_items_opt,
                    prior_method=opts.prior_method,
                    expected_pop_rate=getattr(opts, "expected_rel_val", 0.0) if opts.prior_method in ("impartial", "arm") else 0.0,
                    ir=arm["ir"],
                    cr_eff=arm["cr"] * arm["car"],
                    n_prior=getattr(opts, "n_prior", 1),
                    x_prior=getattr(opts, "x_prior", 0.0),
                    alpha=getattr(opts, "alpha", 1.0),
                    beta=getattr(opts, "beta", 1.0),
                )
                ev["N_units_eff"] = N_units_opt
                ev["N_items_eff"] = N_items_opt
                ev["is_binary"] = True
                ev["misstated_rows"] = []
                ev["taints_expanded"] = None
                ev["book_values"] = None
                ev["audit_values"] = None
                ev["item_ids"] = None
                ev["row_ids"] = None
            except Exception as exc:
                sec.diagnostic(level="error", code="eval_error", message=str(exc))
                return None
        else:
            # Data / Population mode
            if data is None or not opts.id or not opts.values_audit or opts.id not in data.columns or opts.values_audit not in data.columns:
                sec.table(
                    "evaluation_summary",
                    "Evaluation Summary",
                    columns=[
                        jasp.TableColumn(key="label", label="", type="string"),
                        jasp.TableColumn(key="n", label="Sample size", type="int"),
                        jasp.TableColumn(key="x", label="Misstatements", type="int"),
                    ],
                    rows=[],
                    footnotes=make_footnotes(
                        ["Specify Item ID and Audit values variables to evaluate the sample."],
                        prefix="eval_empty_data",
                    ),
                )
                return None

            needed = list(
                dict.fromkeys(
                    [c for c in [opts.id, opts.values, opts.values_audit, times_col, opts.stratum] if c and c in data.columns]
                )
            )
            view = data.select(needed)
            try:
                ev = _step_eval_data(
                    view=view,
                    id_col=opts.id,
                    val_col=opts.values if opts.values in data.columns else "",
                    audit_col=opts.values_audit,
                    times_col=times_col if (times_col and times_col in data.columns) else "",
                    stratum_col=opts.stratum if (opts.stratum and opts.stratum in data.columns) else "",
                    data_type=opts.dataType,
                    bayesian=bayesian,
                    method=opts.method,
                    lta=opts.lta,
                    hurdle=getattr(opts, "hurdle", False),
                    pooling=getattr(opts, "pooling", False),
                    separate_misstatement=opts.separateMisstatement,
                    critical_negative=opts.critical_negative,
                    critical_action=opts.critical_action,
                    conf_level=conf_eff,
                    materiality_test=opts.materiality_test,
                    materiality_type=opts.materiality_type,
                    materiality_rel_val=opts.materiality_rel_val,
                    materiality_abs_val=opts.materiality_abs_val,
                    min_precision_rel_val=opts.min_precision_rel_val,
                    alternative=opts.area,
                    N_units_opt=N_units_opt,
                    N_items_opt=N_items_opt,
                    prior_method=opts.prior_method,
                    expected_pop_rate=getattr(opts, "expected_rel_val", 0.0) if opts.prior_method in ("impartial", "arm") else 0.0,
                    ir=arm["ir"],
                    cr_eff=arm["cr"] * arm["car"],
                    n_prior=getattr(opts, "n_prior", 1),
                    x_prior=getattr(opts, "x_prior", 0.0),
                    alpha=getattr(opts, "alpha", 1.0),
                    beta=getattr(opts, "beta", 1.0),
                    mcmc_iter=getattr(opts, "iter", 2000),
                    mcmc_seed=getattr(opts, "mcmc_seed", 1),
                )
            except Exception as exc:
                sec.diagnostic(level="error", code="eval_error", message=str(exc))
                return None

        N_eff = float(ev.get("N_units_eff") or ev.get("N_units") or 0.0)
        mat_rel = ev["materiality"]
        in_mon = bool(ev.get("in_monetary", False))
        curr_meta = currency_column_meta(data, opts.values, opts.values_audit)
        book_meta = currency_column_meta(data, opts.values) or curr_meta
        audit_meta = currency_column_meta(data, opts.values_audit) or curr_meta
        curr_fmt = currency_format_spec(data, opts.values, opts.values_audit)
        book_fmt = currency_format_spec(data, opts.values) or curr_fmt
        audit_fmt = currency_format_spec(data, opts.values_audit) or curr_fmt
        mon_fmt = curr_fmt if (opts.display == "amount" and N_eff > 0) else None

        def _scale_out(val: float) -> float:
            if val is None or math.isnan(val) or math.isinf(val):
                return val
            if in_mon:
                return val if opts.display == "amount" else (val / N_eff if N_eff > 0 else val)
            return (val * N_eff) if (opts.display == "amount" and N_eff > 0) else val

        mle_rel = (ev["mle"] / N_eff) if (in_mon and N_eff > 0) else ev["mle"]
        ub_rel = (ev["ub"] / N_eff) if (in_mon and N_eff > 0) else ev["ub"]
        lb_rel = (ev["lb"] / N_eff) if (in_mon and N_eff > 0) else ev["lb"]
        prec_rel = (ev["precision"] / N_eff) if (in_mon and N_eff > 0) else ev["precision"]

        # Explanatory text
        if opts.explanatoryText:
            comb = "combined with the prior distribution " if bayesian else ""
            if opts.display == "percent":
                mle_s, ub_s = f"{mle_rel * 100:.3f}%", f"{ub_rel * 100:.3f}%"
            elif opts.display == "amount" and N_eff > 0:
                mle_s, ub_s = f"{mle_rel * N_eff:,.2f}", f"{ub_rel * N_eff:,.2f}"
            else:
                mle_s, ub_s = f"{mle_rel:.4f}", f"{ub_rel:.4f}"
            sec.text(
                "evaluation_explanation",
                (
                    f"The sample consisted of {ev['n']} sampling units, of which {ev['x']} contained misstatements "
                    f"(total taint = {ev['t']:.4f}). The sample information {comb}yields a most likely misstatement of "
                    f"{mle_s} and a {conf_eff * 100:.2f}% upper bound of {ub_s}."
                ),
            )

        # Table 1: Evaluation Summary
        cols = [jasp.TableColumn(key="label", label="", type="string")]
        row: dict[str, Any] = {"label": "Value"}
        if opts.materiality_test and mat_rel is not None:
            if workflow and opts.overallMateriality:
                ov_rel = (
                    (opts.overallMaterialityAmount / N_eff)
                    if (opts.overallMaterialityType == "overallMaterialityAbsolute" and N_eff > 0)
                    else opts.overallMaterialityPercentage
                )
                cols.append(jasp.TableColumn(key="overall", label="Overall materiality", type="number", format_spec=mon_fmt))
                row["overall"] = (ov_rel * N_eff) if (opts.display == "amount" and N_eff > 0) else ov_rel
            cols.append(jasp.TableColumn(key="materiality", label="Performance materiality", type="number", format_spec=mon_fmt))
            row["materiality"] = (mat_rel * N_eff) if (opts.display == "amount" and N_eff > 0) else mat_rel
        if opts.min_precision_test:
            cols.append(jasp.TableColumn(key="min_precision", label="Min. precision", type="number", format_spec=mon_fmt))
            row["min_precision"] = (
                opts.min_precision_rel_val * N_eff if (opts.display == "amount" and N_eff > 0) else opts.min_precision_rel_val
            )
        cols.extend(
            [
                jasp.TableColumn(key="n", label="Sample size", type="int"),
                jasp.TableColumn(key="x", label="Misstatements", type="int"),
                jasp.TableColumn(key="t", label="Taint", type="number"),
                jasp.TableColumn(key="mle", label="Most likely misstatement", type="number", format_spec=mon_fmt),
            ]
        )
        row["n"] = ev["n"]
        row["x"] = ev["x"]
        row["t"] = (ev["t"] / ev["n"]) if opts.display == "percent" else ev["t"]
        row["mle"] = _scale_out(ev["mle"])

        if opts.area == "less":
            cols.append(jasp.TableColumn(key="ub", label=f"{conf_eff * 100:.2f}% Upper bound", type="number", format_spec=mon_fmt))
            row["ub"] = _scale_out(ev["ub"])
        elif opts.area == "greater":
            cols.append(jasp.TableColumn(key="lb", label=f"{conf_eff * 100:.2f}% Lower bound", type="number", format_spec=mon_fmt))
            row["lb"] = _scale_out(ev["lb"])
        else:
            hi_pct = (1.0 - (1.0 - conf_eff) / 2.0) * 100.0
            lo_pct = 100.0 - hi_pct
            cols.append(jasp.TableColumn(key="lb", label=f"{lo_pct:.2f}% Lower bound", type="number", format_spec=mon_fmt))
            cols.append(jasp.TableColumn(key="ub", label=f"{hi_pct:.2f}% Upper bound", type="number", format_spec=mon_fmt))
            row["lb"] = _scale_out(ev["lb"])
            row["ub"] = _scale_out(ev["ub"])

        cols.append(jasp.TableColumn(key="precision", label="Precision", type="number", format_spec=mon_fmt))
        row["precision"] = _scale_out(ev["precision"])

        if not bayesian and opts.materiality_test and opts.method in ("poisson", "binomial", "hypergeometric"):
            cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))
            row["p"] = ev["p_value"]
        elif bayesian and opts.materiality_test and ev.get("posterior"):
            bf_hdr = {"less": "BF\u208b\u208a", "two.sided": "BF\u2081\u2080", "greater": "BF\u208a\u208b"}.get(opts.area, "BF")
            cols.append(jasp.TableColumn(key="bf", label=bf_hdr, type="number"))
            row["bf"] = ev["posterior"]["hypotheses"].get("bf_h1", float("nan"))

        m_note = f"Results computed using the {ev['method']} method."
        if opts.separateMisstatement:
            m_note = "Results computed using partial projection (beta distribution assuming homogeneous population taints)."
        sec.table("evaluation_summary", "Evaluation Summary", columns=cols, rows=[row], footnotes=make_footnotes([m_note], prefix="eval_fn"))

        # Table 2: Stratum Evaluation Summary (if stratified)
        if ev.get("strata"):
            s_cols = [
                jasp.TableColumn(key="stratum", label="Stratum", type="string"),
                jasp.TableColumn(key="n", label="Sample size", type="int"),
                jasp.TableColumn(key="k", label="Misstatements", type="int"),
                jasp.TableColumn(key="t", label="Taint", type="number"),
                jasp.TableColumn(key="mle", label="Most likely misstatement", type="number"),
            ]
            if opts.area in ("two.sided", "greater"):
                s_cols.append(jasp.TableColumn(key="lb", label="Lower bound", type="number"))
            if opts.area in ("two.sided", "less"):
                s_cols.append(jasp.TableColumn(key="ub", label="Upper bound", type="number"))
            s_cols.append(jasp.TableColumn(key="precision", label="Precision", type="number"))
            s_rows = []
            for sr in ev["strata"]:
                r_s = {k: sr[k] for k in ("stratum", "n", "k", "t", "mle", "precision")}
                if opts.area in ("two.sided", "greater"):
                    r_s["lb"] = sr["lb"]
                if opts.area in ("two.sided", "less"):
                    r_s["ub"] = sr["ub"]
                s_rows.append(r_s)
            pool_msg = (
                "Information is shared between strata (partial pooling)."
                if ev.get("pooling")
                else "Strata in the population are assumed independent."
            )
            sec.table(
                "evaluation_strata",
                "Stratum Evaluation Summary",
                columns=s_cols,
                rows=s_rows,
                footnotes=make_footnotes([pool_msg], prefix="strata_fn"),
            )

        # Table 3: Misstated Items
        if opts.tableTaints and opts.dataType != "stats":
            is_bin = bool(ev.get("is_binary", True))
            t_cols = [jasp.TableColumn(key="id", label="ID", type="string")]
            has_val = bool(opts.values and data is not None and opts.values in data.columns)
            if has_val:
                t_cols.append(jasp.TableColumn(key="values", label="Book value", type="number", format_spec=book_fmt))
            if not is_bin:
                t_cols.extend(
                    [
                        jasp.TableColumn(key="values_audit", label="Audit value", type="number", format_spec=audit_fmt),
                        jasp.TableColumn(key="diff", label="Difference", type="number", format_spec=curr_fmt),
                    ]
                )
            t_cols.extend(
                [
                    jasp.TableColumn(key="taint", label="Taint", type="number"),
                    jasp.TableColumn(key="times", label="Counted", type="string"),
                ]
            )
            m_rows = ev.get("misstated_rows") or []
            out_m_rows: list[dict[str, Any]] = []
            if m_rows:
                tot_diff = 0.0
                tot_taint = 0.0
                for mr in m_rows:
                    rr: dict[str, Any] = {"id": mr["id"], "taint": mr["taint"], "times": mr["times"]}
                    if has_val:
                        rr["values"] = mr.get("values")
                    if not is_bin:
                        rr["values_audit"] = mr.get("values_audit")
                        rr["diff"] = mr.get("diff")
                        tot_diff += float(mr.get("diff", 0.0))
                    tot_taint += float(mr["taint"]) * int(mr["times_num"])
                    out_m_rows.append(rr)
                tot_r: dict[str, Any] = {"id": "Total", "taint": tot_taint, "times": None}
                if has_val:
                    tot_r["values"] = None
                if not is_bin:
                    tot_r["values_audit"] = None
                    tot_r["diff"] = ev.get("total_diff_exact", tot_diff)
                out_m_rows.append(tot_r)
                t_fns = []
            else:
                t_fns = ["No misstatements were identified in the sample."]
            sec.table(
                "evaluation_taints",
                "Misstated Items",
                columns=t_cols,
                rows=out_m_rows,
                footnotes=make_footnotes(t_fns, prefix="taints_fn"),
            )

        # Table 4: Assumption Checks (Partial Projection book vs taint correlation via `jaspbayes_rs.pearson_bf`)
        if bayesian and opts.tableAssumptions and opts.separateMisstatement and ev.get("book_values") is not None:
            bv = ev["book_values"]
            av = ev["audit_values"]
            tnt = np.where(bv != 0.0, (bv - av) / bv, 0.0)
            nz = np.abs(tnt) > 1e-12
            bv_nz, tnt_nz = bv[nz], tnt[nz]
            a_cols = [
                jasp.TableColumn(key="type", label="", type="string"),
                jasp.TableColumn(key="n", label="n", type="int"),
                jasp.TableColumn(key="correlation", label="Pearson's r", type="number"),
                jasp.TableColumn(key="upperCI", label=f"{opts.tableAssumptionsConfidence * 100:.0f}% Upper bound", type="number"),
                jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
                jasp.TableColumn(key="bayesfactor", label="BF\u208b\u2080", type="number"),
            ]
            if len(tnt_nz) >= 3 and np.std(bv_nz) > 0 and np.std(tnt_nz) > 0:
                r_res = stats.pearsonr(bv_nz, tnt_nz, alternative="less")
                r_est = float(r_res.statistic)
                # Fisher-z one-sided upper bound
                z_r = math.atanh(max(-0.999999, min(0.999999, r_est)))
                se_z = 1.0 / math.sqrt(max(1, len(tnt_nz) - 3)) if len(tnt_nz) > 3 else float("nan")
                ub_r = math.tanh(z_r + float(stats.norm.ppf(opts.tableAssumptionsConfidence)) * se_z) if not math.isnan(se_z) else float("nan")
                bf_res = jb.pearson_bf(bv_nz.tolist(), tnt_nz.tolist(), kappa=1.0, alternative="less")
                a_rows = [
                    {
                        "type": "Book values - Taints",
                        "n": int(len(tnt_nz)),
                        "correlation": r_est,
                        "upperCI": ub_r,
                        "pvalue": float(r_res.pvalue),
                        "bayesfactor": float(bf_res["bf10"]),
                    }
                ]
            else:
                a_rows = [
                    {
                        "type": "Book values - Taints",
                        "n": int(len(tnt_nz)),
                        "correlation": None,
                        "upperCI": None,
                        "pvalue": None,
                        "bayesfactor": None,
                    }
                ]
            sec.table(
                "evaluation_assumptions",
                "Assumption Checks",
                columns=a_cols,
                rows=a_rows,
                footnotes=make_footnotes(["Tests H\u2080: \u03c1 \u2265 0 against H\u208b: \u03c1 < 0."], prefix="assump_fn"),
            )

        # Table 5: Bayesian Prior and Posterior Descriptive Statistics
        if bayesian and opts.tablePriorPosterior and ev.get("prior") and ev.get("posterior"):
            build_prior_posterior_table(
                sec,
                node_id="evaluation_prior_posterior",
                title="Descriptive Statistics for Prior and Posterior Distribution",
                prior=ev["prior"],
                posterior=ev["posterior"],
                conf_level=opts.conf_level,
                materiality=mat_rel,
                materiality_test=opts.materiality_test,
                area=opts.area,
                N_units=N_eff,
            )

        # Plots
        if bayesian and opts.plotPosterior and ev.get("prior") and ev.get("posterior"):
            sec.plot(
                "evaluation_prior_posterior_plot",
                "Prior and Posterior Distribution",
                plot_audit_prior_posterior(
                    prior=ev["prior"],
                    posterior=ev["posterior"],
                    materiality=mat_rel,
                    conf_level=opts.conf_level,
                    alternative=opts.area,
                    show_posterior=True,
                    show_info=opts.plotPosteriorInfo,
                ),
            )

        if bayesian and opts.plotPosteriorPredictive and opts.method != "hypergeometric" and ev.get("posterior"):
            rem_size = int(round(N_eff - ev["n"])) if N_eff > ev["n"] else 0
            if rem_size > 0 and ev["posterior"]["description"].get("density") != "MCMC":
                sec.plot(
                    "evaluation_posterior_predictive",
                    "Posterior Predictive Distribution",
                    plot_predictive_dist(dist_obj=ev["posterior"], size=rem_size, title_prefix="Posterior"),
                )

        if opts.plotObjectives and (opts.materiality_test or opts.min_precision_test):
            if math.isfinite(ub_rel) and math.isfinite(mle_rel) and math.isfinite(prec_rel):
                ov_rel_p = None
                if workflow and opts.materiality_test and opts.overallMateriality:
                    ov_rel_p = (
                        (opts.overallMaterialityAmount / N_eff)
                        if (opts.overallMaterialityType == "overallMaterialityAbsolute" and N_eff > 0)
                        else opts.overallMaterialityPercentage
                    )
                sec.plot(
                    "evaluation_objectives_plot",
                    "Evaluation of Sampling Objectives",
                    plot_evaluation_objectives(
                        mle=mle_rel,
                        ub=ub_rel,
                        precision=prec_rel,
                        materiality=mat_rel if opts.materiality_test else None,
                        min_precision=opts.min_precision_rel_val if opts.min_precision_test else None,
                        overall_materiality=ov_rel_p,
                        display=opts.display,
                        N_units=N_eff,
                        value_meta=curr_meta,
                    ),
                )

        if opts.plotEstimates and math.isfinite(mle_rel):
            e_labels = ["Population"]
            e_ests = [mle_rel]
            e_los = [lb_rel if math.isfinite(lb_rel) else 0.0]
            e_his = [ub_rel if math.isfinite(ub_rel) else 1.0]
            for sr in ev.get("strata") or []:
                e_labels.append(str(sr["stratum"]))
                e_ests.append(float(sr["mle"]))
                e_los.append(float(sr["lb"]) if math.isfinite(sr["lb"]) else 0.0)
                e_his.append(float(sr["ub"]) if math.isfinite(sr["ub"]) else 1.0)
            sec.plot(
                "evaluation_estimates_plot",
                "Estimates",
                plot_estimates(
                    labels=e_labels,
                    estimates=e_ests,
                    lowers=e_los,
                    uppers=e_his,
                    materiality=mat_rel if opts.materiality_test else None,
                ),
            )

        if opts.plotScatter and opts.dataType != "stats" and ev.get("book_values") is not None and ev.get("audit_values") is not None:
            sec.plot(
                "evaluation_scatter_plot",
                "Scatter Plot of Book and Audit Values",
                plot_book_audit_scatter(
                    book_values=ev["book_values"],
                    audit_values=ev["audit_values"],
                    row_ids=ev.get("row_ids"),
                    item_ids=ev.get("item_ids"),
                    show_correlation=opts.plotScatterCorrelation,
                    show_ids=opts.plotScatterId,
                    book_label=display_col_name(data, opts.values) or "Book value",
                    audit_label=display_col_name(data, opts.values_audit) or "Audit value",
                    book_meta=book_meta,
                    audit_meta=audit_meta,
                ),
            )

        if (
            bayesian
            and not workflow
            and opts.plotSequentialAnalysis
            and opts.dataType != "stats"
            and opts.materiality_test
            and mat_rel is not None
            and not opts.stratum
            and not opts.separateMisstatement
            and not getattr(opts, "hurdle", False)
            and ev.get("taints_expanded") is not None
            and ev.get("prior") is not None
        ):
            seq = evaluation_sequential_bf(
                taints_expanded=ev["taints_expanded"],
                prior=ev["prior"],
                materiality=mat_rel,
                alternative=opts.area,
                N_units=N_eff if N_eff > 0 else None,
            )
            sec.plot(
                "evaluation_sequential_plot",
                "Sequential Analysis",
                plot_sequential_bf(n_vals=seq["n"], bf_vals=seq["bf"], bf_type="BF10"),
            )

    # Conclusion Section + Corrections Table
    if math.isfinite(ub_rel) and math.isfinite(prec_rel):
        with audit_section(report, "conclusion", "Conclusion") as csec:
            if opts.explanatoryText:
                approve_m = True
                mat_cmp_lbl = "performance materiality"
                if opts.materiality_test and mat_rel is not None:
                    target_m = mat_rel
                    if workflow and opts.overallMateriality:
                        mat_cmp_lbl = "overall materiality"
                        target_m = (
                            (opts.overallMaterialityAmount / N_eff)
                            if (opts.overallMaterialityType == "overallMaterialityAbsolute" and N_eff > 0)
                            else opts.overallMaterialityPercentage
                        )
                    approve_m = ub_rel < target_m
                approve_p = (prec_rel <= opts.min_precision_rel_val) if opts.min_precision_test else True
                achieved = "You have achieved your initial sampling objectives." if (approve_m and approve_p) else "You have not achieved your initial sampling objectives."
                csec.text(
                    "conclusion_text",
                    (
                        f"At {conf_eff * 100:.2f}% confidence, the upper bound ({ub_rel * 100:.2f}%) is "
                        f"{'below' if approve_m else 'above'} the {mat_cmp_lbl}. "
                        f"Obtained precision is {prec_rel * 100:.2f}%. {achieved}"
                    ),
                )

            if opts.tableCorrections:
                if not opts.materiality_test and opts.min_precision_test:
                    cname = f"No misstatements with {opts.min_precision_rel_val * 100:.2f}% precision"
                    corr_val = ub_rel - opts.min_precision_rel_val
                    cfn = "The correction to achieve no misstatements is the upper bound minus the minimum precision."
                elif opts.materiality_test and not opts.min_precision_test:
                    cname = f"No misstatements with {opts.conf_level * 100:.2f}% confidence"
                    corr_val = ub_rel
                    cfn = "The correction to achieve no misstatements is the upper bound."
                else:
                    cname = (
                        f"No misstatements with {opts.conf_level * 100:.2f}% confidence "
                        f"and {opts.min_precision_rel_val * 100:.2f}% precision"
                    )
                    corr_val = ub_rel
                    cfn = "The correction to achieve no misstatements is the upper bound."
                if opts.display == "amount" and N_eff > 0:
                    corr_val *= math.ceil(N_eff)
                csec.table(
                    "conclusion_corrections",
                    "Corrections to Population",
                    columns=[
                        jasp.TableColumn(key="name", label="", type="string"),
                        jasp.TableColumn(key="correction", label="Correction", type="number", format_spec=mon_fmt),
                    ],
                    rows=[{"name": cname, "correction": corr_val}],
                    footnotes=make_footnotes([cfn], prefix="corr_fn"),
                )

    return ev


# ---------------------------------------------------------------------------
# Registered NEO Analyses
# ---------------------------------------------------------------------------


@jasp.analysis("auditClassicalEvaluation", options_model=ClassicalEvaluationOptions)
def run_classical_evaluation(data: jasp.Dataset | None, opts: ClassicalEvaluationOptions) -> jasp.Report:
    report = jasp.Report()
    render_evaluation_stage(report, data, opts, bayesian=False, workflow=False)
    return report


@jasp.analysis("auditBayesianEvaluation", options_model=BayesianEvaluationOptions)
def run_bayesian_evaluation(data: jasp.Dataset | None, opts: BayesianEvaluationOptions) -> jasp.Report:
    report = jasp.Report()
    render_evaluation_stage(report, data, opts, bayesian=True, workflow=False)
    return report
