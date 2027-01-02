"""Comprehensive 4-layer test suite for NEO JASP Audit (`jaspAuditNeo`).

Covers:
- Layer 0: Module contract, manifest, 0 QML warnings (`check_qml_options=True`), 0 `FileSelector`/disk I/O.
- Layer 1: Exact statistical parity against `jfa` / Classic `jaspAudit` golden values across all 13 analyses.
- Layer 2: Step DAG & LocalDiskCas cache hit verification.
- Layer 3: D11 `_end` encoded datasets, Unicode/special-char column names, non-alphabetical Arrow Dictionary
  factor-level preservation, NEO `output_dataset` & `output_column` contracts, QML `{value, types}` envelopes,
  edge cases, and full Vega-Lite v6 plot emission.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_encoded_dataset,
    run as jasp_run,
)
from jasp_audit import (
    MODULE,
    run_bayesian_estimation,
    run_bayesian_evaluation,
    run_bayesian_planning,
    run_bayesian_workflow,
    run_benfords_law,
    run_classical_estimation,
    run_classical_evaluation,
    run_classical_fairness,
    run_classical_fairness_workflow,
    run_classical_planning,
    run_classical_workflow,
    run_number_bunching,
    run_selection,
)
from jasp_audit._jfa_engine import (
    audit_prior,
    digit_test,
    evaluation,
    evaluation_stratified,
    extract_digits,
    fairness_selection,
    repeated_test,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_population_df(n: int = 120, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ids = [f"INV-{i:04d}" for i in range(1, n + 1)]
    book = np.round(rng.uniform(100.0, 2000.0, size=n), 2)
    # Include a couple of negative book values for critical-item tests
    book[3] = -150.0
    book[10] = -45.0
    # Audit values mostly match book values, with 6 overstated and 2 understated items
    audit = book.copy()
    for idx in (0, 5, 12, 25, 40, 75):
        audit[idx] = np.round(book[idx] * 0.4, 2)
    audit[15] = np.round(book[15] * 1.15, 2)
    audit[30] = np.round(book[30] * 1.10, 2)
    strata = ["Store B" if i % 3 == 0 else ("Store A" if i % 3 == 1 else "Warehouse") for i in range(n)]
    times = np.where(np.arange(n) % 2 == 0, 1, 0)
    times[0] = 2
    rank = np.arange(n, 0, -1, dtype=np.float64)
    return pl.DataFrame(
        {
            "ID": ids,
            "bookValue": book,
            "auditValue": audit,
            "Stratum": strata,
            "Selected": times,
            "Rank": rank,
            "Dept": ["Sales" if i % 2 == 0 else "Ops" for i in range(n)],
        }
    )


def _make_fairness_df(n: int = 240, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    groups = rng.choice(["Zebra", "Alpha", "Middle"], size=n, p=[0.4, 0.35, 0.25])
    target = []
    pred = []
    for g in groups:
        p_true = 0.55 if g == "Zebra" else (0.45 if g == "Alpha" else 0.50)
        y = "yes" if rng.random() < p_true else "no"
        # Deliberate disparity on Zebra vs Alpha
        if y == "yes":
            p_hat = 0.80 if g == "Zebra" else (0.55 if g == "Alpha" else 0.70)
        else:
            p_hat = 0.25 if g == "Zebra" else (0.40 if g == "Alpha" else 0.30)
        yp = "yes" if rng.random() < p_hat else "no"
        target.append(y)
        pred.append(yp)
    return pl.DataFrame({"Protected": groups.tolist(), "Target": target, "Predicted": pred})


# ---------------------------------------------------------------------------
# Layer 0: Module Contract, Manifest, QML Options, & NEO Rule #6 Audit
# ---------------------------------------------------------------------------


def test_module_contract_and_zero_qml_warnings():
    warns = assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML option warnings: {warns}"
    assert len(MODULE.analyses) == 13
    expected = {
        "auditClassicalWorkflow",
        "auditBayesianWorkflow",
        "auditClassicalPlanning",
        "auditBayesianPlanning",
        "auditSelection",
        "auditClassicalEvaluation",
        "auditBayesianEvaluation",
        "auditClassicalEstimation",
        "auditBayesianEstimation",
        "auditClassicalBenfordsLaw",
        "auditClassicalNumberBunching",
        "auditClassicalFairnessWorkflow",
        "auditClassicalFairness",
    }
    assert set(MODULE.analyses.keys()) == expected


def test_no_file_selector_or_host_disk_io():
    mod_root = Path(MODULE.ui_dir)
    for qml_file in mod_root.rglob("*.qml"):
        txt = qml_file.read_text(encoding="utf-8")
        assert "FileSelector" not in txt, f"Forbidden FileSelector found in {qml_file}"
    src_root = mod_root.parent
    for py_file in src_root.glob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        assert "write_csv" not in txt and "csv.writer" not in txt, f"Forbidden host CSV write found in {py_file}"


# ---------------------------------------------------------------------------
# Layer 1: Classical & Bayesian Planning (`jfa` exact golden parity)
# ---------------------------------------------------------------------------


def test_classical_planning_golden_parity():
    # Golden Test 1: Binomial, M = 0.05, conf = 0.95 -> n = 59
    r1 = jasp_run(
        run_classical_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_rel",
            "materiality_rel_val": 0.05,
            "n_units": 1000,
            "conf_level": 0.95,
            "likelihood": "binomial",
            "plotSampleSizes": True,
            "plotErrorDist": True,
        },
    )
    row1 = r1.table("planning_summary").rows[0]
    assert row1["n"] == 59
    assert math.isclose(row1["dr"], 0.05, rel_tol=1e-9)
    assert "planning_compare_distributions" in r1.node_ids
    assert "planning_compare_errors" in r1.node_ids
    assert "planning_error_dist" in r1.node_ids

    # Golden Test 2: Poisson + ARM (cr = medium -> 0.52), M = 70161 / 1200000 -> n = 41
    r2 = jasp_run(
        run_classical_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_abs",
            "materiality_abs_val": 70161,
            "n_units": 1200000,
            "cr": "medium",
            "conf_level": 0.95,
            "likelihood": "poisson",
            "plotErrorDist": True,
        },
    )
    row2 = r2.table("planning_summary").rows[0]
    assert row2["n"] == 41
    assert math.isclose(row2["dr"], 0.05 / 0.52, rel_tol=1e-9)

    # Golden Test 3: Hypergeometric + ARM (cr = medium), N = 120000, M = 7016 -> n = 39
    r3 = jasp_run(
        run_classical_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_abs",
            "materiality_abs_val": 7016,
            "n_units": 120000,
            "cr": "medium",
            "conf_level": 0.95,
            "likelihood": "hypergeometric",
            "plotErrorDist": True,
        },
    )
    assert r3.table("planning_summary").rows[0]["n"] == 39

    # Min precision objective alone + combined
    r4 = jasp_run(
        run_classical_planning,
        None,
        {
            "materiality_test": False,
            "min_precision_test": True,
            "min_precision_rel_val": 0.05,
            "conf_level": 0.95,
            "likelihood": "binomial",
        },
    )
    assert r4.table("planning_summary").rows[0]["n"] == 59


def test_bayesian_planning_golden_parity():
    # Golden Test 1: Beta(1, 1), M = 0.05 -> n = 58
    r1 = jasp_run(
        run_bayesian_planning,
        None,
        {
            "materiality_test": True,
            "materiality_rel_val": 0.05,
            "n_units": 1000,
            "conf_level": 0.95,
            "likelihood": "binomial",
            "prior_method": "param",
            "alpha": 1.0,
            "beta": 1.0,
            "tablePrior": True,
            "plotPrior": True,
            "plotPriorWithPosterior": True,
            "plotPriorPredictive": True,
            "plotSampleSizes": True,
        },
    )
    assert r1.table("planning_summary").rows[0]["n"] == 58
    pp_rows = r1.table("planning_prior_posterior").rows
    assert math.isclose(pp_rows[1]["bound"], 0.04950760988822689, rel_tol=1e-7)
    assert math.isclose(pp_rows[2]["odds"], 372.7968039129527, rel_tol=1e-6)
    assert "planning_prior_posterior_plot" in r1.node_ids
    assert "planning_prior_predictive" in r1.node_ids

    # Golden Test 2: Gamma + ARM (cr = medium), M = 70161/1400000 -> prior gamma(1, 13), n = 47
    r2 = jasp_run(
        run_bayesian_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_abs",
            "materiality_abs_val": 70161,
            "n_units": 1400000,
            "likelihood": "poisson",
            "prior_method": "arm",
            "cr": "medium",
            "tablePrior": True,
            "plotPrior": True,
        },
    )
    assert r2.table("planning_summary").rows[0]["n"] == 47
    pp2 = r2.table("planning_prior_posterior").rows
    assert "gamma(α = 1, β = 13)" in pp2[0]["form"]
    assert math.isclose(pp2[1]["bound"], 0.04992887122589984, rel_tol=1e-7)

    # Golden Test 3: Beta-Binomial(N=100, 1, 1), M = 20/100 -> n = 12, post bound = 19, hMin = 0.9540026
    r3 = jasp_run(
        run_bayesian_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_abs",
            "materiality_abs_val": 20,
            "n_units": 100,
            "likelihood": "hypergeometric",
            "prior_method": "param",
            "alpha": 1.0,
            "beta": 1.0,
            "tablePrior": True,
            "plotPrior": True,
        },
    )
    assert r3.table("planning_summary").rows[0]["n"] == 12
    pp3 = r3.table("planning_prior_posterior").rows
    assert math.isclose(pp3[0]["hMin"], 20.0 / 101.0, rel_tol=1e-7)
    assert math.isclose(pp3[1]["hMin"], 0.9540026213976575, rel_tol=1e-7)
    assert pp3[1]["bound"] == 19.0

    # Impartial prior has exact 50/50 split on H- vs H+
    pr_imp = audit_prior(method="impartial", likelihood="binomial", materiality=0.05, expected=0.0)
    assert math.isclose(pr_imp["hypotheses"]["p_h1"], 0.5, rel_tol=1e-6)
    pr_imp_exp = audit_prior(method="impartial", likelihood="poisson", materiality=0.05, expected=0.01)
    assert math.isclose(pr_imp_exp["hypotheses"]["p_h1"], 0.5, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# Layer 1 + NEO Dataset I/O: Audit Selection (`output_dataset` & `output_column`)
# ---------------------------------------------------------------------------


def test_selection_methods_and_neo_dataset_and_column_outputs():
    df = _make_population_df(n=80, seed=11)
    # 1. MUS Fixed Interval + NEO output_column + NEO output_dataset
    r_mus = jasp_run(
        run_selection,
        df,
        {
            "id": {"value": "ID", "types": ["nominal"]},
            "values": {"value": "bookValue", "types": ["scale"]},
            "variables": {"value": ["Dept"], "types": ["nominal"]},
            "n": 20,
            "units": "values",
            "sampling_method": "interval",
            "startMethod": "fixedStart",
            "start": 10,
            "seed": 42,
            "tableDescriptives": True,
            "tableSample": True,
            "tableSampleSort": True,
            "tableSampleSortOrder": "descending",
            "name_indicator": "sel_times",
            "export_sample": True,
            "export_dataset_title": "Q4 Audit Sample",
        },
    )
    sum_row = r_mus.table("selection_summary").rows[0]
    assert sum_row["size"] == 20
    assert "selection_interval" in r_mus.node_ids
    assert "selection_descriptives" in r_mus.node_ids
    assert "selection_sample_items" in r_mus.node_ids

    # Verify NEO `output_column` indicator sums to n = 20
    ind_series = r_mus.output_column("selection_indicator")
    assert len(ind_series) == df.height
    assert int(ind_series.sum()) == 20

    # Verify NEO `output_dataset` live workspace table (no CSV on disk!)
    out_ds = r_mus.output_dataset("audit_sample")
    assert out_ds.height == sum_row["items"]
    assert {"Row", "sel_times", "ID", "bookValue", "Dept", "auditResult"}.issubset(set(out_ds.columns))
    assert int(out_ds["sel_times"].sum()) == 20

    # 2. Test cell, random (items & values), and modified sieve sampling (deterministic seed)
    for units, method in [("items", "random"), ("values", "cell"), ("values", "random"), ("values", "sieve")]:
        r_m = jasp_run(
            run_selection,
            df,
            {
                "id": "ID",
                "values": "bookValue",
                "n": 15,
                "units": units,
                "sampling_method": method,
                "seed": 123,
                "randomize": (method == "random"),
            },
        )
        assert r_m.table("selection_summary").rows[0]["size"] == 15


# ---------------------------------------------------------------------------
# Layer 1: Classical & Bayesian Evaluation (all methods, Stringer, Stratified, Hurdle, Partial)
# ---------------------------------------------------------------------------


def test_classical_evaluation_golden_and_all_methods():
    # Golden Test 1: Summary stats Binomial + ARM (n=93, x=1, M=0.05, cr=medium)
    r1 = jasp_run(
        run_classical_evaluation,
        pl.DataFrame(),
        {
            "dataType": "stats",
            "n": 93,
            "x": 1,
            "materiality_test": True,
            "materiality_rel_val": 0.05,
            "cr": "medium",
            "method": "binomial",
            "area": "less",
            "plotObjectives": True,
            "plotEstimates": True,
        },
    )
    row1 = r1.table("evaluation_summary").rows[0]
    assert math.isclose(row1["ub"], 0.04169080092554922, rel_tol=1e-7)
    assert math.isclose(row1["p"], 0.049975795242616486, rel_tol=1e-7)

    # Golden Test 2: Two-sided Binomial (n=83, x=42, M=0.2)
    r2 = jasp_run(
        run_classical_evaluation,
        pl.DataFrame(),
        {
            "dataType": "stats",
            "n": 83,
            "x": 42,
            "materiality_test": True,
            "materiality_rel_val": 0.2,
            "method": "binomial",
            "area": "two.sided",
        },
    )
    row2 = r2.table("evaluation_summary").rows[0]
    assert math.isclose(row2["lb"], 0.39397937754669077, rel_tol=1e-7)
    assert math.isclose(row2["ub"], 0.6176264610111281, rel_tol=1e-7)
    assert math.isclose(row2["p"], 5.132401197708304e-10, rel_tol=1e-6)

    # Continuous sample evaluation across Stringer (with & without LTA), Poisson, Hypergeometric, MPU, Direct, Difference, Quotient, Regression
    df = _make_population_df(n=100, seed=5)
    pop_val = float(df["bookValue"].sum())
    sample_df = df.filter(pl.col("Selected") > 0)

    r_str_lta = jasp_run(
        run_classical_evaluation,
        sample_df,
        {
            "dataType": "data",
            "id": "ID",
            "values": "bookValue",
            "values.audit": "auditValue",
            "times": "Selected",
            "n_items": df.height,
            "n_units": pop_val,
            "materiality_test": True,
            "materiality_rel_val": 0.10,
            "method": "stringer.binomial",
            "lta": True,
            "tableTaints": True,
            "tableCorrections": True,
            "plotObjectives": True,
            "plotEstimates": True,
            "plotScatter": True,
            "plotScatterCorrelation": True,
            "plotScatterId": True,
        },
    )
    r_str_nolta = jasp_run(
        run_classical_evaluation,
        sample_df,
        {
            "dataType": "data",
            "id": "ID",
            "values": "bookValue",
            "values.audit": "auditValue",
            "times": "Selected",
            "n_items": df.height,
            "n_units": pop_val,
            "materiality_test": True,
            "materiality_rel_val": 0.10,
            "method": "stringer.binomial",
            "lta": False,
        },
    )
    # LTA adjustment reduces upper bound when understatements exist
    assert r_str_lta.table("evaluation_summary").rows[0]["ub"] < r_str_nolta.table("evaluation_summary").rows[0]["ub"]
    assert "evaluation_taints" in r_str_lta.node_ids
    assert "conclusion_corrections" in r_str_lta.node_ids
    assert "evaluation_scatter_plot" in r_str_lta.node_ids

    for m in ("poisson", "hypergeometric", "mpu", "direct", "difference", "quotient", "regression"):
        rm = jasp_run(
            run_classical_evaluation,
            sample_df,
            {
                "dataType": "data",
                "id": "ID",
                "values": "bookValue",
                "values.audit": "auditValue",
                "n_items": df.height,
                "n_units": pop_val,
                "materiality_test": True,
                "materiality_rel_val": 0.15,
                "method": m,
            },
        )
        assert math.isfinite(rm.table("evaluation_summary").rows[0]["ub"])


def test_bayesian_evaluation_golden_stratified_hurdle_and_partial():
    # Golden Test 1: Beta(1, 1), n=80, x=1, M=0.05 -> ub=0.05723000, bf=211.088638
    r1 = jasp_run(
        run_bayesian_evaluation,
        pl.DataFrame(),
        {
            "dataType": "stats",
            "n": 80,
            "x": 1,
            "n_items": 3500,
            "n_units": 1200000,
            "materiality_test": True,
            "materiality_rel_val": 0.05,
            "method": "binomial",
            "prior_method": "default",
            "area": "less",
            "tablePriorPosterior": True,
            "plotPosterior": True,
            "plotPosteriorInfo": True,
            "plotPosteriorPredictive": True,
            "plotObjectives": True,
        },
    )
    row1 = r1.table("evaluation_summary").rows[0]
    assert math.isclose(row1["ub"], 0.05722999982329169, rel_tol=1e-7)
    assert math.isclose(row1["bf"], 211.08863810245768, rel_tol=1e-6)
    assert "evaluation_prior_posterior_plot" in r1.node_ids
    assert "evaluation_posterior_predictive" in r1.node_ids

    # Golden Test 2: Two-sided Savage-Dickey Beta(1, 1), n=83, x=42, M=0.2
    r2 = jasp_run(
        run_bayesian_evaluation,
        pl.DataFrame(),
        {
            "dataType": "stats",
            "n": 83,
            "x": 42,
            "materiality_test": True,
            "materiality_rel_val": 0.2,
            "method": "binomial",
            "prior_method": "default",
            "area": "two.sided",
        },
    )
    row2 = r2.table("evaluation_summary").rows[0]
    assert math.isclose(row2["lb"], 0.4003528379488728, rel_tol=1e-7)
    assert math.isclose(row2["ub"], 0.6111495302584492, rel_tol=1e-7)
    assert math.isclose(row2["bf"], 30323119.916073553, rel_tol=1e-5)

    df = _make_population_df(n=100, seed=9)
    pop_val = float(df["bookValue"].sum())

    # Stratified evaluation (pdata, independent & partial pooling) + sequential BF
    for pooling in (False, True):
        rs = jasp_run(
            run_bayesian_evaluation,
            df,
            {
                "dataType": "pdata",
                "id": "ID",
                "values": "bookValue",
                "values.audit": "auditValue",
                "times": "Selected",
                "stratum": "Stratum",
                "pooling": pooling,
                "materiality_test": True,
                "materiality_rel_val": 0.15,
                "method": "binomial",
                "prior_method": "default",
                "plotEstimates": True,
                "plotPosterior": True,
                "plotPosteriorInfo": False,
                "mcmc.seed": 7,
            },
        )
        assert len(rs.table("evaluation_strata").rows) == 3

    # Hurdle model + Partial Projection (with Bayesian Pearson correlation assumption check)
    sample_df = df.filter(pl.col("Selected") > 0)
    r_hurdle = jasp_run(
        run_bayesian_evaluation,
        sample_df,
        {
            "dataType": "data",
            "id": "ID",
            "values": "bookValue",
            "values.audit": "auditValue",
            "n_items": df.height,
            "n_units": pop_val,
            "materiality_test": True,
            "materiality_rel_val": 0.15,
            "method": "binomial",
            "hurdle": True,
            "plotPosterior": True,
            "plotPosteriorInfo": False,
            "mcmc.seed": 19,
        },
    )
    assert 0.0 < r_hurdle.table("evaluation_summary").rows[0]["ub"] < 1.0

    r_part = jasp_run(
        run_bayesian_evaluation,
        sample_df,
        {
            "dataType": "data",
            "id": "ID",
            "values": "bookValue",
            "values.audit": "auditValue",
            "n_items": df.height,
            "n_units": pop_val,
            "materiality_test": True,
            "materiality_rel_val": 0.15,
            "method": "binomial",
            "separateMisstatement": True,
            "tableAssumptions": True,
            "tablePriorPosterior": True,
        },
    )
    assert "evaluation_assumptions" in r_part.node_ids
    assert math.isfinite(r_part.table("evaluation_assumptions").rows[0]["bayesfactor"])

    # Sequential BF plot on continuous data
    r_seq = jasp_run(
        run_bayesian_evaluation,
        sample_df,
        {
            "dataType": "data",
            "id": "ID",
            "values": "bookValue",
            "values.audit": "auditValue",
            "times": "Selected",
            "n_items": df.height,
            "n_units": pop_val,
            "materiality_test": True,
            "materiality_rel_val": 0.15,
            "method": "poisson",
            "plotSequentialAnalysis": True,
        },
    )
    assert "evaluation_sequential_plot" in r_seq.node_ids


# ---------------------------------------------------------------------------
# Layer 1: Classical & Bayesian Sampling Workflows (all 4 stages + output_column)
# ---------------------------------------------------------------------------


def test_classical_and_bayesian_workflows_end_to_end():
    df = _make_population_df(n=120, seed=17)
    base_opts = {
        "id": "ID",
        "values": "bookValue",
        "values.audit": "auditValue",
        "materiality_test": True,
        "materiality_type": "materiality_rel",
        "materiality_rel_val": 0.10,
        "expected_type": "expected_rel",
        "expected_rel_val": 0.01,
        "likelihood": "poisson",
        "method": "poisson",
        "tableBookDist": True,
        "plotBookDist": True,
        "samplingChecked": True,
        "units": "values",
        "sampling_method": "interval",
        "startMethod": "fixedStart",
        "start": 1,
        "executionChecked": True,
        "pasteVariables": True,
        "indicator_col": "wf_selected",
        "variable_col": "wf_audit_init",
        "critical_negative": True,
        "critical_name": "wf_critical",
        "annotation": "continuous",
        "evaluationChecked": True,
        "tableTaints": True,
        "tableCorrections": True,
        "plotObjectives": True,
        "overallMateriality": True,
        "overallMaterialityType": "overallMaterialityRelative",
        "overallMaterialityPercentage": 0.12,
    }
    rc = jasp_run(run_classical_workflow, df, base_opts)
    assert "procedure_book_dist_table" in rc.node_ids
    assert "procedure_book_dist_plot" in rc.node_ids
    assert "planning_summary" in rc.node_ids
    assert "selection_summary" in rc.node_ids
    assert "evaluation_summary" in rc.node_ids
    assert "conclusion_corrections" in rc.node_ids
    # Output columns emitted cleanly
    assert int(rc.output_column("critical_items").sum()) == 2
    assert int(rc.output_column("selection_indicator").sum()) == rc.table("planning_summary").rows[0]["n"]
    assert "audit_result_init" in rc.output_column_tables

    rb = jasp_run(
        run_bayesian_workflow,
        df,
        {
            **base_opts,
            "prior_method": "default",
            "tablePrior": True,
            "tablePriorPosterior": True,
            "plotPrior": True,
            "plotPosterior": True,
            "plotPosteriorInfo": True,
        },
    )
    assert "planning_prior_posterior" in rb.node_ids
    assert "evaluation_prior_posterior" in rb.node_ids
    assert "evaluation_prior_posterior_plot" in rb.node_ids


# ---------------------------------------------------------------------------
# Layer 1: Classical & Bayesian True Value Estimation
# ---------------------------------------------------------------------------


def test_classical_and_bayesian_estimation_all_estimators():
    rng = np.random.default_rng(101)
    book = np.round(rng.uniform(400.0, 1200.0, size=40), 2)
    audit = np.round(book * rng.uniform(0.94, 1.01, size=40), 2)
    df = pl.DataFrame({"Book": book, "Audit": audit})
    N = 1000
    B = 769458.0

    for est in ("mpu", "difference", "ratio", "regression"):
        rc = jasp_run(
            run_classical_estimation,
            df,
            {
                "bookValues": "Book",
                "auditValues": "Audit",
                "estimator": est,
                "populationSize": N,
                "populationValue": B,
                "confidence": 0.95,
                "requiredSampleSizeTable": True,
                "requiredUncertainty": 15000.0,
                "correlationPlot": (est == "regression"),
            },
        )
        row_c = rc.table("estimation_table").rows[0]
        assert row_c["lower"] < row_c["estimate"] < row_c["upper"]
        assert math.isclose(row_c["upper"] - row_c["estimate"], row_c["uncertainty"], rel_tol=1e-9)
        assert rc.table("required_sample_size").rows[0]["n"] >= 1

        rb = jasp_run(
            run_bayesian_estimation,
            df,
            {
                "bookValues": "Book",
                "auditValues": "Audit",
                "estimator": est,
                "populationSize": N,
                "populationValue": B,
                "confidence": 0.95,
                "priorSetup": "priorCustom" if est == "difference" else "priorDefault",
                "priorMu": -20.0,
                "priorKappa": 50.0,
                "priorNu": 50.0,
                "priorSigma2": 4000.0,
                "priorAndPosteriorPlot": (est in ("difference", "regression")),
                "correlationPlot": (est == "ratio"),
            },
        )
        row_b = rb.table("bayesian_estimation_table").rows[0]
        assert row_b["lower"] < row_b["estimate"] < row_b["upper"]


# ---------------------------------------------------------------------------
# Layer 1: Benford's Law & Repeated Values (Number Bunching)
# ---------------------------------------------------------------------------


def test_benfords_law_exact_parity_and_plots():
    # Construct exact digit distribution matching sinoForest counts [231, 124, 97, 70, 64, 54, 40, 54, 38] (N = 772)
    counts = [231, 124, 97, 70, 64, 54, 40, 54, 38]
    vals = []
    for d, c in enumerate(counts, start=1):
        vals.extend([float(d * 100 + (i % 90) + 1) for i in range(c)])
    df = pl.DataFrame({"Amount": vals})

    r = jasp_run(
        run_benfords_law,
        df,
        {
            "values": "Amount",
            "distribution": "benford",
            "digits": "first",
            "bayesFactorType": "BF10",
            "concentration": 1.0,
            "summaryTable": True,
            "confidenceInterval": True,
            "expectedCounts": True,
            "matchTable": True,
            "match": 9,
            "benfordsLawPlot": True,
            "robustnessPlot": True,
            "sequentialPlot": True,
        },
    )
    omni = r.table("omnibus_test").rows[0]
    assert omni["N"] == 772
    assert math.isclose(omni["value"], 7.651742698949984, rel_tol=1e-9)
    assert math.isclose(omni["mad"], 0.00659813521950867, rel_tol=1e-9)
    assert math.isclose(omni["pvalue"], 0.4682063813003677, rel_tol=1e-8)
    assert math.isclose(omni["bf"], 1.4493429670675996e-07, rel_tol=1e-6)

    freq_rows = r.table("frequency_table").rows
    assert len(freq_rows) == 9
    assert math.isclose(freq_rows[0]["bf"], 0.04152294249024667, rel_tol=1e-6)
    assert len(r.table("matched_rows").rows) == 38
    assert "benford_observed_expected_plot" in r.node_ids
    assert "benford_robustness_plot" in r.node_ids
    assert "benford_sequential_plot" in r.node_ids

    # Inspect Benford plot specs for Classic & R NG parity (CI error bars + legend,
    # [1, 101] robustness range + 5 legend markers with 0 curve-colliding text, and
    # 4-prior sequential plot including Ultraconcentrated alpha = 50 + right-margin band)
    oe_spec = r.plot("benford_observed_expected_plot").spec
    oe_layers = oe_spec["layer"]
    oe_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in oe_layers]
    assert oe_marks == ["bar", "rule", "tick", "line", "point"]
    assert oe_layers[0]["encoding"]["y"]["field"] == "expected"
    assert oe_layers[0]["encoding"]["color"]["field"] == "category"
    assert oe_layers[0]["encoding"]["color"]["legend"]["title"] == "Series"
    assert oe_layers[1]["encoding"]["y"]["field"] == "lb"
    assert oe_layers[1]["encoding"]["y2"]["field"] == "ub"
    assert oe_layers[3]["encoding"]["y"]["field"] == "observed"
    assert oe_layers[4]["encoding"]["y"]["field"] == "observed"

    rob_spec = r.plot("benford_robustness_plot").spec
    rob_layers = rob_spec["layer"]
    rob_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in rob_layers]
    assert "text" not in rob_marks  # zero floating text colliding with curve
    rob_line_layer = next(ly for ly in rob_layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    rob_pts_layer = next(ly for ly in rob_layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "point")
    rob_curve_rows = rob_spec["datasets"][rob_line_layer["data"]["name"]]
    rob_concs = [row["concentration"] for row in rob_curve_rows]
    assert min(rob_concs) == pytest.approx(1.0)
    assert max(rob_concs) == pytest.approx(101.0)
    rob_marker_labels = rob_pts_layer["encoding"]["color"]["scale"]["domain"]
    assert len(rob_marker_labels) == 5
    for prefix in ("Max BF", "User prior", "Uniform", "Concentrated", "Ultraconcentrated"):
        assert any(lbl.startswith(prefix) for lbl in rob_marker_labels), rob_marker_labels

    seq_spec = r.plot("benford_sequential_plot").spec
    assert "hconcat" in seq_spec and len(seq_spec["hconcat"]) == 2
    seq_main, seq_ev = seq_spec["hconcat"]
    seq_main_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in seq_main["layer"]]
    assert "text" not in seq_main_marks  # evidence labels live outside curve frame
    seq_line_layer = next(ly for ly in seq_main["layer"] if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    seq_series_domain = seq_line_layer["encoding"]["color"]["scale"]["domain"]
    assert seq_series_domain == [
        "User prior",
        "Uniform prior",
        "Concentrated prior",
        "Ultraconcentrated prior",
    ]
    seq_rows = seq_spec["datasets"][seq_line_layer["data"]["name"]]
    ultra_rows = [row for row in seq_rows if row["series"] == "Ultraconcentrated prior"]
    assert len(ultra_rows) >= 2 and ultra_rows[0]["n"] == 0 and ultra_rows[-1]["n"] == 772
    seq_ev_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in seq_ev["layer"]]
    assert "text" in seq_ev_marks

    # Also test firsttwo + uniform + BF01 & last + logBF10
    r_ft = jasp_run(
        run_benfords_law,
        df,
        {"values": "Amount", "distribution": "uniform", "digits": "firsttwo", "bayesFactorType": "BF01", "benfordsLawPlot": True},
    )
    assert len(r_ft.table("frequency_table").rows) == 90

    r_last = jasp_run(
        run_benfords_law,
        df,
        {"values": "Amount", "distribution": "uniform", "digits": "last", "bayesFactorType": "logBF10"},
    )
    assert r_last.table("omnibus_test").rows[0]["df"] == 8


def test_number_bunching_exact_stats_and_plots():
    rng = np.random.default_rng(2025)
    # Create dataset with intentional repeated decimal values (bunching)
    base = np.round(rng.uniform(10.0, 60.0, size=140), 2)
    repeated = np.array([25.45] * 12 + [31.80] * 10 + [42.15] * 8)
    vals = np.concatenate([base, repeated])
    df = pl.DataFrame({"Score": vals})

    r = jasp_run(
        run_number_bunching,
        df,
        {
            "values": "Score",
            "avgFrequency": True,
            "entropy": True,
            "shuffle": "lasttwo",
            "correlationTable": True,
            "summaryTable": True,
            "numberBunchingSimulationPlots": True,
            "numberBunchingHistogram": True,
            "noHeads": 3,
            "noSamples": 200,
            "seed": 1,
        },
    )
    t_row = r.table("repeated_values_test").rows[0]
    _, cnts = np.unique(vals, return_counts=True)
    expected_af = float(np.sum(cnts**2)) / len(vals)
    expected_ent = float(-np.sum((cnts / len(vals)) * np.log(cnts / len(vals))))
    assert math.isclose(t_row["avgFreq"], expected_af, rel_tol=1e-12)
    assert math.isclose(t_row["entropy"], expected_ent, rel_tol=1e-12)
    assert t_row["pvalue1"] < 0.05  # strong bunching detected!
    assert len(r.table("assumption_checks").rows) == 2
    assert "sim_frequency_plot" in r.node_ids
    assert "sim_entropy_plot" in r.node_ids
    assert "individual_values_histogram" in r.node_ids


# ---------------------------------------------------------------------------
# Layer 1: Algorithmic Fairness Evaluation & Workflow (all 9 metrics + Bayesian)
# ---------------------------------------------------------------------------


def test_fairness_all_9_metrics_and_workflow_decision_tree():
    df = _make_fairness_df(n=240, seed=7)

    # Verify all 9 decision-tree paths produce all 9 distinct fairness metrics
    tree_cases = [
        ("firstquestion_no", "secondquestion_both", "thirdquestion_both", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "pp"),
        ("firstquestion_yes", "secondquestion_both", "thirdquestion_both", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "eo"),
        ("firstquestion_yes", "secondquestion_incorrect", "thirdquestion_both", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "fprp"),
        ("firstquestion_yes", "secondquestion_incorrect", "thirdquestion_both", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FN", "fnrp"),
        ("firstquestion_yes", "secondquestion_correct", "thirdquestion_both", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "ap"),
        ("firstquestion_yes", "secondquestion_correct", "thirdquestion_positive", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "prp"),
        ("firstquestion_yes", "secondquestion_correct", "thirdquestion_positive", "fourthquestion_caseA_FN", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "tprp"),
        ("firstquestion_yes", "secondquestion_correct", "thirdquestion_negative", "fourthquestion_caseA_FP", "fourthquestion_caseB_FP", "fourthquestion_caseC_FP", "sp"),
        ("firstquestion_yes", "secondquestion_correct", "thirdquestion_negative", "fourthquestion_caseA_FP", "fourthquestion_caseB_FN", "fourthquestion_caseC_FP", "npvp"),
    ]
    for q1, q2, q3, q4a, q4b, q4c, expected_m in tree_cases:
        assert fairness_selection(q1, q2, q3, q4a, q4b, q4c)["measure"] == expected_m

    # Test single-metric Fairness Evaluation + Bayesian fairness plots + confusion matrix modes
    r_prp = jasp_run(
        run_classical_fairness,
        df,
        {
            "protected": "Protected",
            "target": "Target",
            "predictions": "Predicted",
            "privileged": "Zebra",
            "positive": "yes",
            "metric": "prp",
            "comparisonsTable": True,
            "performanceTable": True,
            "confusionTable": True,
            "parityPlot": True,
            "posteriorPlot": True,
            "robustnessPlot": True,
            "sequentialPlot": True,
            "seed": 1,
        },
    )
    comp_rows = r_prp.table("fairness_comparisons").rows
    assert comp_rows[0]["group"] == "Zebra (P)"
    assert comp_rows[0]["parity"] == 1.0
    assert "fairness_parity" in r_prp.node_ids
    assert "fairness_posterior" in r_prp.node_ids
    assert "fairness_robustness" in r_prp.node_ids
    assert "fairness_sequential" in r_prp.node_ids

    # Test Equalized Odds (dual TPR & FPR tables + dual parity plots) + transposed proportional confusion matrix
    r_eo = jasp_run(
        run_classical_fairness,
        df,
        {
            "protected": "Protected",
            "target": "Target",
            "predictions": "Predicted",
            "privileged": "Zebra",
            "positive": "yes",
            "metric": "eo",
            "comparisonsTable": True,
            "confusionTable": True,
            "confusionTableProportions": True,
            "confusionTableTransposed": True,
            "parityPlot": True,
        },
    )
    assert len(r_eo.table("fairness_omnibus").rows) == 2
    assert "fairness_comparisons_tpr" in r_eo.node_ids
    assert "fairness_comparisons_fpr" in r_eo.node_ids
    assert "fairness_parity_tpr" in r_eo.node_ids
    assert "fairness_parity_fpr" in r_eo.node_ids

    # Test Disparate Impact (`pp`) with 80% rule & Fairness Workflow with Decision Tree Plot
    r_wf = jasp_run(
        run_classical_fairness_workflow,
        df,
        {
            "firstquestion": "firstquestion_no",
            "workflowPlot": True,
            "evaluationChecked": True,
            "protected": "Protected",
            "target": "Target",
            "predictions": "Predicted",
            "privileged": "Zebra",
            "positive": "yes",
            "comparisonsTable": True,
            "parityPlot": True,
        },
    )
    assert "fairness_workflow_plot" in r_wf.node_ids
    assert "evaluation_parity" in r_wf.node_ids


# ---------------------------------------------------------------------------
# Layer 2: Step DAG & LocalDiskCas Caching Verification
# ---------------------------------------------------------------------------


def test_step_caching_hits_on_display_toggles(tmp_path):
    cas = LocalDiskCas(tmp_path / "cas")
    # 1. Benford's Law: changing BF10 -> BF01 hits cached `_step_digit_test`
    df = pl.DataFrame({"val": [float(100 + i * 7) for i in range(1, 200)]})
    r1 = jasp_run(
        run_benfords_law,
        df,
        {"values": "val", "bayesFactorType": "BF10", "summaryTable": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    r2 = jasp_run(
        run_benfords_law,
        df,
        {"values": "val", "bayesFactorType": "BF01", "summaryTable": True, "benfordsLawPlot": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r2.stats.hits >= 1
    assert math.isclose(r1.table("omnibus_test").rows[0]["bf"] * r2.table("omnibus_test").rows[0]["bf"], 1.0, rel_tol=1e-9)

    # 2. Planning: toggling plotPrior hits cached `_step_plan_bayesian`
    p1 = jasp_run(
        run_bayesian_planning,
        None,
        {"materiality_test": True, "materiality_rel_val": 0.05, "plotPrior": False},
        cache=cas,
        cas_threshold_ms=0,
    )
    p2 = jasp_run(
        run_bayesian_planning,
        None,
        {"materiality_test": True, "materiality_rel_val": 0.05, "plotPrior": True, "tablePrior": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert p2.stats.hits >= 1
    assert p1.table("planning_summary").rows[0]["n"] == p2.table("planning_summary").rows[0]["n"]


# ---------------------------------------------------------------------------
# Layer 3: D11 `_end` Encoded Columns, Factor-Level Ordering, & Edge Cases
# ---------------------------------------------------------------------------


def test_d11_encoded_tokens_and_factor_level_ordering(tmp_path):
    # Dataset with special characters, Unicode, integer 0/1 factor, and non-alphabetical Arrow Dictionary order
    n = 60
    rng = np.random.default_rng(55)
    grp_order = ["High Risk", "Medium Risk", "Low Risk"]
    grp_vals = [grp_order[i % 3] for i in range(n)]
    book = np.round(rng.uniform(200.0, 1500.0, size=n), 2)
    audit = book.copy()
    audit[0] = book[0] * 0.5
    audit[3] = book[3] * 0.3
    audit[7] = book[7] * 0.8

    # Construct Polars DataFrame with explicit Enum factor order (non-alphabetical!)
    df_spec = pl.DataFrame(
        {
            "ID (Ref #)": [f"R-{i}" for i in range(n)],
            "Book Value (€)": book,
            "국어 Audit Value": audit,
            "Risk Stratum": pl.Series("Risk Stratum", grp_vals, dtype=pl.Enum(grp_order)),
            "contBinom": pl.Series("contBinom", [i % 2 for i in range(n)], dtype=pl.Int64),
            "PredBinom": pl.Series("PredBinom", [(i + (1 if i % 5 == 0 else 0)) % 2 for i in range(n)], dtype=pl.Int64),
        }
    )

    ds, d2t = make_encoded_dataset(df_spec, tmp_path / "d11_v3")

    # 1. Selection with D11 tokens + NEO output_dataset + output_column
    r_sel = jasp_run(
        run_selection,
        ds,
        {
            "id": d2t["ID (Ref #)"],
            "values": d2t["Book Value (€)"],
            "n": 15,
            "units": "values",
            "sampling_method": "interval",
            "startMethod": "fixedStart",
            "start": 1,
            "tableSample": True,
            "tableDescriptives": True,
            "name_indicator": "Selected Flag",
            "export_sample": True,
        },
    )
    assert_no_leaked_tokens(r_sel.document, check_ids=True)
    out_ds = r_sel.output_dataset("audit_sample")
    assert "Book Value (€)" in out_ds.columns

    # 2. Stratified Bayesian Evaluation preserving non-alphabetical Enum order ["High Risk", "Medium Risk", "Low Risk"]
    r_ev = jasp_run(
        run_bayesian_evaluation,
        ds,
        {
            "dataType": "data",
            "id": d2t["ID (Ref #)"],
            "values": d2t["Book Value (€)"],
            "values.audit": d2t["국어 Audit Value"],
            "stratum": d2t["Risk Stratum"],
            "n_items": n,
            "n_units": float(book.sum()),
            "materiality_test": True,
            "materiality_rel_val": 0.15,
            "tableTaints": True,
            "plotScatter": True,
            "plotEstimates": True,
        },
    )
    assert_no_leaked_tokens(r_ev.document, check_ids=True)
    stratum_order_actual = [row["stratum"] for row in r_ev.table("evaluation_strata").rows]
    assert stratum_order_actual == grp_order

    # 3. Fairness Evaluation with integer 0/1 factor (`contBinom`) + non-alphabetical protected factor + D11 tokens
    r_fair = jasp_run(
        run_classical_fairness,
        ds,
        {
            "protected": d2t["Risk Stratum"],
            "target": d2t["contBinom"],
            "predictions": d2t["PredBinom"],
            "privileged": "High Risk",
            "positive": "1",
            "metric": "ap",
            "comparisonsTable": True,
            "performanceTable": True,
            "confusionTable": True,
            "parityPlot": True,
        },
    )
    assert_no_leaked_tokens(r_fair.document, check_ids=True)
    perf_order = [row["group"] for row in r_fair.table("fairness_performance").rows]
    assert perf_order == grp_order

    # 4. Benford's Law & Estimation with D11 tokens
    r_benf = jasp_run(run_benfords_law, ds, {"values": d2t["Book Value (€)"], "benfordsLawPlot": True})
    assert_no_leaked_tokens(r_benf.document, check_ids=True)
    assert r_benf.table("omnibus_test").rows[0]["test"] == "Book Value (€)"

    r_est = jasp_run(
        run_classical_estimation,
        ds,
        {
            "bookValues": d2t["Book Value (€)"],
            "auditValues": d2t["국어 Audit Value"],
            "populationSize": 500,
            "populationValue": 400000.0,
            "estimator": "regression",
            "correlationPlot": True,
        },
    )
    assert_no_leaked_tokens(r_est.document, check_ids=True)


def test_edge_cases_graceful_diagnostics():
    # Materiality >= population value -> clean diagnostic, valid document
    r_bad_plan = jasp_run(
        run_classical_planning,
        None,
        {
            "materiality_test": True,
            "materiality_type": "materiality_abs",
            "materiality_abs_val": 1000.0,
            "n_units": 500.0,
        },
    )
    assert assert_valid_document(r_bad_plan.document)
    assert any(d.level == "error" for d in r_bad_plan.document.diagnostics)

    # Number bunching on integer-only data -> clean error diagnostic
    df_int = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    r_nb_err = jasp_run(run_number_bunching, df_int, {"values": "x"})
    assert any(d.level == "error" for d in r_nb_err.document.diagnostics)

    # Duplicate IDs in selection -> clean error diagnostic
    df_dup = pl.DataFrame({"ID": ["A", "A", "B", "C"], "V": [10.0, 20.0, 30.0, 40.0]})
    r_dup = jasp_run(run_selection, df_dup, {"id": "ID", "values": "V", "n": 2})
    assert any(d.level == "error" for d in r_dup.document.diagnostics)


def test_regression_extract_digits_last_r_jfa_parity():
    """Regression: `check='last'` must strip integer trailing zeros (e.g. 7450 -> 5, 1140 -> 4)
    matching R `jfa::digit_test` instead of leaving `'0'` and dropping observations.
    """
    vals = np.array(
        [
            7450.0,          # trailing integer zero -> 5
            1140.0,          # trailing integer zero -> 4
            100.0,           # multiple trailing integer zeros -> 1
            10.0,            # -> 1
            1.0,             # single-digit integer -> 1
            3496.0,          # integer without trailing zero -> 6
            12.30,           # trailing decimal zero -> 3
            12.34,           # decimal without trailing zero -> 4
            8120.5,          # decimal -> 5
            0.1 + 0.2,       # IEEE-754 0.30000000000000004 -> 3
            1.00000000002,   # >10 decimal places -> 2
            -7450.0,         # negative integer with trailing zero -> 5
            -12.30,          # negative decimal -> 3
            0.0,             # zero -> excluded (-1)
            -0.0,            # negative zero -> excluded (-1)
            float("nan"),    # non-finite -> excluded (-1)
            float("inf"),    # non-finite -> excluded (-1)
            float("-inf"),   # non-finite -> excluded (-1)
            1e5,             # scientific notation -> 1
            2.5e5,           # scientific notation -> 5
            5e-4,            # small scientific notation -> 5
            1.23e-7,         # scientific notation -> 3
            1.23e10,         # large scientific notation -> 3
            3.44e57,         # extreme scale -> 4
        ],
        dtype=np.float64,
    )
    expected = [5, 4, 1, 1, 1, 6, 3, 4, 5, 3, 2, 5, 3, -1, -1, -1, -1, -1, 1, 5, 5, 3, 3, 4]
    digits, valid = extract_digits(vals, check="last")
    assert digits.tolist() == expected
    assert valid.tolist() == [d > 0 for d in expected]

    # Exact-string path should also handle trailing zeros and scientific-notation strings safely
    exact_d, exact_v = extract_digits(
        np.array([7450.0, -1140.0, 1.23e-7, 0.0]),
        check="last",
        exact_strings=["7450.00", "-1140", "1.23e-7", "0.00"],
    )
    assert exact_d.tolist() == [5, 4, 3, -1]
    assert exact_v.tolist() == [True, True, True, False]

    # End-to-end Benford/Uniform last-digit test retains 7450.0 (digit 5) and 1140.0 (digit 4)
    sample_vals = [
        165.8, 877.86, 7450.0, 3551.52, 1230.62, 334.9, 2535.69, 1286.36, 787.34, 409.03,
        935.29, 245.77, 340.24, 271.33, 201.12, 1423.43, 251.75, 3506.2, 169.84, 259.46,
        776.97, 8120.5, 293.03, 854.56, 1400.41, 3217.25, 1136.75, 145.17, 932.04, 279.16,
        3550.59, 3265.4, 1140.0, 3241.86, 803.59, 197.14, 904.9, 158.39, 2269.14, 3118.77,
        376.6, 894.58, 189.25, 573.24, 593.05, 532.19, 2937.52, 3320.72, 919.99, 3763.81,
        184.46, 713.9, 537.02, 467.18, 254.87, 3496.0, 1486.66, 154.75, 3341.89, 237.65,
    ]
    r = jasp_run(
        run_benfords_law,
        pl.DataFrame({"Book Value": sample_vals}),
        {
            "values": "Book Value",
            "distribution": "uniform",
            "digits": "last",
            "bayesFactorType": "BF01",
            "concentration": 2.0,
            "summaryTable": True,
            "matchTable": True,
            "match": 5,
        },
    )
    omni = r.table("omnibus_test").rows[0]
    assert omni["N"] == 60
    assert math.isclose(omni["value"], 12.9, rel_tol=1e-9)
    assert math.isclose(omni["mad"], 0.04691358024691358, rel_tol=1e-9)
    assert math.isclose(omni["bf"], 1.79837995880629, rel_tol=1e-6)
    freq_counts = [row["count"] for row in r.table("frequency_table").rows]
    assert freq_counts == [2, 7, 4, 9, 9, 10, 5, 3, 11]
    matched = r.table("matched_rows").rows
    assert len(matched) == 9
    assert any(row["row"] == 3 and row["value"] == 7450.0 for row in matched)


def test_regression_classical_stratified_poststratification_r_jfa_parity(tmp_path: Path):
    """Regression (`eval_classical_pdata_stratified_tricky_d11`): classical stratified
    evaluation must use poststratification MC emulation matching `jfa::evaluation()`
    (`.mcmc_emulate` + `.poststratification`), not quadrature over stratum precisions.
    """
    strata_levels = ["Zebra Unit", "Alpha Unit", "Mid Unit"]
    strata_data = {
        "Zebra Unit": {"n": 15, "x": 2, "t": 0.9000149298298001, "N_units": 33112.40, "N_items": 20},
        "Alpha Unit": {"n": 15, "x": 2, "t": 0.7300018265738393, "N_units": 21623.11, "N_items": 20},
        "Mid Unit": {"n": 14, "x": 3, "t": 0.7200080629230159, "N_units": 32278.99, "N_items": 20},
    }
    weights = np.array([33112.40, 21623.11, 32278.99], dtype=np.float64)

    # 1. Binomial poststratification across all three alternatives vs R `jfa::evaluation()` oracle
    ev_b_less = evaluation_stratified(
        strata_levels=strata_levels,
        strata_data=strata_data,
        strata_weights=weights,
        method="binomial",
        conf_level=0.95,
        materiality=0.15,
        alternative="less",
        prior=None,
        mcmc_seed=42,
    )
    assert math.isclose(ev_b_less["mle"], 0.054004622336727, rel_tol=1e-12)
    assert ev_b_less["lb"] == 0.0
    # Exact poststratified 95% quantile is 0.19866 (precision 0.14466); buggy quadrature was 0.17886 / 0.12486
    assert abs(ev_b_less["ub"] - 0.19866460) < 0.0025
    assert abs(ev_b_less["precision"] - 0.14465998) < 0.0025
    assert ev_b_less["ub"] > 0.19

    ev_b_2s = evaluation_stratified(
        strata_levels=strata_levels,
        strata_data=strata_data,
        strata_weights=weights,
        method="binomial",
        conf_level=0.95,
        materiality=0.15,
        alternative="two.sided",
        prior=None,
        mcmc_seed=42,
    )
    assert abs(ev_b_2s["lb"] - 0.00802718) < 0.0015
    assert abs(ev_b_2s["ub"] - 0.21872613) < 0.003
    assert math.isclose(ev_b_2s["precision"], ev_b_2s["ub"] - ev_b_2s["mle"], rel_tol=1e-12)

    ev_b_gt = evaluation_stratified(
        strata_levels=strata_levels,
        strata_data=strata_data,
        strata_weights=weights,
        method="binomial",
        conf_level=0.95,
        materiality=0.15,
        alternative="greater",
        prior=None,
        mcmc_seed=42,
    )
    assert ev_b_gt["ub"] == 1.0
    assert abs(ev_b_gt["lb"] - 0.01121724) < 0.0015
    assert math.isclose(ev_b_gt["precision"], ev_b_gt["mle"] - ev_b_gt["lb"], rel_tol=1e-12)

    # 2. Poisson poststratification vs R `jfa::evaluation()` oracle
    ev_p_less = evaluation_stratified(
        strata_levels=strata_levels,
        strata_data=strata_data,
        strata_weights=weights,
        method="poisson",
        conf_level=0.95,
        materiality=0.15,
        alternative="less",
        prior=None,
        mcmc_seed=42,
    )
    assert math.isclose(ev_p_less["mle"], 0.054004622336727, rel_tol=1e-12)
    assert abs(ev_p_less["ub"] - 0.22256074) < 0.003
    assert abs(ev_p_less["precision"] - 0.16855612) < 0.003

    # 3. Hypergeometric poststratification on integer count strata vs R `jfa::evaluation()` oracle
    hyp_data = {
        "S1": {"n": 20, "x": 1, "t": 1.0, "N_units": 500.0, "N_items": 500},
        "S2": {"n": 25, "x": 2, "t": 2.0, "N_units": 1000.0, "N_items": 1000},
        "S3": {"n": 15, "x": 1, "t": 1.0, "N_units": 300.0, "N_items": 300},
    }
    ev_h_less = evaluation_stratified(
        strata_levels=["S1", "S2", "S3"],
        strata_data=hyp_data,
        strata_weights=np.array([500.0, 1000.0, 300.0]),
        method="hypergeometric",
        conf_level=0.95,
        materiality=0.15,
        alternative="less",
        prior=None,
        mcmc_seed=42,
    )
    assert math.isclose(ev_h_less["mle"], 0.06944444444444445, rel_tol=1e-12)
    assert abs(ev_h_less["ub"] - 0.18055556) < 0.003
    assert abs(ev_h_less["precision"] - 0.11111111) < 0.003

    # 4. Edge cases: zero-taint stratum & negative net-taint stratum (must not raise on alpha <= 0)
    ev_zero = evaluation_stratified(
        strata_levels=["A", "B"],
        strata_data={
            "A": {"n": 5, "x": 0, "t": 0.0, "N_units": 500.0, "N_items": 5},
            "B": {"n": 5, "x": 1, "t": 0.2, "N_units": 500.0, "N_items": 5},
        },
        strata_weights=np.array([500.0, 500.0]),
        method="binomial",
        conf_level=0.95,
        materiality=0.10,
        alternative="two.sided",
        prior=None,
        mcmc_seed=42,
    )
    assert ev_zero["lb"] >= 0.0 and ev_zero["lb"] < 1e-6
    assert abs(ev_zero["ub"] - 0.420394) < 0.003

    ev_neg = evaluation_stratified(
        strata_levels=["A", "B"],
        strata_data={
            "A": {"n": 5, "x": 1, "t": -0.2, "N_units": 500.0, "N_items": 5},
            "B": {"n": 5, "x": 1, "t": 0.2, "N_units": 500.0, "N_items": 5},
        },
        strata_weights=np.array([500.0, 500.0]),
        method="binomial",
        conf_level=0.95,
        materiality=0.10,
        alternative="less",
        prior=None,
        mcmc_seed=42,
    )
    assert math.isclose(ev_neg["mle"], 0.0, abs_tol=1e-12)
    assert abs(ev_neg["ub"] - 0.353403) < 0.003

    # 5. Single-stratum exact analytical match (zero MC noise)
    ev_single = evaluation_stratified(
        strata_levels=["Zebra Unit"],
        strata_data={"Zebra Unit": strata_data["Zebra Unit"]},
        strata_weights=np.array([33112.40]),
        method="binomial",
        conf_level=0.95,
        materiality=0.15,
        alternative="less",
        prior=None,
    )
    ev_direct = evaluation(n=15, x=2, t=0.9000149298298001, method="binomial", conf_level=0.95, materiality=0.15)
    assert math.isclose(ev_single["ub"], ev_direct["ub"], rel_tol=1e-14)
    assert math.isclose(ev_single["precision"], ev_direct["precision"], rel_tol=1e-14)

    # 6. Non-parametric Stringer stratified fallback matches aggregated-sample evaluation
    b_a = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    a_a = np.array([80.0, 200.0, 300.0, 420.0, 500.0])
    b_b = np.array([150.0, 250.0, 350.0, 450.0, 550.0])
    a_b = np.array([150.0, 200.0, 350.0, 450.0, 550.0])
    t_a = float(np.sum((b_a - a_a) / b_a))
    t_b = float(np.sum((b_b - a_b) / b_b))
    ev_str_strat = evaluation_stratified(
        strata_levels=["A", "B"],
        strata_data={
            "A": {"n": 5, "x": 2, "t": t_a, "N_units": 1500.0, "N_items": 5, "book_values": b_a, "audit_values": a_a, "times": np.ones(5, dtype=np.int64)},
            "B": {"n": 5, "x": 1, "t": t_b, "N_units": 1750.0, "N_items": 5, "book_values": b_b, "audit_values": a_b, "times": np.ones(5, dtype=np.int64)},
        },
        strata_weights=np.array([1500.0, 1750.0]),
        method="stringer.lta",
        conf_level=0.95,
        materiality=0.15,
        alternative="less",
        prior=None,
        lta=True,
    )
    ev_str_agg = evaluation(
        n=10,
        x=3,
        t=t_a + t_b,
        method="stringer.lta",
        conf_level=0.95,
        materiality=0.15,
        lta=True,
        book_values=np.concatenate([b_a, b_b]),
        audit_values=np.concatenate([a_a, a_b]),
        times=np.ones(10, dtype=np.int64),
    )
    assert math.isclose(ev_str_strat["ub"], ev_str_agg["ub"], rel_tol=1e-14)
    assert math.isclose(ev_str_strat["precision"], ev_str_agg["precision"], rel_tol=1e-14)

    # 7. End-to-end D11 classical stratified pdata analysis with non-alphabetical strata order
    rows_id, rows_bv, rows_av, rows_tm, rows_st = [], [], [], [], []
    spec = [
        ("Zebra Unit", 20, 15, 33112.40, 0.9000149298298001),
        ("Alpha Unit", 20, 15, 21623.11, 0.7300018265738393),
        ("Mid Unit", 20, 14, 32278.99, 0.7200080629230159),
    ]
    idx_counter = 1
    for st_name, n_pop, n_samp, tot_bv, tot_taint in spec:
        bv_each = tot_bv / n_pop
        for j in range(n_pop):
            rows_id.append(f"TX-{idx_counter:02d}")
            rows_bv.append(bv_each)
            if j < n_samp:
                rows_tm.append(1)
                # Put exact stratum taint on first two audited items so x=2 and sum(taints)=tot_taint
                if j == 0:
                    rows_av.append(bv_each * (1.0 - 0.6 * tot_taint))
                elif j == 1:
                    rows_av.append(bv_each * (1.0 - 0.4 * tot_taint))
                else:
                    rows_av.append(bv_each)
            else:
                rows_tm.append(0)
                rows_av.append(None)
            rows_st.append(st_name)
            idx_counter += 1
    df_d11 = pl.DataFrame(
        {
            "Item ID (#)": rows_id,
            "Book Value ($)": rows_bv,
            "Audit Value ($)": rows_av,
            "Selected (x)": rows_tm,
            "Stratum #1": pl.Series("Stratum #1", rows_st, dtype=pl.Enum(strata_levels)),
        }
    )
    ds_d11, d2t = make_encoded_dataset(
        df_d11,
        tmp_path / "strat_classical_d11",
    )
    res_e2e = jasp_run(
        run_classical_evaluation,
        ds_d11,
        {
            "dataType": "pdata",
            "id": d2t["Item ID (#)"],
            "values": d2t["Book Value ($)"],
            "values.audit": d2t["Audit Value ($)"],
            "times": d2t["Selected (x)"],
            "stratum": d2t["Stratum #1"],
            "materiality_test": True,
            "materiality_type": "materiality_rel",
            "materiality_rel_val": 0.15,
            "conf_level": 0.95,
            "method": "binomial",
            "area": "less",
        },
        tmp_path=tmp_path / "run_strat_d11",
    )
    assert_valid_document(res_e2e.document)
    assert_no_leaked_tokens(res_e2e.document, check_ids=True)
    sum_row = res_e2e.table("evaluation_summary").rows[0]
    assert math.isclose(sum_row["mle"], 0.054004622336727, rel_tol=1e-11)
    assert abs(sum_row["ub"] - 0.19866460) < 0.0025
    assert abs(sum_row["precision"] - 0.14465998) < 0.0025
    assert [r["stratum"] for r in res_e2e.table("evaluation_strata").rows] == strata_levels


def test_regression_repeated_test_value_cor_shuffle_modes_r_jfa_parity(tmp_path: Path):
    """Regression (`bunching_last_tricky_d11`): `value_cor` must correlate integer parts with
    the shuffle-mode-specific decimal digits (`last`, `lasttwo`, `all`) matching R
    `jfa::repeated_test()` / `jfa:::.extract_digits(..., include.zero = TRUE)`.
    """
    # Exact 60-value `Bunched Fee ($)` column from `audit_tricky_d11.arrow`
    bunched_fee = np.array(
        [
            67.05, 67.6, 29.5, 14.95, 42.25, 13.69, 56.78, 33.53, 14.95, 77.38,
            42.25, 52.56, 69.38, 61.43, 52.32, 14.95, 23.27, 24.28, 61.29, 55.31,
            14.95, 48.01, 45.41, 42.25, 29.5, 29.5, 69.81, 69.68, 11.57, 64.89,
            14.95, 64.41, 64.96, 29.5, 54.71, 14.95, 29.5, 14.95, 18.07, 71.37,
            29.5, 42.25, 42.25, 63.28, 76.25, 38.94, 40.71, 14.95, 40.04, 32.62,
            67.97, 22.15, 29.5, 56.13, 25.31, 76.89, 33.22, 22.79, 42.25, 50.33,
        ],
        dtype=np.float64,
    )

    # R `jfa::repeated_test` oracle on `bunched_fee` across all three shuffle modes
    res_last = repeated_test(bunched_fee, shuffle="last", samples=100, seed=42)
    vc_last = res_last["value_cor"]
    assert vc_last["n"] == 60
    assert vc_last["df"] == 58
    assert math.isclose(vc_last["r"], 0.126801457211489, rel_tol=1e-10)
    assert math.isclose(vc_last["t"], 0.973549504746386, rel_tol=1e-10)
    assert math.isclose(vc_last["p"], 0.334323184940774, rel_tol=1e-10)

    for mode in ("lasttwo", "all"):
        res_m = repeated_test(bunched_fee, shuffle=mode, samples=100, seed=42)
        vc_m = res_m["value_cor"]
        assert math.isclose(vc_m["r"], -0.218650143642769, rel_tol=1e-10)
        assert math.isclose(vc_m["t"], -1.70648106383094, rel_tol=1e-10)
        assert math.isclose(vc_m["p"], 0.093268076426131, rel_tol=1e-10)

    # Datasets where "last", "lasttwo", and "all" produce three distinct correlations (R `jfa` oracle)
    oracle_cases = [
        (
            np.array([1.123, 2.456, 3.700, 4.005, 5.999, 6.100]),
            {"last": -0.6179143807, "lasttwo": 0.0255346592, "all": 0.1112203169},
        ),
        (
            np.array([10.0, 12.5, 14.25, 16.125, 18.005]),
            {"last": 0.1443375673, "lasttwo": 0.2559453484, "all": -0.2772880648},
        ),
        (
            np.array([-12.34, -29.50, 14.95, 42.25, -5.05, 8.70]),
            {"last": 0.4948492177, "lasttwo": 0.0555808147, "all": 0.0555808147},
        ),
        (
            np.array([0.0, 12.34, 29.50, 14.95, 0.0, 42.25]),
            {"last": -0.1145612117, "lasttwo": -0.5405822105, "all": -0.5405822105},
        ),
    ]
    for arr, exp_by_mode in oracle_cases:
        for mode, exp_r in exp_by_mode.items():
            out = repeated_test(arr, shuffle=mode, samples=100, seed=1)
            assert math.isclose(out["value_cor"]["r"], exp_r, abs_tol=1e-9), (mode, out["value_cor"]["r"], exp_r)
    # Exact zeros excluded (`x != 0`), matching `jfa::repeated_test()`
    out_z = repeated_test(np.array([0.0, 12.34, 29.50, 14.95, 0.0, 42.25]), shuffle="last", samples=100, seed=1)
    assert out_z["n"] == 4
    assert out_z["value_cor"]["df"] == 2

    # 1-decimal data: `last` formats to `.2f` -> all hundredths digits are 0 -> zero variance -> r = NaN
    one_dec = np.array([1.2, 2.5, 3.8, 4.1, 5.0])
    assert math.isnan(repeated_test(one_dec, shuffle="last", samples=100, seed=1)["value_cor"]["r"])
    for mode in ("lasttwo", "all"):
        assert math.isclose(
            repeated_test(one_dec, shuffle=mode, samples=100, seed=1)["value_cor"]["r"],
            -0.3866945956,
            abs_tol=1e-9,
        )

    # End-to-end D11 analysis matching `bunching_last_tricky_d11`
    ds_nb, d2t_nb = make_encoded_dataset(
        pl.DataFrame({"Bunched Fee ($)": bunched_fee}),
        tmp_path / "bunching_last_d11",
    )
    res_nb = jasp_run(
        run_number_bunching,
        ds_nb,
        {
            "values": d2t_nb["Bunched Fee ($)"],
            "avgFrequency": True,
            "entropy": True,
            "shuffle": "last",
            "correlationTable": True,
            "summaryTable": True,
            "noSamples": 200,
            "seed": 42,
        },
        tmp_path=tmp_path / "run_bunching_last_d11",
    )
    assert_valid_document(res_nb.document)
    assert_no_leaked_tokens(res_nb.document, check_ids=True)
    vc_row = res_nb.table("assumption_checks").rows[0]
    assert vc_row["n"] == 60
    assert vc_row["df"] == 58
    assert math.isclose(vc_row["cor"], 0.126801457211489, rel_tol=1e-10)
    assert math.isclose(vc_row["t"], 0.973549504746386, rel_tol=1e-10)
    assert math.isclose(vc_row["pvalue"], 0.334323184940774, rel_tol=1e-10)


def test_wave4_p1_audit_plot_parity_fixes():
    from jasp_audit._plots import (
        plot_audit_prior_posterior,
        plot_book_audit_scatter,
        plot_evaluation_objectives,
        plot_number_bunching_sim,
        plot_number_bunching_values,
        plot_sample_size_distributions,
        plot_sequential_bf,
    )

    # 1. Number bunching sim: Observed label dynamically placed inside plot (never clipped at left edge)
    sim_left = plot_number_bunching_sim(
        simulated=np.linspace(3.8, 4.05, 100), observed=3.41, x_label="Entropy"
    ).to_dict()
    lbl_left = sim_left["layer"][2]
    assert lbl_left["mark"]["align"] == "left" and lbl_left["mark"]["dx"] > 0
    assert lbl_left["encoding"]["x"]["scale"]["domain"][0] < 3.41
    sim_right = plot_number_bunching_sim(
        simulated=np.linspace(1.0, 2.0, 100), observed=3.5, x_label="Average frequency"
    ).to_dict()
    lbl_right = sim_right["layer"][2]
    assert lbl_right["mark"]["align"] == "right" and lbl_right["mark"]["dx"] < 0

    # 2. Number bunching histogram: y-domain headroom so tallest bar label (count=8) never clips
    hist_spec = plot_number_bunching_values(
        unique_values=np.array([14.95, 29.5, 42.25]),
        unique_counts=np.array([8, 7, 6]),
        value_label="Bunched Fee ($)",
        no_heads=2,
    ).to_dict()
    y_dom_h = hist_spec["layer"][0]["encoding"]["y"]["scale"]["domain"]
    assert y_dom_h[1] >= 10.0
    assert hist_spec["layer"][0]["encoding"]["y"]["axis"]["tickMinStep"] == 1

    # 3. Evaluation objectives: x-domain headroom for "15.00%" and full y labelLimit
    obj_spec = plot_evaluation_objectives(
        mle=0.0932, ub=0.1214, precision=0.0282, materiality=0.15, min_precision=None
    ).to_dict()
    assert obj_spec["layer"][0]["encoding"]["x"]["scale"]["domain"][1] >= 0.15 * 1.2
    assert obj_spec["layer"][0]["encoding"]["y"]["axis"]["labelLimit"] >= 200

    # 4. Book vs Audit scatter: leader lines & vertically spaced labels near origin
    bv = np.array([180.0, 240.0, 290.0, 330.0, 810.0, 1090.0, 1630.0, 15000.0])
    av = np.array([54.0, 195.0, 190.0, 240.0, 874.0, 598.0, 816.0, 15000.0])
    ids = [f"INV-{i:04d}" for i in range(1, len(bv) + 1)]
    sc_spec = plot_book_audit_scatter(
        book_values=bv, audit_values=av, item_ids=ids, show_correlation=True, show_ids=True
    ).to_dict()
    sc_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in sc_spec["layer"]]
    assert "rule" in sc_marks  # leader lines present
    lbl_layers = [
        ly for ly in sc_spec["layer"]
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "text"
        and ly["encoding"]["text"]["field"] == "item_id"
    ]
    assert len(lbl_layers) >= 1
    lys = sorted(r["ly"] for ly in lbl_layers for r in sc_spec["datasets"][ly["data"]["name"]])
    assert len(lys) == 7
    assert min(lys[i + 1] - lys[i] for i in range(len(lys) - 1)) >= 0.05 * (15000.0 - 54.0)

    # 5. Single-series Sequential BF: dedicated right-margin Jeffreys panel (zero text over curve)
    seq_spec = plot_sequential_bf(
        n_vals=list(range(0, 53)),
        bf_vals=[1.0] + [float(math.exp(-0.3 + 0.075 * i)) for i in range(1, 53)],
        bf_type="BF10",
    ).to_dict()
    assert "vconcat" in seq_spec and len(seq_spec["vconcat"]) == 2
    body = seq_spec["vconcat"][1]
    assert "hconcat" in body and len(body["hconcat"]) == 2
    main_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in body["hconcat"][0]["layer"]]
    assert "text" not in main_marks
    ev_marks = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in body["hconcat"][1]["layer"]]
    assert "text" in ev_marks

    # 6. Planning sample size distributions: x-domain headroom so "60"/"59" labels never clip
    dist_spec = plot_sample_size_distributions(["Poisson", "Binomial", "Hypergeometric"], [60, 59, 57], [0.0, 0.0, 0.0]).to_dict()
    assert dist_spec["layer"][0]["encoding"]["x"]["scale"]["domain"][1] >= 60.0 * 1.15

    # 7. Bayesian planning prior & expected posterior: full [0, 1] x-range & zero spurious red rule
    pp_spec = plot_audit_prior_posterior(
        prior={"likelihood": "poisson", "description": {"alpha": 1.0, "beta": 13.0}, "statistics": {"ub": 0.23}},
        posterior={"likelihood": "poisson", "description": {"alpha": 1.0, "beta": 60.0}, "statistics": {"ub": 0.05}},
        materiality=0.05,
        show_posterior=True,
        show_info=False,
    ).to_dict()
    assert "layer" not in pp_spec  # pure line chart without spurious red materiality rule
    assert pp_spec["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
