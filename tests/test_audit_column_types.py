"""Phase 5 Column Types & Formats tests for `jasp-audit`.

Covers:
- `Decimal128` Currency (`EUR`, `USD`) exact population book value & misstatement sums
  (verifying `Decimal('0.10') + Decimal('0.20') == 0.30` with zero IEEE-754 drift).
- Exact Benford digit extraction directly from `Decimal128` strings beyond float64 precision.
- `formatSpec` JSON emission on monetary table columns across Workflow, Selection, Evaluation
  (`display="amount"` vs `"number"`), Estimation (Classical & Bayesian), Benford, and
  Number Bunching — and absence of `formatSpec` on plain float64 datasets.
- Theme-free Vega-Lite v6 compilation with 0 errors and 0 warnings via Node `vega-lite@6`.
- D11 `_end` token safety via `assert_no_leaked_tokens(..., check_ids=True)`.
"""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_audit import MODULE


def _walk_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in nodes:
        out.append(n)
        if n.get("type") == "section":
            out.extend(_walk_nodes(n.get("children", [])))
    return out


def _doc_dict(res: jt.TestRunResult) -> dict[str, Any]:
    return json.loads(res.document.model_dump_json())


def _find_table_json(res: jt.TestRunResult, table_id: str) -> dict[str, Any]:
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if n.get("type") == "table" and n.get("id") == table_id:
            return n
    raise AssertionError(f"Table {table_id!r} not found in report (available: {res.node_ids})")


def _collect_plot_specs(res: jt.TestRunResult) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for n in _walk_nodes(_doc_dict(res).get("nodes", [])):
        if isinstance(n.get("spec"), dict):
            specs.append(n["spec"])
    return specs


def _compile_vl6_node(specs: list[dict[str, Any]]) -> None:
    if not specs:
        return
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs");
  const path = require("path");
  const { pathToFileURL } = require("url");
  const nodeMods = process.env.NODE_PATH;
  const vlEntry = path.join(nodeMods, "vega-lite/build/index.js");
  const vegaEntry = fs.existsSync(path.join(nodeMods, "vega/build/vega.module.js"))
    ? path.join(nodeMods, "vega/build/vega.module.js")
    : path.join(nodeMods, "vega/build/vega.js");
  let vl, vega;
  try { vl = await import(pathToFileURL(vlEntry).href); } catch { vl = require("vega-lite"); }
  try {
    const vm = await import(pathToFileURL(vegaEntry).href);
    vega = vm.default && vm.default.parse ? vm.default : vm;
  } catch { vega = require("vega"); }
  const specs = JSON.parse(fs.readFileSync(0, "utf8"));
  let errs = 0, warns = 0;
  for (let i = 0; i < specs.length; i++) {
    const logger = {
      level: () => 4,
      warn: (...a) => { warns++; console.error("WARN", i, ...a); },
      error: (...a) => { errs++; console.error("ERR", i, ...a); },
      info: () => {}, debug: () => {}
    };
    const c = vl.compile(specs[i], { logger });
    vega.parse(c.spec);
  }
  if (errs > 0 || warns > 0) process.exit(1);
})();
"""
    env = dict(os.environ, NODE_PATH=node_mods)
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"


def _col_format_map(table: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    return {c["key"]: c.get("formatSpec") for c in table.get("columns", [])}


def _assert_currency_fmt(fmt: dict[str, Any] | None, *, code: str, symbol: str, decimals: int = 2) -> None:
    assert fmt is not None
    assert fmt["kind"] == "currency"
    assert fmt["currencyCode"] == code
    assert fmt["currencySymbol"] == symbol
    assert fmt["decimals"] == decimals


def test_audit_workflow_and_evaluation_decimal_currency_exact_totals_and_format_spec(tmp_path: Path) -> None:
    """Decimal128 EUR columns preserve exact 0.10 + 0.20 == 0.30 totals and emit currency formatSpec."""
    # 100 items; first two have exact 0.10 and 0.20 misstatements (where float64 0.10 + 0.20 != 0.30)
    ids = [f"INV-{i + 1:03d}" for i in range(100)]
    book_dec = [Decimal("100.10"), Decimal("200.20")] + [Decimal("100.00")] * 98
    audit_dec = [Decimal("100.00"), Decimal("200.00")] + [Decimal("100.00")] * 98
    # Exact population book value: 100.10 + 200.20 + 9800.00 = 10100.30
    # Exact total misstatement diff: 0.10 + 0.20 = 0.30

    eur_fmt = {"semantic": "currency", "currency_code": "EUR", "decimals": 2}
    df = pl.DataFrame(
        {
            "Invoice ID": pl.Series("Invoice ID", ids, dtype=pl.String),
            "Book Value": pl.Series("Book Value", book_dec, dtype=pl.Decimal(38, 2)),
            "Audit Value": pl.Series("Audit Value", audit_dec, dtype=pl.Decimal(38, 2)),
        }
    )
    ds, d2t = jt.make_encoded_dataset(
        df,
        tmp_path / "audit_eur_v3",
        dataset_id="audit-eur",
        column_types={"Invoice ID": "nominal", "Book Value": "scale", "Audit Value": "scale"},
        column_data_types={"Invoice ID": "utf8"},
        column_formats={"Book Value": eur_fmt, "Audit Value": eur_fmt},
    )
    id_tok = d2t["Invoice ID"]
    book_tok = d2t["Book Value"]
    audit_tok = d2t["Audit Value"]

    # 1. Classical Workflow (procedure book distribution + selection + evaluation in monetary amount mode)
    res_wf = jt.run(
        MODULE.analyses["auditClassicalWorkflow"],
        ds,
        {
            "id": id_tok,
            "values": book_tok,
            "values.audit": audit_tok,
            "materiality_test": True,
            "materiality_type": "materiality_rel",
            "materiality_rel_val": 0.05,
            "tableBookDist": True,
            "plotBookDist": True,
            "samplingChecked": True,
            "units": "values",
            "sampling_method": "interval",
            "tableDescriptives": True,
            "tableSample": True,
            "display": "amount",
            "tableTaints": True,
            "plotObjectives": True,
            "plotScatter": True,
            "tableCorrections": True,
        },
        tmp_path=tmp_path / "run_wf",
    )
    assert res_wf.document.status == "complete"
    jt.assert_no_leaked_tokens(res_wf.document, check_ids=True)

    # Population book value distribution table: exact 10100.30 sum + EUR formatSpec
    book_tbl = _find_table_json(res_wf, "procedure_book_dist_table")
    assert book_tbl["rows"][0]["val"] == pytest.approx(10100.30, abs=1e-12)
    book_fmts = _col_format_map(book_tbl)
    for k in ("val", "absval", "mean", "sigma", "q1", "q2", "q3"):
        _assert_currency_fmt(book_fmts[k], code="EUR", symbol="€", decimals=2)
    assert book_fmts["N"] is None

    # Workflow selection tables emit EUR formatSpec on value columns
    sel_tbl = _find_table_json(res_wf, "selection_summary")
    _assert_currency_fmt(_col_format_map(sel_tbl)["value"], code="EUR", symbol="€", decimals=2)
    sample_tbl = _find_table_json(res_wf, "selection_sample_items")
    _assert_currency_fmt(_col_format_map(sample_tbl)["col_1"], code="EUR", symbol="€", decimals=2)

    # 2. Standalone Classical Evaluation on full population (`display="amount"`)
    res_eval_amt = jt.run(
        MODULE.analyses["auditClassicalEvaluation"],
        ds,
        {
            "dataType": "pdata",
            "id": id_tok,
            "values": book_tok,
            "values.audit": audit_tok,
            "materiality_test": True,
            "materiality_type": "materiality_rel",
            "materiality_rel_val": 0.05,
            "display": "amount",
            "tableTaints": True,
            "plotObjectives": True,
            "plotScatter": True,
            "plotScatterCorrelation": True,
            "tableCorrections": True,
        },
        tmp_path=tmp_path / "run_eval_amt",
    )
    assert res_eval_amt.document.status == "complete"
    jt.assert_no_leaked_tokens(res_eval_amt.document, check_ids=True)

    eval_sum = _find_table_json(res_eval_amt, "evaluation_summary")
    eval_fmts = _col_format_map(eval_sum)
    for k in ("materiality", "mle", "ub", "precision"):
        _assert_currency_fmt(eval_fmts[k], code="EUR", symbol="€", decimals=2)
    assert eval_fmts["n"] is None
    assert eval_fmts["t"] is None

    # Misstated items table: exact Decimal('0.10') + Decimal('0.20') == 0.30
    taints_tbl = _find_table_json(res_eval_amt, "evaluation_taints")
    taint_fmts = _col_format_map(taints_tbl)
    for k in ("values", "values_audit", "diff"):
        _assert_currency_fmt(taint_fmts[k], code="EUR", symbol="€", decimals=2)
    assert taint_fmts["taint"] is None
    total_row = taints_tbl["rows"][-1]
    assert total_row["id"] == "Total"
    assert repr(total_row["diff"]) == repr(0.3)

    # Corrections table emits EUR formatSpec in amount mode
    corr_tbl = _find_table_json(res_eval_amt, "conclusion_corrections")
    _assert_currency_fmt(_col_format_map(corr_tbl)["correction"], code="EUR", symbol="€", decimals=2)

    # Proportion display mode MUST NOT attach currency formatSpec to proportion columns!
    res_eval_prop = jt.run(
        MODULE.analyses["auditClassicalEvaluation"],
        ds,
        {
            "dataType": "pdata",
            "id": id_tok,
            "values": book_tok,
            "values.audit": audit_tok,
            "materiality_test": True,
            "materiality_type": "materiality_rel",
            "materiality_rel_val": 0.05,
            "display": "number",
            "plotObjectives": True,
        },
        tmp_path=tmp_path / "run_eval_prop",
    )
    assert res_eval_prop.document.status == "complete"
    eval_prop_fmts = _col_format_map(_find_table_json(res_eval_prop, "evaluation_summary"))
    for k in ("materiality", "mle", "ub", "precision"):
        assert eval_prop_fmts[k] is None

    # Compile ALL emitted plots in strict Vega-Lite v6
    specs = _collect_plot_specs(res_wf) + _collect_plot_specs(res_eval_amt) + _collect_plot_specs(res_eval_prop)
    assert len(specs) >= 4
    _compile_vl6_node(specs)


def test_audit_benford_decimal128_exact_digits_beyond_float64(tmp_path: Path) -> None:
    """Benford's Law extracts exact last/first digits from Decimal128 without float64 rounding loss."""
    # 17+ significant digits: float64 rounds 12345678901234567.89 -> 12345678901234568.0 (losing '.89'!)
    dec_vals = [
        Decimal("12345678901234567.89"),  # exact last digit = 9
        Decimal("22345678901234567.83"),  # exact last digit = 3
        Decimal("32345678901234567.87"),  # exact last digit = 7
        Decimal("42345678901234567.81"),  # exact last digit = 1
        Decimal("52345678901234567.89"),  # exact last digit = 9
        Decimal("62345678901234567.89"),  # exact last digit = 9
        Decimal("72345678901234567.83"),  # exact last digit = 3
        Decimal("82345678901234567.87"),  # exact last digit = 7
        Decimal("92345678901234567.81"),  # exact last digit = 1
        Decimal("11345678901234567.89"),  # exact last digit = 9
    ]
    df = pl.DataFrame({"Ledger Amount": pl.Series("Ledger Amount", dec_vals, dtype=pl.Decimal(38, 2))})
    ds, d2t = jt.make_encoded_dataset(
        df,
        tmp_path / "benford_usd_v3",
        dataset_id="benford-usd",
        column_types={"Ledger Amount": "scale"},
        column_formats={"Ledger Amount": {"semantic": "currency", "currency_code": "USD", "decimals": 2}},
    )
    val_tok = d2t["Ledger Amount"]

    res = jt.run(
        MODULE.analyses["auditClassicalBenfordsLaw"],
        ds,
        {
            "values": val_tok,
            "digits": "last",
            "distribution": "uniform",
            "summaryTable": True,
            "matchTable": True,
            "match": 9,
            "benfordsLawPlot": True,
        },
        tmp_path=tmp_path / "run_benford",
    )
    assert res.document.status == "complete"
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    summary = _find_table_json(res, "frequency_table")
    counts_by_digit = {int(r["digit"]): int(r["count"]) for r in summary["rows"]}
    # Exact counts from Decimal strings: four '9's, two '3's, two '7's, two '1's, zero '8's!
    assert counts_by_digit[9] == 4
    assert counts_by_digit[3] == 2
    assert counts_by_digit[7] == 2
    assert counts_by_digit[1] == 2
    assert counts_by_digit[8] == 0

    matched = _find_table_json(res, "matched_rows")
    assert len(matched["rows"]) == 4
    _assert_currency_fmt(_col_format_map(matched)["value"], code="USD", symbol="$", decimals=2)
    _compile_vl6_node(_collect_plot_specs(res))


def test_audit_estimation_and_number_bunching_currency_and_plain_numeric_parity(tmp_path: Path) -> None:
    """Estimation & Number Bunching emit currency formatSpec for Decimal EUR and None for plain float64."""
    book_dec = [Decimal(f"{100 + i * 10}.{(i * 13) % 97:02d}") for i in range(25)]
    audit_dec = [
        book_dec[i] if i % 5 != 0 else book_dec[i] - Decimal("5.00")
        for i in range(25)
    ]

    eur_fmt = {"semantic": "currency", "currency_code": "EUR", "decimals": 2}
    df_eur = pl.DataFrame(
        {
            "Book EUR": pl.Series("Book EUR", book_dec, dtype=pl.Decimal(38, 2)),
            "Audit EUR": pl.Series("Audit EUR", audit_dec, dtype=pl.Decimal(38, 2)),
        }
    )
    ds_eur, d2t = jt.make_encoded_dataset(
        df_eur,
        tmp_path / "est_eur_v3",
        dataset_id="est-eur",
        column_types={"Book EUR": "scale", "Audit EUR": "scale"},
        column_formats={"Book EUR": eur_fmt, "Audit EUR": eur_fmt},
    )
    book_tok = d2t["Book EUR"]
    audit_tok = d2t["Audit EUR"]

    res_ce = jt.run(
        MODULE.analyses["auditClassicalEstimation"],
        ds_eur,
        {
            "bookValues": book_tok,
            "auditValues": audit_tok,
            "populationSize": 500,
            "populationValue": 110000.0,
            "estimator": "regression",
            "requiredSampleSizeTable": True,
            "correlationPlot": True,
        },
        tmp_path=tmp_path / "run_ce",
    )
    assert res_ce.document.status == "complete"
    jt.assert_no_leaked_tokens(res_ce.document, check_ids=True)
    est_fmts = _col_format_map(_find_table_json(res_ce, "estimation_table"))
    for k in ("estimate", "uncertainty", "lower", "upper"):
        _assert_currency_fmt(est_fmts[k], code="EUR", symbol="€", decimals=2)
    req_fmts = _col_format_map(_find_table_json(res_ce, "required_sample_size"))
    _assert_currency_fmt(req_fmts["realUncertainty"], code="EUR", symbol="€", decimals=2)
    _assert_currency_fmt(req_fmts["uncertainty"], code="EUR", symbol="€", decimals=2)

    res_be = jt.run(
        MODULE.analyses["auditBayesianEstimation"],
        ds_eur,
        {
            "bookValues": book_tok,
            "auditValues": audit_tok,
            "populationSize": 500,
            "populationValue": 110000.0,
            "estimator": "difference",
            "correlationPlot": True,
            "priorAndPosteriorPlot": True,
        },
        tmp_path=tmp_path / "run_be",
    )
    assert res_be.document.status == "complete"
    best_fmts = _col_format_map(_find_table_json(res_be, "bayesian_estimation_table"))
    for k in ("estimate", "uncertainty", "lower", "upper"):
        _assert_currency_fmt(best_fmts[k], code="EUR", symbol="€", decimals=2)

    res_nb = jt.run(
        MODULE.analyses["auditClassicalNumberBunching"],
        ds_eur,
        {
            "values": book_tok,
            "summaryTable": True,
            "numberBunchingHistogram": True,
            "noSamples": 50,
            "seed": 1,
        },
        tmp_path=tmp_path / "run_nb",
    )
    assert res_nb.document.status == "complete"
    nb_fmts = _col_format_map(_find_table_json(res_nb, "frequency_table"))
    _assert_currency_fmt(nb_fmts["values"], code="EUR", symbol="€", decimals=2)
    assert nb_fmts["counts"] is None

    # Plain float64 dataset must emit NO formatSpec (100% existing parity)
    ds_plain = jasp.Dataset.from_polars(
        pl.DataFrame(
            {
                "book": pl.Series("book", [float(v) for v in book_dec], dtype=pl.Float64),
                "audit": pl.Series("audit", [float(v) for v in audit_dec], dtype=pl.Float64),
            }
        ),
        tmp_path / "est_plain.json",
        column_types={"book": "scale", "audit": "scale"},
    )
    res_plain = jt.run(
        MODULE.analyses["auditClassicalEstimation"],
        ds_plain,
        {
            "bookValues": "book",
            "auditValues": "audit",
            "populationSize": 500,
            "populationValue": 110000.0,
            "estimator": "regression",
        },
        tmp_path=tmp_path / "run_plain",
    )
    assert res_plain.document.status == "complete"
    plain_fmts = _col_format_map(_find_table_json(res_plain, "estimation_table"))
    assert all(v is None for v in plain_fmts.values())

    specs = _collect_plot_specs(res_ce) + _collect_plot_specs(res_be) + _collect_plot_specs(res_nb)
    assert len(specs) >= 4
    _compile_vl6_node(specs)
