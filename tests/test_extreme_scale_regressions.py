"""Regression tests for extreme-scale numeric inputs in `jasp_audit`."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_audit as ja


def test_number_bunching_large_dynamic_range_no_int64_overflow(tmp_path: Path) -> None:
    """`repeated_test` must not overflow int64 when values span 1e-20 to 1e57."""
    vals = [1.23, 4.56, 7.89, 1.23, 1.7e-20, 3.44e57, 1.02e27, 18858693.53, 9.12, 2.34] * 3
    ds = jt.make_dataset(pl.DataFrame({"x": vals}), tmp_path / "exp.arrow")

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", RuntimeWarning)
        out = jt.run_analysis(
            ja.MODULE.analyses["auditClassicalNumberBunching"],
            ds,
            {"values": "x", "summaryTable": True, "entropy": True, "noSamples": 25},
        )
    rt_warns = [w for w in ws if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"
    jt.assert_valid_document(out.document)
