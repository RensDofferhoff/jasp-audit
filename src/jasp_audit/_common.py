"""Shared helpers for NEO JASP Audit (`jasp_audit`).

Covers QML envelope unwrapping, D11 `_end` label decoding, Audit Risk Model
calculations, number/percentage/monetary formatting, and shared footnotes.
"""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
import math
from typing import Any, Iterator

import numpy as np
import polars as pl
import jasp


class _SectionCollector:
    """Ergonomic context-manager collector that populates a `SectionNode` on exit."""

    def __init__(self, parent: jasp.Report, sec_id: str, title: str) -> None:
        self._parent = parent
        self._sec_id = sec_id
        self._title = title
        self._sub = jasp.Report()

    def table(self, *args: Any, **kwargs: Any) -> Any:
        return self._sub.table(*args, **kwargs)

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        return self._sub.plot(*args, **kwargs)

    def text(self, *args: Any, **kwargs: Any) -> Any:
        return self._sub.text(*args, **kwargs)

    def callout(self, *args: Any, **kwargs: Any) -> Any:
        return self._sub.callout(*args, **kwargs)

    def diagnostic(self, *, level: Any, code: str, message: str) -> None:
        self._parent.diagnose(level=level, code=code, message=message)
        if level == "error":
            self._sub.callout(f"{self._sec_id}_{code}", message, level="error", title="Error")

    def finalize(self) -> None:
        if self._sub._nodes:
            self._parent.section(self._sec_id, self._title, list(self._sub._nodes))


@contextmanager
def audit_section(report: jasp.Report, sec_id: str, title: str) -> Iterator[_SectionCollector]:
    """Collect tables, plots, and text into a `SectionNode` on `report`."""
    collector = _SectionCollector(report, sec_id, title)
    try:
        yield collector
    finally:
        collector.finalize()


# ---------------------------------------------------------------------------
# QML envelope unwrapping & normalization helpers
# ---------------------------------------------------------------------------


def unwrap_qml(value: Any) -> Any:
    """Unwrap Classic/NEO QML `{value, types}` or `{value, optionKey}` dicts."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def coerce_single_var(value: Any) -> str:
    """Coerce a single AssignedVariablesList / DropDown value to a string."""
    v = unwrap_qml(value)
    if isinstance(v, (list, tuple)):
        v = v[0] if v else ""
    if v is None:
        return ""
    return str(v)


def coerce_var_list(value: Any) -> list[str]:
    """Coerce an AssignedVariablesList multi-variable value to a list[str]."""
    v = unwrap_qml(value)
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            s = coerce_single_var(item)
            if s:
                out.append(s)
        return out
    return [str(v)]


def coerce_prob(value: Any, *, default: float = 0.95) -> float:
    """Normalize a QML CIField or PercentField value to (0, 1) proportion."""
    v = unwrap_qml(value)
    if v is None or v == "":
        return default
    f = float(v)
    if f > 1.0:
        f = f / 100.0
    return f


def coerce_percent_or_prop(value: Any, *, default: float = 0.0) -> float:
    """Normalize a PercentField (0..100 or 0..1) into proportion [0, 1]."""
    v = unwrap_qml(value)
    if v is None or v == "":
        return default
    f = float(v)
    if f > 1.0:
        f = f / 100.0
    return f


def safe_float(val: Any) -> float | None:
    """Convert numeric scalar to clean JSON-friendly float (None for missing, preserve NaN/Inf)."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f


def safe_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return int(round(f))
    except (TypeError, ValueError):
        return None


def display_col_name(data: jasp.Dataset | None, col: str) -> str:
    """Decode D11 `_end` storage token cleanly to user-visible label."""
    if not col:
        return ""
    if data is not None and col in data.columns:
        return data.display_name(col)
    return jasp.decode(col)


def format_pval_text(p: float, eps: float = 0.001) -> str:
    if p is None or math.isnan(p):
        return "NaN"
    if p < eps:
        return f"< {eps:.3f}"
    return f"{p:.3f}"


def format_bf_value(bf10: float, bf_type: str = "BF10") -> float:
    """Convert BF10 to BF10, BF01, or logBF10."""
    if bf10 is None or math.isnan(bf10):
        return float("nan")
    if bf_type == "BF01":
        if bf10 == 0.0:
            return float("inf")
        if math.isinf(bf10):
            return 0.0
        return 1.0 / bf10
    if bf_type == "logBF10":
        if bf10 <= 0.0:
            return float("-inf")
        if math.isinf(bf10):
            return float("inf")
        return math.log(bf10)
    return float(bf10)


def bf_column_title(bf_type: str = "BF10") -> str:
    if bf_type == "BF01":
        return "BF\u2080\u2081"
    if bf_type == "logBF10":
        return "Log(BF\u2081\u2080)"
    return "BF\u2081\u2080"


def make_footnotes(messages: list[str], prefix: str = "fn") -> list[jasp.Footnote]:
    """Create a deduplicated list of jasp.Footnote nodes."""
    out: list[jasp.Footnote] = []
    for idx, msg in enumerate(messages):
        if msg:
            out.append(jasp.Footnote(id=f"{prefix}_{idx}", text=jasp.decode(msg)))
    return out


# ---------------------------------------------------------------------------
# Audit Risk Model (ARM)
# ---------------------------------------------------------------------------

ARM_DEFAULTS: dict[str, dict[str, float]] = {
    "ir": {"high": 1.0, "medium": 0.63, "low": 0.40},
    "cr": {"high": 1.0, "medium": 0.52, "low": 0.34},
    "car": {"high": 1.0, "medium": 0.50, "low": 0.25},
}


def compute_audit_risk_model(
    conf_level: float,
    ir: str = "high",
    ir_custom: float = 1.0,
    cr: str = "high",
    cr_custom: float = 1.0,
    car: str = "high",
    car_custom: float = 1.0,
) -> dict[str, Any]:
    """Compute Audit Risk Model quantities: AR = IR * CR * CAR * DR."""
    ar = max(0.0, min(1.0, 1.0 - float(conf_level)))
    ir_val = float(ir_custom) if ir == "custom" else ARM_DEFAULTS["ir"].get(ir, 1.0)
    cr_val = float(cr_custom) if cr == "custom" else ARM_DEFAULTS["cr"].get(cr, 1.0)
    car_val = float(car_custom) if car == "custom" else ARM_DEFAULTS["car"].get(car, 1.0)
    denom = ir_val * cr_val * car_val
    dr = (ar / denom) if denom > 0 else float("inf")
    return {
        "ar": ar,
        "ir": ir_val,
        "cr": cr_val,
        "car": car_val,
        "dr": dr,
        "ir_cat": ir,
        "cr_cat": cr,
        "car_cat": car,
        "table_rows": [
            {"category": "High", "ir": 1.0, "cr": 1.0, "car": 1.0},
            {"category": "Medium", "ir": 0.63, "cr": 0.52, "car": 0.50},
            {"category": "Low", "ir": 0.40, "cr": 0.34, "car": 0.25},
        ],
    }


def add_arm_section(
    report: jasp.Report,
    *,
    arm: dict[str, Any],
    explanatory_text: bool,
    section_id: str = "audit_risk_model",
) -> None:
    """Emit the Audit Risk Model section (text + formula + default settings table)."""
    with audit_section(report, section_id, "Audit Risk Model") as sec:
        ir_c, cr_c, car_c = arm["ir_cat"], arm["cr_cat"], arm["car_cat"]
        if explanatory_text:
            sec.text(
                f"{section_id}_intro",
                (
                    "The Audit Risk Model reduces the required information from the sample "
                    "based on earlier assessments of inherent risk, control risk, and analytical risk, "
                    "while maintaining the desired audit risk. "
                    f"Prior to sampling, inherent risk is {ir_c} ({arm['ir'] * 100:.2f}%), "
                    f"control risk is {cr_c} ({arm['cr'] * 100:.2f}%), and analytical risk is "
                    f"{car_c} ({arm['car'] * 100:.2f}%). To maintain an audit risk of "
                    f"{arm['ar'] * 100:.2f}%, the required sampling risk is {arm['dr'] * 100:.2f}%."
                ),
            )
        sec.text(
            f"{section_id}_formula",
            (
                f"Audit risk ({arm['ar'] * 100:.2f}%) = "
                f"Inherent risk ({ir_c} = {arm['ir'] * 100:.2f}%) \u00d7 "
                f"Control risk ({cr_c} = {arm['cr'] * 100:.2f}%) \u00d7 "
                f"Analytical risk ({car_c} = {arm['car'] * 100:.2f}%) \u00d7 "
                f"Sampling risk ({arm['dr'] * 100:.2f}%)"
            ),
        )
        if not (ir_c == "custom" and cr_c == "custom" and car_c == "custom"):
            sec.table(
                f"{section_id}_table",
                "Default Settings Audit Risk Model",
                columns=[
                    jasp.TableColumn(key="category", label="", type="string"),
                    jasp.TableColumn(key="ir", label="Inherent risk", type="number"),
                    jasp.TableColumn(key="cr", label="Control risk", type="number"),
                    jasp.TableColumn(key="car", label="Analytical risk", type="number"),
                ],
                rows=arm["table_rows"],
                footnotes=make_footnotes(
                    [
                        f"Selected levels: Inherent risk = {ir_c}, Control risk = {cr_c}, Analytical risk = {car_c}."
                    ],
                    prefix=f"{section_id}_fn",
                ),
            )


def safe_std(arr: np.ndarray) -> float:
    """Sample standard deviation (ddof=1), returning NaN if len < 2."""
    if len(arr) < 2:
        return float("nan")
    return float(np.std(arr, ddof=1))


# ---------------------------------------------------------------------------
# Exact Decimal128 & Currency ColumnMeta Helpers (Phase 5)
# ---------------------------------------------------------------------------


def currency_column_meta(data: jasp.Dataset | jasp.DatasetView | None, *cols: str) -> jasp.ColumnMeta | None:
    """Return the first `ColumnMeta` with `semantic == 'currency'` across candidate columns."""
    if data is None:
        return None
    for col in cols:
        if not col or col not in data.columns:
            continue
        try:
            meta = data.column_meta(col)
        except Exception:
            continue
        if meta.semantic == "currency":
            return meta
    return None


def currency_format_spec(data: jasp.Dataset | jasp.DatasetView | None, *cols: str) -> jasp.ColumnFormatSpec | None:
    """Return `ColumnFormatSpec` when any candidate column has `semantic == 'currency'`, else `None`."""
    meta = currency_column_meta(data, *cols)
    if meta is None:
        return None
    return jasp.ColumnFormatSpec.from_column_meta(meta)


def exact_decimal_sum(series: pl.Series, *, absolute: bool = False) -> tuple[float, str | None]:
    """Compute exact base-10 Decimal sum when `series` is `pl.Decimal` (else float64 sum).

    Returns `(float_value, exact_decimal_str_or_None)` so `Decimal('0.10') + Decimal('0.20')`
    stays exact (`0.3` / `'0.30'`) with zero IEEE-754 accumulation drift.
    """
    if isinstance(series.dtype, pl.Decimal):
        total = Decimal("0")
        for v in series.drop_nulls().to_list():
            if isinstance(v, Decimal):
                total += abs(v) if absolute else v
            elif v is not None:
                d = Decimal(str(v))
                total += abs(d) if absolute else d
        return (float(total), format(total, "f"))
    arr = series.drop_nulls().cast(pl.Float64).to_numpy()
    if len(arr) == 0:
        return (0.0, None)
    val = float(np.sum(np.abs(arr))) if absolute else float(np.sum(arr))
    return (val, None)


def exact_decimal_strings(series: pl.Series) -> list[str] | None:
    """Return exact base-10 decimal strings for a `pl.Decimal` column (for exact Benford digit extraction)."""
    if not isinstance(series.dtype, pl.Decimal):
        return None
    out: list[str] = []
    for v in series.to_list():
        if v is None:
            out.append("")
        elif isinstance(v, Decimal):
            out.append(format(v, "f"))
        else:
            out.append(str(v))
    return out


def exact_decimal_diffs(
    book_series: pl.Series,
    audit_series: pl.Series,
) -> tuple[list[float], list[bool], float, str | None] | None:
    """When either book or audit values is `pl.Decimal`, compute exact `book - audit` diffs and total."""
    if not (isinstance(book_series.dtype, pl.Decimal) or isinstance(audit_series.dtype, pl.Decimal)):
        return None
    b_list = book_series.to_list()
    a_list = audit_series.to_list()
    diffs: list[float] = []
    is_misstated: list[bool] = []
    total_diff = Decimal("0")
    for bv, av in zip(b_list, a_list):
        if bv is None or av is None:
            diffs.append(0.0)
            is_misstated.append(False)
            continue
        bd = bv if isinstance(bv, Decimal) else Decimal(str(bv))
        ad = av if isinstance(av, Decimal) else Decimal(str(av))
        d = bd - ad
        diffs.append(float(d))
        if d != 0:
            is_misstated.append(True)
            total_diff += d
        else:
            is_misstated.append(False)
    return (diffs, is_misstated, float(total_diff), format(total_diff, "f"))
