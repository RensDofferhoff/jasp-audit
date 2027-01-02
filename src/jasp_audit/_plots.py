"""Theme-free Vega-Lite v6 plot builders for NEO JASP Audit (`jasp_audit`).

Every chart follows NEO plotting invariants:
- Theme-free (no hardcoded background/font/ink colors; no `jasp_zoom`).
- `clip=True` on all curves, areas, bars, rules, and points.
- Pre-binned histograms use `bin=alt.Bin(binned=True)` + `X2`.
- Consistent axis titles and shared color scales/legends across layered charts.
- Preserves exact factor-level ordering (`sort=group_order`).
- Attaches `_row_id` + `jasp_select` on raw-observation scatter plots.
"""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from scipy import stats

import jasp_graphs as jg
import jasp_stats as js


def _axis_for_meta(meta: Any, fallback_title: str) -> tuple[str, alt.Axis | None]:
    """Return `(effective_title, alt.Axis | None)` from `ColumnMeta` without adding theme properties."""
    if meta is None:
        return fallback_title, None
    ax = jg.vl_axis_format_for_meta(meta, title=fallback_title)
    eff_title = ax.pop("title", None) or fallback_title
    return eff_title, (alt.Axis(**ax) if ax else None)


# ---------------------------------------------------------------------------
# 1. Book Values Distribution Histogram + Summary Dots
# ---------------------------------------------------------------------------


def plot_book_distribution(
    values: np.ndarray,
    *,
    mean: float,
    sd: float,
    quartiles: tuple[float, float, float],
    value_label: str = "Book value",
    value_meta: Any = None,
) -> alt.Chart:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    edges, _ = jg.histogram_bin_edges(
        vals,
        bin_width_type="manual",
        manual_bins=min(20, max(5, int(np.sqrt(len(vals))))),
        use_pretty=False,
    )
    counts, _ = np.histogram(vals, bins=edges)
    x_title, x_axis = _axis_for_meta(value_meta, value_label)
    x_axis_kw: dict[str, Any] = {"axis": x_axis} if x_axis is not None else {}
    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "count": counts.astype(np.float64).tolist(),
        }
    )
    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.75, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, **x_axis_kw),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title="Frequency"),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=",.2f"),
                alt.Tooltip("bin_end:Q", title="To", format=",.2f"),
                alt.Tooltip("count:Q", title="Frequency", format=",.0f"),
            ],
        )
    )

    markers_rows = [
        {"x": float(mean), "y": 0.0, "stat": "Mean"},
        {"x": float(mean - sd), "y": 0.0, "stat": "Mean \u00b1 SD"},
        {"x": float(mean + sd), "y": 0.0, "stat": "Mean \u00b1 SD"},
        {"x": float(quartiles[0]), "y": 0.0, "stat": "Quartile"},
        {"x": float(quartiles[1]), "y": 0.0, "stat": "Quartile"},
        {"x": float(quartiles[2]), "y": 0.0, "stat": "Quartile"},
    ]
    m_df = pl.DataFrame(markers_rows)
    stat_order = ["Mean", "Mean \u00b1 SD", "Quartile"]
    stat_colors = ["#DC2626", "#2563EB", "#F59E0B"]
    pts = (
        alt.Chart(m_df)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, **x_axis_kw),
            y=alt.Y("y:Q", title="Frequency"),
            color=alt.Color(
                "stat:N",
                title="",
                sort=stat_order,
                scale=alt.Scale(domain=stat_order, range=stat_colors),
            ),
            tooltip=[
                alt.Tooltip("stat:N", title="Statistic"),
                alt.Tooltip("x:Q", title=x_title, format=",.2f"),
            ],
        )
    )
    return (
        alt.layer(bars, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=300)
    )


# ---------------------------------------------------------------------------
# 2. Planning Sample Size Comparison Plots
# ---------------------------------------------------------------------------


def plot_sample_size_distributions(
    names: list[str],
    sample_sizes: list[int],
    expected_errors: list[float],
) -> alt.Chart:
    rows: list[dict[str, Any]] = []
    for name, n_val, k_val in zip(names, sample_sizes, expected_errors):
        k_clamped = max(0.0, min(float(n_val), float(k_val)))
        rows.append({"dist": name, "segment": "Expected errors", "start": 0.0, "end": k_clamped, "label": f"{k_clamped:.2g}"})
        rows.append({"dist": name, "segment": "Expected error-free", "start": k_clamped, "end": float(n_val), "label": str(n_val)})
    df = pl.DataFrame(rows)
    seg_order = ["Expected errors", "Expected error-free"]
    seg_colors = ["#EF4444", "#22C55E"]
    x_max = max((float(v) for v in sample_sizes if math.isfinite(float(v))), default=1.0)
    x_scale = alt.Scale(domain=[0.0, max(1.0, x_max * 1.18)], nice=True)
    bars = (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            y=alt.Y("dist:N", sort=names, title=None),
            x=alt.X("start:Q", title="Minimum sample size", scale=x_scale),
            x2=alt.X2("end:Q"),
            color=alt.Color(
                "segment:N",
                title="",
                sort=seg_order,
                scale=alt.Scale(domain=seg_order, range=seg_colors),
            ),
            tooltip=[
                alt.Tooltip("dist:N", title="Distribution"),
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("end:Q", title="Value", format=",.2f"),
            ],
        )
    )
    lbl_df = pl.DataFrame(
        {"dist": names, "n": [float(v) for v in sample_sizes], "txt": [str(v) for v in sample_sizes]}
    )
    lbls = (
        alt.Chart(lbl_df)
        .mark_text(align="left", dx=5, clip=True)
        .encode(
            y=alt.Y("dist:N", sort=names, title=None),
            x=alt.X("n:Q", title="Minimum sample size", scale=x_scale),
            text="txt:N",
        )
    )
    return (
        alt.layer(bars, lbls)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=220)
    )


def plot_sample_size_errors(error_counts: list[int], sample_sizes: list[int]) -> alt.Chart:
    labels = [str(k) for k in error_counts]
    df = pl.DataFrame(
        {
            "errors": labels,
            "n": [float(v) for v in sample_sizes],
            "txt": [f"n = {v}" for v in sample_sizes],
        }
    )
    colors = ["#22C55E", "#F59E0B", "#EA580C", "#EF4444"][: len(labels)]
    x_max = max((float(v) for v in sample_sizes if math.isfinite(float(v))), default=1.0)
    x_scale = alt.Scale(domain=[0.0, max(1.0, x_max * 1.24)], nice=True)
    bars = (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            y=alt.Y("errors:N", sort=labels, title="Expected errors"),
            x=alt.X("n:Q", title="Minimum sample size", scale=x_scale),
            color=alt.Color("errors:N", scale=alt.Scale(domain=labels, range=colors), legend=None),
            tooltip=[
                alt.Tooltip("errors:N", title="Expected errors"),
                alt.Tooltip("n:Q", title="Minimum sample size", format=",.0f"),
            ],
        )
    )
    lbls = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, clip=True)
        .encode(
            y=alt.Y("errors:N", sort=labels, title="Expected errors"),
            x=alt.X("n:Q", title="Minimum sample size", scale=x_scale),
            text="txt:N",
        )
    )
    return alt.layer(bars, lbls).properties(width=420, height=220)


# ---------------------------------------------------------------------------
# 3. Classical Presumed Error Distribution PMF
# ---------------------------------------------------------------------------


def plot_classical_error_dist(
    *,
    likelihood: str,
    n: int,
    x_expected: float,
    materiality: float,
    N_units: float = 0.0,
) -> alt.Chart:
    k_tol = int(math.floor(x_expected + 1e-12))
    lam = max(1e-6, n * materiality)
    k_max = max(k_tol + 6, int(math.ceil(lam + 4.0 * math.sqrt(lam) + 3)))
    if likelihood in ("binomial", "hypergeometric"):
        k_max = min(k_max, n)
    ks = np.arange(0, max(1, k_max) + 1, dtype=np.int64)
    if likelihood == "poisson":
        pmf = stats.poisson.pmf(ks, lam)
    elif likelihood == "binomial":
        pmf = stats.binom.pmf(ks, n, materiality)
    else:
        N_int = max(n, int(math.ceil(N_units)))
        K_M = min(N_int, max(1, int(math.ceil(N_int * materiality))))
        pmf = stats.hypergeom.pmf(ks, N_int, K_M, n)

    region = ["Tolerable (\u2264 x)" if k <= k_tol else "Intolerable (> x)" for k in ks.tolist()]
    df = pl.DataFrame({"k": ks.tolist(), "prob": pmf.tolist(), "region": region})
    reg_order = ["Tolerable (\u2264 x)", "Intolerable (> x)"]
    reg_colors = ["#EF4444", "#94A3B8"]
    return (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("k:O", title="Number of misstatements (k)"),
            y=alt.Y("prob:Q", title="Probability"),
            color=alt.Color(
                "region:N",
                title="",
                sort=reg_order,
                scale=alt.Scale(domain=reg_order, range=reg_colors),
            ),
            tooltip=[
                alt.Tooltip("k:O", title="Misstatements"),
                alt.Tooltip("prob:Q", title="Probability", format=".4f"),
                alt.Tooltip("region:N", title="Region"),
            ],
        )
        .properties(width=460, height=300)
    )


# ---------------------------------------------------------------------------
# 4. Bayesian Prior & Posterior Distribution Plot
# ---------------------------------------------------------------------------


def plot_audit_prior_posterior(
    *,
    prior: dict[str, Any],
    posterior: dict[str, Any] | None,
    materiality: float | None = None,
    conf_level: float = 0.95,
    alternative: str = "less",
    show_posterior: bool = True,
    show_info: bool = False,
) -> alt.Chart:
    likelihood = prior["likelihood"]
    p_desc = prior["description"]
    post_desc = posterior["description"] if (posterior is not None and show_posterior) else None

    # Discrete Beta-Binomial case
    if likelihood == "hypergeometric":
        N_pr = max(1, int(p_desc.get("N") or 100))
        a0, b0 = float(p_desc["alpha"]), float(p_desc["beta"])
        k_max = min(N_pr, max(15, int(math.ceil((materiality or 0.25) * N_pr * 2.5))))
        if post_desc is not None and post_desc.get("density") != "MCMC":
            N_po = max(1, int(post_desc.get("N") or N_pr))
            ub_po = posterior["statistics"]["ub"]
            if not math.isnan(ub_po):
                k_max = min(max(N_pr, N_po), max(k_max, int(math.ceil(ub_po * 1.5)) + 5))
        step = max(1, k_max // 60)
        ks = np.arange(0, k_max + 1, step, dtype=np.int64)
        rows = []
        pr_pmf = stats.betabinom.pmf(ks, N_pr, a0, b0)
        for k_v, y_v in zip(ks.tolist(), pr_pmf.tolist()):
            rows.append({"k": k_v, "prob": y_v, "dist": "Prior"})
        if post_desc is not None and post_desc.get("density") != "MCMC":
            N_po = max(1, int(post_desc.get("N") or N_pr))
            a1, b1 = float(post_desc["alpha"]), float(post_desc["beta"])
            po_pmf = stats.betabinom.pmf(ks, N_po, a1, b1)
            for k_v, y_v in zip(ks.tolist(), po_pmf.tolist()):
                rows.append({"k": k_v, "prob": y_v, "dist": "Posterior"})
        df = pl.DataFrame(rows)
        order = ["Prior", "Posterior"] if post_desc is not None else ["Prior"]
        chart = (
            alt.Chart(df)
            .mark_line(point=True, clip=True)
            .encode(
                x=alt.X("k:Q", title="Population misstatements (K)"),
                y=alt.Y("prob:Q", title="Probability"),
                color=alt.Color("dist:N", title="", sort=order),
                strokeDash=alt.StrokeDash(
                    "dist:N",
                    title="",
                    sort=order,
                    scale=alt.Scale(domain=["Prior", "Posterior"], range=[[5, 4], [1, 0]]),
                ),
                tooltip=[
                    alt.Tooltip("dist:N", title="Distribution"),
                    alt.Tooltip("k:Q", title="K"),
                    alt.Tooltip("prob:Q", title="Probability", format=".4f"),
                ],
            )
        )
        layers: list[alt.Chart] = [chart]
        if materiality is not None and materiality > 0:
            k_m = float(math.ceil(materiality * N_pr))
            rule_df = pl.DataFrame({"k_m": [k_m]})
            layers.append(
                alt.Chart(rule_df)
                .mark_rule(strokeDash=[4, 4], color="#DC2626", clip=True)
                .encode(x=alt.X("k_m:Q", title="Population misstatements (K)"))
            )
        return (
            alt.layer(*layers)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=480, height=320)
        )

    # Continuous density (Beta, Gamma, or MCMC draws): match Classic jfa [0, 1] x-range
    x_upper = 1.0
    if likelihood == "poisson":
        ub_chk = (
            posterior["statistics"].get("ub", float("nan"))
            if (posterior is not None and show_posterior)
            else prior["statistics"].get("ub", float("nan"))
        )
        if ub_chk is not None and math.isfinite(ub_chk) and ub_chk > 1.0:
            x_upper = min(5.0, ub_chk * 1.2)

    grid = np.unique(
        np.concatenate(
            [
                np.linspace(1e-5, min(0.25, x_upper), 260),
                np.linspace(1e-5, x_upper, 280),
            ]
        )
    )
    a0, b0 = float(p_desc["alpha"]), float(p_desc["beta"])
    if likelihood == "poisson":
        pr_y = stats.gamma.pdf(grid, a0, scale=1.0 / b0) if b0 > 0 else np.zeros_like(grid)
    else:
        pr_y = stats.beta.pdf(grid, a0, b0) if b0 > 0 else np.zeros_like(grid)
    pr_y = np.where(np.isfinite(pr_y), pr_y, 0.0)

    po_y: np.ndarray | None = None
    if post_desc is not None:
        if post_desc.get("density") == "MCMC" and "draws" in posterior:
            draws = np.asarray(posterior["draws"], dtype=np.float64)
            if js.safe_std(draws, ddof=0) > 1e-12:
                po_y = jg.gaussian_kde(draws, grid)
            else:
                po_y = np.zeros_like(grid)
        elif likelihood == "poisson":
            po_y = stats.gamma.pdf(grid, float(post_desc["alpha"]), scale=1.0 / float(post_desc["beta"]))
        else:
            po_y = stats.beta.pdf(grid, float(post_desc["alpha"]), float(post_desc["beta"]))
        po_y = np.where(np.isfinite(po_y), po_y, 0.0)

    # Use canonical jasp_graphs.prior_and_posterior when show_info=True with valid posterior & finite BF
    if show_info and po_y is not None and posterior is not None:
        bf10 = posterior["hypotheses"].get("bf_h1", float("nan"))
        st = posterior["statistics"]
        med = st.get("median", float("nan"))
        ci_lo = st.get("lb", 0.0)
        ci_hi = st.get("ub", float("nan"))
        if bf10 is not None and math.isfinite(bf10) and bf10 > 0 and math.isfinite(ci_hi):
            pr_m = float(np.interp(materiality, grid, pr_y)) if (materiality is not None and materiality > 0) else None
            po_m = float(np.interp(materiality, grid, po_y)) if (materiality is not None and materiality > 0) else None
            hyp_label = "less" if alternative == "less" else ("greater" if alternative == "greater" else "two-sided")
            return jg.prior_and_posterior(
                x=grid,
                prior_density=pr_y,
                posterior_density=po_y,
                bf10=bf10,
                median=med if math.isfinite(med) else None,
                ci_lower=ci_lo if math.isfinite(ci_lo) else 0.0,
                ci_upper=ci_hi,
                ci_level=conf_level,
                prior_at_zero=pr_m,
                posterior_at_zero=po_m,
                parameter_label="Population misstatement (\u03b8)",
                hypothesis=hyp_label,
                bf_type="BF10",
            )

    rows = [{"theta": float(x), "density": float(y), "dist": "Prior"} for x, y in zip(grid, pr_y)]
    order = ["Prior"]
    if po_y is not None:
        rows.extend({"theta": float(x), "density": float(y), "dist": "Posterior"} for x, y in zip(grid, po_y))
        order.append("Posterior")
    df = pl.DataFrame(rows)
    x_scale = alt.Scale(domain=[0.0, float(x_upper)], nice=(x_upper > 1.0))
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2, clip=True)
        .encode(
            x=alt.X("theta:Q", title="Population misstatement (\u03b8)", scale=x_scale),
            y=alt.Y("density:Q", title="Density"),
            color=alt.Color("dist:N", title="", sort=order),
            strokeDash=alt.StrokeDash(
                "dist:N",
                title="",
                sort=order,
                scale=alt.Scale(domain=["Prior", "Posterior"], range=[[6, 4], [1, 0]]),
            ),
            tooltip=[
                alt.Tooltip("dist:N", title="Distribution"),
                alt.Tooltip("theta:Q", title="\u03b8", format=".4f"),
                alt.Tooltip("density:Q", title="Density", format=".3f"),
            ],
        )
    )
    return lines.properties(width=480, height=320)


# ---------------------------------------------------------------------------
# 5. Prior / Posterior Predictive Distribution
# ---------------------------------------------------------------------------


def plot_predictive_dist(
    *,
    dist_obj: dict[str, Any],
    size: int,
    title_prefix: str = "Prior",
) -> alt.Chart:
    likelihood = dist_obj["likelihood"]
    desc = dist_obj["description"]
    a = float(desc["alpha"])
    b = float(desc["beta"])
    size_i = max(1, int(size))

    if likelihood == "poisson":
        # Gamma-Poisson predictive = Negative Binomial(r=a, p=b/(b+size))
        p_nb = b / (b + size_i)
        mean_k = a * size_i / max(1e-9, b)
        sd_k = math.sqrt(max(1.0, mean_k * (1.0 + size_i / max(1e-9, b))))
        k_max = min(size_i, max(10, int(math.ceil(mean_k + 4.0 * sd_k))))
        step = max(1, k_max // 50)
        ks = np.arange(0, k_max + 1, step, dtype=np.int64)
        pmf = stats.nbinom.pmf(ks, a, p_nb)
    else:
        # Beta-Binomial predictive
        mean_k = size_i * a / max(1e-9, a + b)
        k_max = min(size_i, max(10, int(math.ceil(stats.betabinom.ppf(0.995, size_i, a, b)))))
        step = max(1, k_max // 50)
        ks = np.arange(0, k_max + 1, step, dtype=np.int64)
        pmf = stats.betabinom.pmf(ks, size_i, a, b)

    df = pl.DataFrame({"k": ks.tolist(), "prob": np.where(np.isfinite(pmf), pmf, 0.0).tolist()})
    return (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("k:O", title=f"Predicted misstatements (n = {size_i})"),
            y=alt.Y("prob:Q", title=f"{title_prefix} predictive probability"),
            tooltip=[
                alt.Tooltip("k:O", title="Misstatements"),
                alt.Tooltip("prob:Q", title="Probability", format=".4f"),
            ],
        )
        .properties(width=480, height=300)
    )


# ---------------------------------------------------------------------------
# 6. Evaluation of Sampling Objectives Horizontal Bar Chart
# ---------------------------------------------------------------------------


def plot_evaluation_objectives(
    *,
    mle: float,
    ub: float,
    precision: float,
    materiality: float | None,
    min_precision: float | None,
    overall_materiality: float | None = None,
    display: str = "number",
    N_units: float = 1.0,
    value_meta: Any = None,
) -> alt.Chart:
    scale = N_units if (display == "amount" and N_units > 0) else 1.0
    is_amount = display == "amount" and N_units > 0

    items: list[tuple[str, float, str]] = []
    target_mat = overall_materiality if overall_materiality is not None else materiality
    bound_color = "#10B981" if (target_mat is not None and ub < target_mat) else "#EF4444"
    prec_color = "#10B981" if (min_precision is not None and precision <= min_precision) else "#EF4444"

    items.append(("Most likely error", mle * scale, "#0284C7"))
    items.append(("Upper bound", ub * scale, bound_color if target_mat is not None else "#0284C7"))
    if materiality is not None:
        items.append(("Performance materiality", materiality * scale, "#F59E0B"))
    if overall_materiality is not None:
        items.append(("Overall materiality", overall_materiality * scale, "#D97706"))
    if min_precision is not None:
        items.append(("Obtained precision", precision * scale, prec_color))
        items.append(("Minimum precision", min_precision * scale, "#F59E0B"))

    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    colors = [it[2] for it in items]
    txt_labels = [f"{v:,.0f}" if is_amount else f"{v * 100:.2f}%" for v in vals]

    x_title, x_axis = _axis_for_meta(value_meta if is_amount else None, "Monetary value" if is_amount else "Misstatement proportion")
    x_axis_kw: dict[str, Any] = {"axis": x_axis} if x_axis is not None else {}
    x_max = max((float(v) for v in vals if math.isfinite(float(v))), default=(1.0 if is_amount else 0.05))
    x_scale = alt.Scale(domain=[0.0, max(1e-6, x_max * 1.25)], nice=True)

    df = pl.DataFrame({"label": labels, "value": vals, "text": txt_labels})
    y_axis_lbl = alt.Axis(labelLimit=240)
    bars = (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            y=alt.Y("label:N", sort=labels[::-1], title=None, axis=y_axis_lbl),
            x=alt.X("value:Q", title=x_title, scale=x_scale, **x_axis_kw),
            color=alt.Color("label:N", scale=alt.Scale(domain=labels, range=colors), legend=None),
            tooltip=[
                alt.Tooltip("label:N", title="Quantity"),
                alt.Tooltip("text:N", title="Value"),
            ],
        )
    )
    txt = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, clip=True)
        .encode(
            y=alt.Y("label:N", sort=labels[::-1], title=None, axis=y_axis_lbl),
            x=alt.X("value:Q", title=x_title, scale=x_scale, **x_axis_kw),
            text="text:N",
        )
    )
    return alt.layer(bars, txt).properties(width=480, height=max(200, 42 * len(items)))


# ---------------------------------------------------------------------------
# 7. Estimates Interval Plot (Population + Optional Strata)
# ---------------------------------------------------------------------------


def plot_estimates(
    *,
    labels: list[str],
    estimates: list[float],
    lowers: list[float],
    uppers: list[float],
    materiality: float | None = None,
) -> alt.Chart:
    df = pl.DataFrame(
        {
            "label": labels,
            "est": [float(v) for v in estimates],
            "lo": [float(v) for v in lowers],
            "hi": [float(v) for v in uppers],
        }
    )
    whisk = (
        alt.Chart(df)
        .mark_rule(strokeWidth=2, clip=True)
        .encode(
            y=alt.Y("label:N", sort=labels, title=None),
            x=alt.X("lo:Q", title="Misstatement"),
            x2=alt.X2("hi:Q"),
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            y=alt.Y("label:N", sort=labels, title=None),
            x=alt.X("est:Q", title="Misstatement"),
            tooltip=[
                alt.Tooltip("label:N", title="Group"),
                alt.Tooltip("est:Q", title="Estimate", format=".4f"),
                alt.Tooltip("lo:Q", title="Lower", format=".4f"),
                alt.Tooltip("hi:Q", title="Upper", format=".4f"),
            ],
        )
    )
    layers: list[alt.Chart] = [whisk, pts]
    if materiality is not None and materiality > 0:
        m_df = pl.DataFrame({"m": [float(materiality)]})
        layers.append(
            alt.Chart(m_df)
            .mark_rule(strokeDash=[4, 4], color="#DC2626", clip=True)
            .encode(x=alt.X("m:Q", title="Misstatement"))
        )
    return alt.layer(*layers).properties(width=460, height=max(180, 45 * len(labels)))


# ---------------------------------------------------------------------------
# 8. Book vs. Audit Values Scatter Plot (with `_row_id` Brushing!)
# ---------------------------------------------------------------------------


def plot_book_audit_scatter(
    *,
    book_values: np.ndarray,
    audit_values: np.ndarray,
    row_ids: list[int] | None = None,
    item_ids: list[str] | None = None,
    show_correlation: bool = False,
    show_ids: bool = False,
    book_label: str = "Book value",
    audit_label: str = "Audit value",
    book_meta: Any = None,
    audit_meta: Any = None,
) -> alt.Chart:
    bv = np.asarray(book_values, dtype=np.float64)
    av = np.asarray(audit_values, dtype=np.float64)
    mask = np.isfinite(bv) & np.isfinite(av)
    bv = bv[mask]
    av = av[mask]
    bx_title, bx_axis = _axis_for_meta(book_meta, book_label)
    ay_title, ay_axis = _axis_for_meta(audit_meta, audit_label)
    bx_kw: dict[str, Any] = {"axis": bx_axis} if bx_axis is not None else {}
    ay_kw: dict[str, Any] = {"axis": ay_axis} if ay_axis is not None else {}

    status = ["Misstated" if abs(b - a) > 1e-12 else "Correct" for b, a in zip(bv.tolist(), av.tolist())]
    data_dict: dict[str, Any] = {
        "book": bv.tolist(),
        "audit": av.tolist(),
        "status": status,
    }
    if item_ids is not None:
        kept_ids = [item_ids[i] for i, ok in enumerate(mask.tolist()) if ok]
        data_dict["item_id"] = kept_ids
    has_sel = row_ids is not None and len(row_ids) == len(mask)
    if has_sel and row_ids is not None:
        data_dict["_row_id"] = [row_ids[i] for i, ok in enumerate(mask.tolist()) if ok]

    df = pl.DataFrame(data_dict)
    lo = float(min(np.min(bv), np.min(av))) if len(bv) else 0.0
    hi = float(max(np.max(bv), np.max(av))) if len(bv) else 1.0
    diag_df = pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})

    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 4], color="#64748B", clip=True)
        .encode(
            x=alt.X("x:Q", title=bx_title, **bx_kw),
            y=alt.Y("y:Q", title=ay_title, **ay_kw),
        )
    )

    st_order = ["Correct", "Misstated"]
    st_colors = ["#64748B", "#DC2626"]
    tt = [
        alt.Tooltip("book:Q", title=bx_title, format=",.2f"),
        alt.Tooltip("audit:Q", title=ay_title, format=",.2f"),
        alt.Tooltip("status:N", title="Status"),
    ]
    if "item_id" in data_dict:
        tt.insert(0, alt.Tooltip("item_id:N", title="ID"))

    if has_sel:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pts = (
            alt.Chart(df)
            .mark_circle(size=60, clip=True)
            .encode(
                x=alt.X("book:Q", title=bx_title, **bx_kw),
                y=alt.Y("audit:Q", title=ay_title, **ay_kw),
                color=alt.Color("status:N", title="", sort=st_order, scale=alt.Scale(domain=st_order, range=st_colors)),
                opacity=alt.condition(sel, alt.value(0.9), alt.value(0.25)),
                tooltip=tt,
            )
            .add_params(sel)
        )
    else:
        pts = (
            alt.Chart(df)
            .mark_circle(size=60, opacity=0.85, clip=True)
            .encode(
                x=alt.X("book:Q", title=bx_title, **bx_kw),
                y=alt.Y("audit:Q", title=ay_title, **ay_kw),
                color=alt.Color("status:N", title="", sort=st_order, scale=alt.Scale(domain=st_order, range=st_colors)),
                tooltip=tt,
            )
        )

    layers: list[alt.Chart] = [diag, pts]

    if show_correlation and len(bv) >= 2 and js.safe_std(bv, ddof=0) > 0:
        slope, intercept = np.polyfit(bv, av, 1)
        r_val = js.safe_corrcoef_pair(bv, av) if js.safe_std(av, ddof=0) > 0 else 0.0
        if not math.isfinite(r_val):
            r_val = 0.0
        reg_df = pl.DataFrame({"x": [lo, hi], "y": [float(intercept + slope * lo), float(intercept + slope * hi)]})
        layers.append(
            alt.Chart(reg_df)
            .mark_line(strokeWidth=2, color="#1D4ED8", clip=True)
            .encode(
                x=alt.X("x:Q", title=bx_title, **bx_kw),
                y=alt.Y("y:Q", title=ay_title, **ay_kw),
            )
        )
        ann_df = pl.DataFrame({"x": [lo + 0.05 * (hi - lo)], "y": [hi - 0.08 * (hi - lo)], "txt": [f"r = {r_val:.3f}"]})
        layers.append(
            alt.Chart(ann_df)
            .mark_text(align="left", fontSize=13, fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", title=bx_title, **bx_kw),
                y=alt.Y("y:Q", title=ay_title, **ay_kw),
                text="txt:N",
            )
        )

    if show_ids and "item_id" in data_dict:
        mis_df = df.filter(pl.col("status") == "Misstated")
        if mis_df.height > 0:
            span = max(1e-6, hi - lo)
            # Keep up to 10 largest misstatements so crowded origin clusters stay clean and readable
            mis_rows = mis_df.select(["book", "audit", "item_id"]).to_dicts()
            if len(mis_rows) > 10:
                mis_rows.sort(key=lambda r: -abs(float(r["book"]) - float(r["audit"])))
                mis_rows = mis_rows[:10]
            mis_rows.sort(key=lambda r: (float(r["audit"]), float(r["book"])))

            n_lbl = len(mis_rows)
            min_dy = max(0.062 * span, min(0.095 * span, (0.76 * span) / max(1, n_lbl)))
            ly_vals: list[float] = []
            for r in mis_rows:
                y0 = max(lo + 0.04 * span, float(r["audit"]))
                if ly_vals and y0 < ly_vals[-1] + min_dy:
                    y0 = ly_vals[-1] + min_dy
                ly_vals.append(y0)
            y_cap = hi - 0.05 * span
            if ly_vals and ly_vals[-1] > y_cap:
                shift = ly_vals[-1] - y_cap
                ly_vals = [max(lo + 0.03 * span, yv - shift) for yv in ly_vals]

            right_rows: list[dict[str, Any]] = []
            left_rows: list[dict[str, Any]] = []
            for r, ly in zip(mis_rows, ly_vals):
                bx = float(r["book"])
                ay = float(r["audit"])
                if bx > lo + 0.72 * span:
                    lx = max(lo + 0.16 * span, bx - 0.12 * span)
                    left_rows.append({"book": bx, "audit": ay, "lx": lx, "ly": ly, "item_id": r["item_id"]})
                else:
                    # Place label cleanly to the right of both the point and the 45-degree diagonal
                    lx = min(hi - 0.18 * span, max(bx + 0.16 * span, ly + 0.06 * span))
                    if lx <= bx + 0.04 * span:
                        lx = min(hi - 0.18 * span, bx + 0.14 * span)
                    right_rows.append({"book": bx, "audit": ay, "lx": lx, "ly": ly, "item_id": r["item_id"]})

            all_ldr = right_rows + left_rows
            if all_ldr:
                ldr_df = pl.DataFrame(all_ldr)
                layers.append(
                    alt.Chart(ldr_df)
                    .mark_rule(strokeWidth=0.9, opacity=0.65, clip=True)
                    .encode(
                        x=alt.X("book:Q", title=bx_title, **bx_kw),
                        y=alt.Y("audit:Q", title=ay_title, **ay_kw),
                        x2=alt.X2("lx:Q"),
                        y2=alt.Y2("ly:Q"),
                    )
                )
            if right_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(right_rows))
                    .mark_text(align="left", dx=3, baseline="middle", fontSize=10, clip=True)
                    .encode(
                        x=alt.X("lx:Q", title=bx_title, **bx_kw),
                        y=alt.Y("ly:Q", title=ay_title, **ay_kw),
                        text="item_id:N",
                    )
                )
            if left_rows:
                layers.append(
                    alt.Chart(pl.DataFrame(left_rows))
                    .mark_text(align="right", dx=-3, baseline="middle", fontSize=10, clip=True)
                    .encode(
                        x=alt.X("lx:Q", title=bx_title, **bx_kw),
                        y=alt.Y("ly:Q", title=ay_title, **ay_kw),
                        text="item_id:N",
                    )
                )

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=460, height=340)
    )


# ---------------------------------------------------------------------------
# 9. Sequential Bayes Factor Plot
# ---------------------------------------------------------------------------


def _format_bf_compact(val: float, is_log: bool = False) -> str:
    if not math.isfinite(val):
        return "\u221e" if val > 0 else "-\u221e"
    if is_log:
        return f"{val:.3f}"
    if val == 0.0:
        return "< 1e-300"
    if val >= 1000.0 or val < 0.001:
        return f"{val:.2e}"
    return f"{val:.3f}"


def _jeffreys_right_margin_panel(
    *,
    y_dom_lo: float,
    y_dom_hi: float,
    bf_type: str,
    height: int = 320,
    width: int = 104,
) -> tuple[list[float], alt.Chart | None]:
    """Return `(cutoff_rules_in_range, right_margin_panel)` with collision-free Jeffreys labels."""
    is_log = bf_type == "logBF10"
    top_lbl = "H\u2080" if bf_type == "BF01" else "H\u2081"
    bot_lbl = "H\u2081" if bf_type == "BF01" else "H\u2080"

    def to_y(bf_pos: float) -> float:
        return math.log(bf_pos) if is_log else bf_pos

    def to_px(yv: float) -> float:
        if is_log:
            span = max(1e-9, y_dom_hi - y_dom_lo)
            return float(height) * (y_dom_hi - yv) / span
        lo_l = math.log10(max(1e-300, y_dom_lo))
        hi_l = math.log10(max(1e-300, y_dom_hi))
        span = max(1e-9, hi_l - lo_l)
        return float(height) * (hi_l - math.log10(max(1e-300, yv))) / span

    cutoffs_raw = [1.0 / 100.0, 1.0 / 30.0, 1.0 / 10.0, 1.0 / 3.0, 3.0, 10.0, 30.0, 100.0]
    cut_in = [to_y(c) for c in cutoffs_raw if y_dom_lo < to_y(c) < y_dom_hi]

    # Ordered bands (priority order: Extreme & Anecdotal first, then intermediate)
    bands = [
        (100.0, 1e300, f"Extreme ({top_lbl})", 0),
        (1e-300, 1.0 / 100.0, f"Extreme ({bot_lbl})", 0),
        (1.0, 3.0, f"Anecdotal ({top_lbl})", 1),
        (1.0 / 3.0, 1.0, f"Anecdotal ({bot_lbl})", 1),
        (3.0, 10.0, f"Moderate ({top_lbl})", 2),
        (1.0 / 10.0, 1.0 / 3.0, f"Moderate ({bot_lbl})", 2),
        (10.0, 30.0, f"Strong ({top_lbl})", 3),
        (1.0 / 30.0, 1.0 / 10.0, f"Strong ({bot_lbl})", 3),
        (30.0, 100.0, f"Very strong ({top_lbl})", 4),
        (1.0 / 100.0, 1.0 / 30.0, f"Very strong ({bot_lbl})", 4),
    ]
    candidates: list[tuple[int, float, float, str]] = []
    for b_lo, b_hi, txt, prio in bands:
        ylo = max(to_y(b_lo) if b_lo > 1e-200 else y_dom_lo, y_dom_lo)
        yhi = min(to_y(b_hi) if b_hi < 1e200 else y_dom_hi, y_dom_hi)
        if yhi <= ylo:
            continue
        px_hi = to_px(yhi)
        px_lo = to_px(ylo)
        band_px = abs(px_lo - px_hi)
        if band_px < 12.0:
            continue
        y_mid = 0.5 * (ylo + yhi) if is_log else math.sqrt(ylo * yhi)
        px_mid = to_px(y_mid)
        candidates.append((prio, px_mid, y_mid, txt))

    candidates.sort(key=lambda item: (item[0], item[1]))
    accepted_px: list[float] = []
    label_rows: list[dict[str, Any]] = []
    min_gap_px = 14.0
    for _, px_mid, y_mid, txt in candidates:
        if all(abs(px_mid - p) >= min_gap_px for p in accepted_px):
            accepted_px.append(px_mid)
            label_rows.append({"y": float(y_mid), "evidence": txt})

    if not label_rows:
        return cut_in, None

    y_scale = (
        alt.Scale(type="linear", domain=[y_dom_lo, y_dom_hi], nice=False)
        if is_log
        else alt.Scale(type="log", domain=[y_dom_lo, y_dom_hi], nice=False)
    )
    lbl_df = pl.DataFrame(label_rows)
    ev_layers: list[alt.Chart] = []
    ref_val = 0.0 if is_log else 1.0
    if y_dom_lo <= ref_val <= y_dom_hi:
        ev_layers.append(
            alt.Chart(pl.DataFrame({"y": [ref_val]}))
            .mark_rule(opacity=0.45, strokeWidth=1.0, clip=True)
            .encode(y=alt.Y("y:Q", axis=None, scale=y_scale))
        )
    if cut_in:
        ev_layers.append(
            alt.Chart(pl.DataFrame({"y": cut_in}))
            .mark_rule(strokeDash=[3, 3], opacity=0.25, strokeWidth=0.9, clip=True)
            .encode(y=alt.Y("y:Q", axis=None, scale=y_scale))
        )
    ev_layers.append(
        alt.Chart(lbl_df)
        .mark_text(align="left", baseline="middle", fontSize=9.5, opacity=0.78, clip=True)
        .encode(
            x=alt.value(4),
            y=alt.Y("y:Q", axis=None, scale=y_scale),
            text="evidence:N",
        )
    )
    panel = alt.layer(*ev_layers).properties(width=width, height=height)
    return cut_in, panel


def plot_sequential_bf(
    *,
    n_vals: np.ndarray | list[int],
    bf_vals: np.ndarray | list[float],
    bf_type: str = "BF10",
    extra_series: dict[str, list[float]] | None = None,
) -> alt.Chart:
    ns = np.asarray(n_vals, dtype=np.int64)
    bfs = np.asarray(bf_vals, dtype=np.float64)
    is_log = bf_type == "logBF10"
    ref_val = 0.0 if is_log else 1.0
    y_title = "Log(BF\u2081\u2080)" if is_log else ("BF\u2080\u2081" if bf_type == "BF01" else "BF\u2081\u2080")

    if not extra_series:
        # Single-series sequential BF chart with summary pizza header + collision-free right-margin Jeffreys panel
        valid = np.isfinite(bfs) & (bfs > 0)
        ns_v = ns[valid]
        bf_raw_v = bfs[valid]
        if ns_v.size < 1:
            ns_v = np.array([0], dtype=np.int64)
            bf_raw_v = np.array([1.0], dtype=np.float64)
        y_vals = [
            (1.0 / float(b)) if bf_type == "BF01" else (math.log(float(b)) if is_log else float(b))
            for b in bf_raw_v.tolist()
        ]
        df_s = pl.DataFrame({"n": ns_v.tolist(), "bf": y_vals})

        if is_log:
            lo_raw = min(min(y_vals), ref_val)
            hi_raw = max(max(y_vals), ref_val)
            pad = max(0.5, 0.08 * (hi_raw - lo_raw))
            y_dom_lo, y_dom_hi = lo_raw - pad, hi_raw + pad
            y_scale = alt.Scale(type="linear", domain=[y_dom_lo, y_dom_hi], nice=False)
        else:
            pos_y = [v for v in y_vals if v > 0] + [1.0]
            lo_exp = math.floor(math.log10(min(pos_y)))
            hi_exp = math.ceil(math.log10(max(pos_y)))
            if hi_exp <= lo_exp:
                hi_exp = lo_exp + 1
            y_dom_lo = 10.0**lo_exp
            y_dom_hi = 10.0**hi_exp
            y_scale = alt.Scale(type="log", domain=[y_dom_lo, y_dom_hi], nice=False)

        cut_in, ev_panel = _jeffreys_right_margin_panel(
            y_dom_lo=y_dom_lo,
            y_dom_hi=y_dom_hi,
            bf_type=bf_type,
            height=320,
            width=112,
        )

        main_layers: list[alt.Chart] = []
        if cut_in:
            main_layers.append(
                alt.Chart(pl.DataFrame({"y": cut_in}))
                .mark_rule(strokeDash=[3, 3], opacity=0.28, strokeWidth=1.0, clip=True)
                .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
            )
        main_layers.append(
            alt.Chart(pl.DataFrame({"y": [ref_val]}))
            .mark_rule(opacity=0.65, strokeWidth=1.2, clip=True)
            .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
        )
        main_layers.append(
            alt.Chart(df_s)
            .mark_line(point=(ns_v.size <= 80), strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("n:Q", title="n"),
                y=alt.Y("bf:Q", title=y_title, scale=y_scale),
                tooltip=[
                    alt.Tooltip("n:Q", title="n"),
                    alt.Tooltip("bf:Q", title=y_title, format=".3g"),
                ],
            )
        )
        main_chart = alt.layer(*main_layers).properties(width=420, height=320)
        body = alt.hconcat(main_chart, ev_panel, spacing=4) if ev_panel is not None else main_chart

        final_n = int(ns_v[-1])
        final_bf10 = float(bf_raw_v[-1])
        final_disp = y_vals[-1]
        ev_str = jg.jeffreys_evidence_label(final_bf10, hypothesis="two-sided")
        summary_lines = [
            f"Final (n = {final_n}): {y_title} = {_format_bf_compact(final_disp, is_log)}",
            ev_str,
        ]
        txt_df = pl.DataFrame([{"line": line, "row": idx} for idx, line in enumerate(summary_lines)])
        summary = (
            alt.Chart(txt_df)
            .mark_text(align="left", baseline="middle", fontSize=11)
            .encode(x=alt.value(6), y=alt.Y("row:O", axis=None), text="line:N")
            .properties(width=300, height=64)
        )
        pizza = jg.bf_pizza(final_bf10, hypothesis="two-sided", size=76)
        header = alt.hconcat(summary, pizza, spacing=12).resolve_scale(color="independent")
        return alt.vconcat(header, body, spacing=6).resolve_scale(color="independent")

    # Multi-series sequential BF chart (e.g. Benford prior concentration comparison)
    rows: list[dict[str, Any]] = []
    series_map = {"User prior": bfs.tolist()}
    if extra_series:
        series_map.update(extra_series)
    order = list(series_map.keys())
    all_y: list[float] = []
    for label, arr in series_map.items():
        for n_i, b_i in zip(ns.tolist(), arr):
            if b_i is not None and math.isfinite(b_i) and b_i > 0:
                val = (1.0 / b_i) if bf_type == "BF01" else (math.log(b_i) if is_log else b_i)
                if math.isfinite(val):
                    rows.append({"n": n_i, "bf": val, "series": label})
                    all_y.append(val)
    if not rows:
        rows = [{"n": 0, "bf": ref_val, "series": "User prior"}]
        all_y = [ref_val]

    df = pl.DataFrame(rows)

    if is_log:
        lo_raw = min(min(all_y), ref_val)
        hi_raw = max(max(all_y), ref_val)
        pad = max(0.5, 0.08 * (hi_raw - lo_raw))
        y_dom_lo, y_dom_hi = lo_raw - pad, hi_raw + pad
        y_scale = alt.Scale(type="linear", domain=[y_dom_lo, y_dom_hi], nice=False)
    else:
        pos_y = [v for v in all_y if v > 0] + [1.0]
        lo_exp = math.floor(math.log10(min(pos_y)))
        hi_exp = math.ceil(math.log10(max(pos_y)))
        if hi_exp <= lo_exp:
            hi_exp = lo_exp + 1
        y_dom_lo = 10.0**lo_exp
        y_dom_hi = 10.0**hi_exp
        y_scale = alt.Scale(type="log", domain=[y_dom_lo, y_dom_hi], nice=False)

    palette = ["#0F172A", "#64748B", "#D97706", "#2563EB", "#059669", "#9333EA"]
    dashes = [[1, 0], [2, 2], [6, 4], [8, 3, 2, 3], [4, 2], [10, 4]]
    color_range = [palette[i % len(palette)] for i in range(len(order))]
    dash_range = [dashes[i % len(dashes)] for i in range(len(order))]

    cut_in, ev_panel = _jeffreys_right_margin_panel(
        y_dom_lo=y_dom_lo,
        y_dom_hi=y_dom_hi,
        bf_type=bf_type,
        height=320,
        width=104,
    )

    main_layers: list[alt.Chart] = []
    if cut_in:
        main_layers.append(
            alt.Chart(pl.DataFrame({"y": cut_in}))
            .mark_rule(strokeDash=[3, 3], opacity=0.28, strokeWidth=1.0, clip=True)
            .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
        )
    main_layers.append(
        alt.Chart(pl.DataFrame({"y": [ref_val]}))
        .mark_rule(opacity=0.65, strokeWidth=1.2, clip=True)
        .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
    )
    main_layers.append(
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("n:Q", title="Sample size (n)"),
            y=alt.Y("bf:Q", title=y_title, scale=y_scale),
            color=alt.Color(
                "series:N",
                title="Prior",
                sort=order,
                scale=alt.Scale(domain=order, range=color_range),
                legend=alt.Legend(title="Prior", labelLimit=0),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                title="Prior",
                sort=order,
                scale=alt.Scale(domain=order, range=dash_range),
                legend=alt.Legend(title="Prior", labelLimit=0),
            ),
            tooltip=[
                alt.Tooltip("series:N", title="Prior"),
                alt.Tooltip("n:Q", title="n"),
                alt.Tooltip("bf:Q", title=y_title, format=".3g"),
            ],
        )
    )
    main_chart = (
        alt.layer(*main_layers)
        .resolve_scale(color="shared", strokeDash="shared")
        .resolve_legend(color="shared", strokeDash="shared")
        .properties(width=430, height=320)
    )
    if ev_panel is not None:
        return alt.hconcat(main_chart, ev_panel, spacing=4)
    return main_chart


# ---------------------------------------------------------------------------
# 10. Bayesian True Value Estimation Prior & Posterior Plot
# ---------------------------------------------------------------------------


def plot_estimation_prior_posterior(est_result: dict[str, Any], *, value_meta: Any = None) -> alt.Chart:
    post = est_result["posterior"]
    pr = est_result["prior"]
    has_prior = pr["mu"] is not None and pr["sigma"] is not None and pr["nu"] > 0 and pr["sigma"] > 0
    x_title, x_axis = _axis_for_meta(value_meta, "True population value")
    x_kw: dict[str, Any] = {"axis": x_axis} if x_axis is not None else {}

    lo = float(stats.t.ppf(0.0005, df=post["nu"], loc=post["mu"], scale=post["sigma"]))
    hi = float(stats.t.ppf(0.9995, df=post["nu"], loc=post["mu"], scale=post["sigma"]))
    if has_prior:
        lo = min(lo, float(stats.t.ppf(0.0005, df=pr["nu"], loc=pr["mu"], scale=pr["sigma"])))
        hi = max(hi, float(stats.t.ppf(0.9995, df=pr["nu"], loc=pr["mu"], scale=pr["sigma"])))

    grid = np.linspace(lo, hi, 300)
    po_y = stats.t.pdf(grid, df=post["nu"], loc=post["mu"], scale=post["sigma"])
    rows = [{"x": float(xv), "y": float(yv), "type": "Posterior"} for xv, yv in zip(grid, po_y)]
    order = ["Posterior"]
    if has_prior:
        pr_y = stats.t.pdf(grid, df=pr["nu"], loc=pr["mu"], scale=pr["sigma"])
        rows.extend({"x": float(xv), "y": float(yv), "type": "Prior"} for xv, yv in zip(grid, pr_y))
        order.append("Prior")

    df = pl.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, **x_kw),
            y=alt.Y("y:Q", title="Density"),
            color=alt.Color("type:N", title="", sort=order),
            strokeDash=alt.StrokeDash(
                "type:N",
                title="",
                sort=order,
                scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
            ),
            tooltip=[
                alt.Tooltip("type:N", title="Distribution"),
                alt.Tooltip("x:Q", title="Value", format=",.2f"),
                alt.Tooltip("y:Q", title="Density", format=".4g"),
            ],
        )
        .properties(width=480, height=320)
    )


# ---------------------------------------------------------------------------
# 11. Benford's Law Plots (Observed vs Expected & Robustness)
# ---------------------------------------------------------------------------


def plot_benford_observed_expected(
    *,
    digits: list[int],
    obs_props: list[float],
    exp_props: list[float],
    lb: list[float] | None = None,
    ub: list[float] | None = None,
    deviation: list[bool] | None = None,
    reference_label: str = "Benford's law",
    digit_label: str = "Leading digit",
) -> alt.Chart:
    d_strs = [str(d) for d in digits]
    has_dev = deviation is not None and len(deviation) == len(digits) and any(bool(v) for v in deviation)
    bar_cats = (
        ["Deviation" if bool(v) else "Expected" for v in deviation]
        if (has_dev and deviation is not None)
        else ["Expected"] * len(d_strs)
    )
    cat_order = ["Expected", "Deviation", "Observed"] if has_dev else ["Expected", "Observed"]
    cat_colors = ["#94A3B8", "#DC2626", "#2563EB"] if has_dev else ["#94A3B8", "#2563EB"]
    col_enc = alt.Color(
        "category:N",
        title="Series",
        sort=cat_order,
        scale=alt.Scale(domain=cat_order, range=cat_colors),
        legend=alt.Legend(title="Series"),
    )

    df_bars = pl.DataFrame(
        {
            "digit": d_strs,
            "observed": [float(v) for v in obs_props],
            "expected": [float(v) for v in exp_props],
            "category": bar_cats,
        }
    )
    df_obs = pl.DataFrame(
        {
            "digit": d_strs,
            "observed": [float(v) for v in obs_props],
            "expected": [float(v) for v in exp_props],
            "category": ["Observed"] * len(d_strs),
        }
    )

    bars = (
        alt.Chart(df_bars)
        .mark_bar(opacity=0.65, clip=True)
        .encode(
            x=alt.X("digit:O", sort=d_strs, title=digit_label),
            y=alt.Y("expected:Q", title="Relative frequency"),
            color=col_enc,
            tooltip=[
                alt.Tooltip("digit:O", title=digit_label),
                alt.Tooltip("expected:Q", title=reference_label, format=".4f"),
                alt.Tooltip("observed:Q", title="Observed", format=".4f"),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]

    if lb is not None and ub is not None and len(lb) == len(digits) and len(ub) == len(digits):
        ci_rows = [
            {"digit": ds, "lb": float(lo), "ub": float(hi)}
            for ds, lo, hi in zip(d_strs, lb, ub)
            if math.isfinite(lo) and math.isfinite(hi)
        ]
        if ci_rows:
            ci_df = pl.DataFrame(ci_rows)
            layers.append(
                alt.Chart(ci_df)
                .mark_rule(strokeWidth=1.4, color="#1E293B", clip=True)
                .encode(
                    x=alt.X("digit:O", sort=d_strs, title=digit_label),
                    y=alt.Y("lb:Q", title="Relative frequency"),
                    y2=alt.Y2("ub:Q"),
                )
            )
            cap_rows = []
            for r in ci_rows:
                cap_rows.append({"digit": r["digit"], "y": r["lb"]})
                cap_rows.append({"digit": r["digit"], "y": r["ub"]})
            cap_df = pl.DataFrame(cap_rows)
            layers.append(
                alt.Chart(cap_df)
                .mark_tick(
                    orient="horizontal",
                    thickness=1.4,
                    size=10 if len(digits) <= 15 else 4,
                    color="#1E293B",
                    clip=True,
                )
                .encode(
                    x=alt.X("digit:O", sort=d_strs, title=digit_label),
                    y=alt.Y("y:Q", title="Relative frequency"),
                )
            )

    obs_line = (
        alt.Chart(df_obs)
        .mark_line(strokeWidth=2, clip=True)
        .encode(
            x=alt.X("digit:O", sort=d_strs, title=digit_label),
            y=alt.Y("observed:Q", title="Relative frequency"),
            color=col_enc,
        )
    )
    obs_pts = (
        alt.Chart(df_obs)
        .mark_point(filled=True, size=60 if len(digits) <= 15 else 25, clip=True)
        .encode(
            x=alt.X("digit:O", sort=d_strs, title=digit_label),
            y=alt.Y("observed:Q", title="Relative frequency"),
            color=col_enc,
            tooltip=[
                alt.Tooltip("digit:O", title=digit_label),
                alt.Tooltip("observed:Q", title="Observed", format=".4f"),
                alt.Tooltip("expected:Q", title=reference_label, format=".4f"),
            ],
        )
    )
    layers.extend([obs_line, obs_pts])

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=540 if len(digits) > 15 else 460, height=320)
    )


def plot_bf_robustness_concentration(
    *,
    concentrations: list[float],
    bf10_vals: list[float],
    user_concentration: float,
    bf_type: str = "BF10",
) -> alt.Chart:
    is_log = bf_type == "logBF10"
    y_title = "Log(BF\u2081\u2080)" if is_log else ("BF\u2080\u2081" if bf_type == "BF01" else "BF\u2081\u2080")
    rows: list[dict[str, float]] = []
    for c, b in zip(concentrations, bf10_vals):
        if c is not None and b is not None and math.isfinite(c) and math.isfinite(b) and b > 0:
            y_v = (1.0 / b) if bf_type == "BF01" else (math.log(b) if is_log else b)
            if math.isfinite(y_v) and (is_log or y_v > 0):
                rows.append({"concentration": float(c), "bf": float(y_v)})
    ref_val = 0.0 if is_log else 1.0
    if not rows:
        rows = [{"concentration": float(user_concentration), "bf": ref_val}]
    rows.sort(key=lambda r: r["concentration"])

    df = pl.DataFrame(rows)
    c_min = rows[0]["concentration"]
    c_max = rows[-1]["concentration"]
    if c_max <= c_min:
        c_min, c_max = c_min - 1.0, c_max + 1.0
    c_pad = max(1.0, 0.015 * (c_max - c_min))
    x_scale = alt.Scale(domain=[max(0.0, c_min - c_pad), c_max + c_pad], zero=False, nice=False)

    ys = [r["bf"] for r in rows]
    y_min_data, y_max_data = min(ys), max(ys)
    if is_log:
        show_ref = (y_min_data - 2.0 <= 0.0 <= y_max_data + 2.0)
        y_scale = alt.Scale(type="linear")
    else:
        show_ref = (y_min_data <= 100.0 and y_max_data >= 0.01)
        if show_ref:
            y_scale = alt.Scale(type="log")
        else:
            lo_exp = math.floor(math.log10(max(1e-300, y_min_data)))
            hi_exp = math.ceil(math.log10(max(1e-300, y_max_data)))
            if hi_exp <= lo_exp:
                hi_exp = lo_exp + 1
            y_scale = alt.Scale(type="log", domain=[10.0**lo_exp, 10.0**hi_exp], nice=False)

    # Key reference markers (placed in legend — zero floating text colliding with curve)
    max_row = max(rows, key=lambda r: r["bf"])
    user_row = min(rows, key=lambda r: abs(r["concentration"] - float(user_concentration)))
    marker_specs: list[tuple[str, float, float, str, str]] = [
        (
            f"Max {y_title} (\u03b1 = {max_row['concentration']:g}): {_format_bf_compact(max_row['bf'], is_log)}",
            max_row["concentration"],
            max_row["bf"],
            "#DC2626",
            "circle",
        ),
        (
            f"User prior (\u03b1 = {float(user_concentration):g}): {_format_bf_compact(user_row['bf'], is_log)}",
            float(user_concentration),
            user_row["bf"],
            "#2563EB",
            "diamond",
        ),
    ]
    for anchor_c, anchor_name, col, shp in (
        (1.0, "Uniform (\u03b1 = 1)", "#0F172A", "square"),
        (10.0, "Concentrated (\u03b1 = 10)", "#059669", "triangle-up"),
        (50.0, "Ultraconcentrated (\u03b1 = 50)", "#D97706", "triangle-down"),
    ):
        if c_min - 1e-9 <= anchor_c <= c_max + 1e-9:
            a_row = min(rows, key=lambda r: abs(r["concentration"] - anchor_c))
            if abs(a_row["concentration"] - anchor_c) <= 1.0:
                marker_specs.append(
                    (
                        f"{anchor_name}: {_format_bf_compact(a_row['bf'], is_log)}",
                        a_row["concentration"],
                        a_row["bf"],
                        col,
                        shp,
                    )
                )

    m_labels = [m[0] for m in marker_specs]
    m_colors = [m[3] for m in marker_specs]
    m_shapes = [m[4] for m in marker_specs]
    # Draw User prior and Max BF on top of anchor markers while preserving legend order
    draw_specs = marker_specs[2:] + [marker_specs[1], marker_specs[0]]
    m_df = pl.DataFrame(
        {
            "label": [m[0] for m in draw_specs],
            "concentration": [m[1] for m in draw_specs],
            "bf": [m[2] for m in draw_specs],
        }
    )

    curve = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, color="#0F172A", clip=True)
        .encode(
            x=alt.X("concentration:Q", title="Dirichlet concentration (\u03b1)", scale=x_scale),
            y=alt.Y("bf:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("concentration:Q", title="\u03b1", format=".2f"),
                alt.Tooltip("bf:Q", title=y_title, format=".3g"),
            ],
        )
    )
    pts = (
        alt.Chart(m_df)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x=alt.X("concentration:Q", title="Dirichlet concentration (\u03b1)", scale=x_scale),
            y=alt.Y("bf:Q", title=y_title, scale=y_scale),
            color=alt.Color(
                "label:N",
                title="Prior",
                sort=m_labels,
                scale=alt.Scale(domain=m_labels, range=m_colors),
                legend=alt.Legend(title="Prior", labelLimit=0),
            ),
            shape=alt.Shape(
                "label:N",
                title="Prior",
                sort=m_labels,
                scale=alt.Scale(domain=m_labels, range=m_shapes),
                legend=alt.Legend(title="Prior", labelLimit=0),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Prior"),
                alt.Tooltip("concentration:Q", title="\u03b1", format=".2f"),
                alt.Tooltip("bf:Q", title=y_title, format=".3g"),
            ],
        )
    )

    layers: list[alt.Chart] = []
    if show_ref:
        layers.append(
            alt.Chart(pl.DataFrame({"y": [ref_val]}))
            .mark_rule(strokeDash=[4, 4], color="#64748B", clip=True)
            .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
        )
    layers.extend([curve, pts])
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared", shape="shared")
        .resolve_legend(color="shared", shape="shared")
        .properties(width=460, height=320)
    )


# ---------------------------------------------------------------------------
# 12. Repeated Values / Number Bunching Plots
# ---------------------------------------------------------------------------


def plot_number_bunching_sim(
    *,
    simulated: np.ndarray,
    observed: float,
    x_label: str = "Average frequency",
) -> alt.Chart:
    sim = np.asarray(simulated, dtype=np.float64)
    sim = sim[np.isfinite(sim)]
    if len(sim) == 0 or float(np.max(sim) - np.min(sim)) <= 1e-12:
        df = pl.DataFrame({"bin_start": [observed - 0.5], "bin_end": [observed + 0.5], "count": [float(len(sim))]})
    else:
        edges, _ = jg.histogram_bin_edges(
            sim,
            bin_width_type="manual",
            manual_bins=min(25, max(8, int(np.sqrt(len(sim))))),
            use_pretty=False,
        )
        counts, _ = np.histogram(sim, bins=edges)
        df = pl.DataFrame(
            {
                "bin_start": edges[:-1].tolist(),
                "bin_end": edges[1:].tolist(),
                "count": counts.astype(np.float64).tolist(),
            }
        )

    obs_f = float(observed)
    x_lo_raw = min(obs_f, float(df["bin_start"].min())) if df.height > 0 else obs_f - 0.5
    x_hi_raw = max(obs_f, float(df["bin_end"].max())) if df.height > 0 else obs_f + 0.5
    x_span = max(1e-6, x_hi_raw - x_lo_raw)
    x_scale = alt.Scale(domain=[x_lo_raw - 0.04 * x_span, x_hi_raw + 0.04 * x_span], zero=False, nice=False)

    max_y = float(df["count"].max()) if df.height > 0 else 1.0
    y_top = max(1.0, max_y * 1.15)
    y_scale = alt.Scale(domain=[0.0, y_top], nice=True)

    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.75, color="#94A3B8", clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_label, scale=x_scale),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title="Simulated frequency", scale=y_scale),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=".4f"),
                alt.Tooltip("bin_end:Q", title="To", format=".4f"),
                alt.Tooltip("count:Q", title="Count", format=",.0f"),
            ],
        )
    )
    obs_df = pl.DataFrame({"obs": [obs_f]})
    rule = (
        alt.Chart(obs_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color="#2563EB", clip=True)
        .encode(x=alt.X("obs:Q", title=x_label, scale=x_scale))
    )
    # Place Observed label toward the open interior of the plot so it is never clipped at the left/right edge
    obs_on_left = obs_f <= 0.5 * (x_lo_raw + x_hi_raw)
    lbl_align = "left" if obs_on_left else "right"
    lbl_dx = 6 if obs_on_left else -6
    lbl_df = pl.DataFrame({"obs": [obs_f], "y": [max_y * 1.04], "txt": [f"Observed = {obs_f:.3f}"]})
    lbl = (
        alt.Chart(lbl_df)
        .mark_text(align=lbl_align, dx=lbl_dx, color="#2563EB", fontWeight="bold", clip=True)
        .encode(
            x=alt.X("obs:Q", title=x_label, scale=x_scale),
            y=alt.Y("y:Q", title="Simulated frequency", scale=y_scale),
            text="txt:N",
        )
    )
    return alt.layer(bars, rule, lbl).properties(width=480, height=320)


def plot_number_bunching_values(
    *,
    unique_values: np.ndarray,
    unique_counts: np.ndarray,
    value_label: str = "Value",
    no_heads: int = 0,
    value_meta: Any = None,
) -> alt.Chart:
    vals = np.asarray(unique_values, dtype=np.float64)
    cnts = np.asarray(unique_counts, dtype=np.int64)
    x_title, x_axis = _axis_for_meta(value_meta, value_label)
    x_kw: dict[str, Any] = {"axis": x_axis} if x_axis is not None else {}
    y_max = int(np.max(cnts)) if len(cnts) > 0 else 1
    y_top = float(max(2, math.ceil(y_max * 1.25))) if no_heads > 0 else float(max(1, y_max))
    y_scale = alt.Scale(domain=[0.0, y_top], nice=True)
    y_axis = alt.Axis(tickMinStep=1)

    df = pl.DataFrame({"x": vals.tolist(), "y": cnts.tolist()})
    bars = (
        alt.Chart(df)
        .mark_bar(size=3 if len(vals) > 80 else 6, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, **x_kw),
            y=alt.Y("y:Q", title="Frequency", scale=y_scale, axis=y_axis),
            tooltip=[
                alt.Tooltip("x:Q", title=x_title, format=".4g"),
                alt.Tooltip("y:Q", title="Frequency", format=",.0f"),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]
    if no_heads > 0 and len(vals) > 0:
        order = np.argsort(-cnts, kind="mergesort")[: min(no_heads, len(vals))]
        top_df = pl.DataFrame(
            {
                "x": vals[order].tolist(),
                "y": cnts[order].tolist(),
                "lbl": [f"{v:g}" for v in vals[order].tolist()],
            }
        )
        layers.append(
            alt.Chart(top_df)
            .mark_text(dy=-8, fontSize=11, fontWeight="bold", clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, **x_kw),
                y=alt.Y("y:Q", title="Frequency", scale=y_scale, axis=y_axis),
                text="lbl:N",
            )
        )
    return alt.layer(*layers).properties(width=500, height=320)


# ---------------------------------------------------------------------------
# 13. Algorithmic Fairness Plots
# ---------------------------------------------------------------------------


def plot_fairness_parity(
    *,
    comparisons: list[dict[str, Any]],
    metric_title: str,
    privileged: str,
    show_80_rule: bool = False,
) -> alt.Chart:
    # Plot unprivileged groups' parity estimates and CIs (preserving order!)
    unpriv = [r for r in comparisons if r["parity_lb"] is not None]
    if not unpriv:
        unpriv = comparisons
    labels = [r["group"] for r in unpriv]
    df = pl.DataFrame(
        {
            "group": labels,
            "parity": [float(r["parity"]) for r in unpriv],
            "lo": [float(r["parity_lb"]) if r["parity_lb"] is not None else float(r["parity"]) for r in unpriv],
            "hi": [float(r["parity_ub"]) if r["parity_ub"] is not None else float(r["parity"]) for r in unpriv],
        }
    )
    whisk = (
        alt.Chart(df)
        .mark_rule(strokeWidth=2, clip=True)
        .encode(
            y=alt.Y("group:N", sort=labels, title=None),
            x=alt.X("lo:Q", title=f"Parity ({metric_title} ratio vs. {privileged})"),
            x2=alt.X2("hi:Q"),
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=85, clip=True)
        .encode(
            y=alt.Y("group:N", sort=labels, title=None),
            x=alt.X("parity:Q", title=f"Parity ({metric_title} ratio vs. {privileged})"),
            tooltip=[
                alt.Tooltip("group:N", title="Group"),
                alt.Tooltip("parity:Q", title="Parity", format=".3f"),
                alt.Tooltip("lo:Q", title="Lower CI", format=".3f"),
                alt.Tooltip("hi:Q", title="Upper CI", format=".3f"),
            ],
        )
    )
    ref1 = (
        alt.Chart(pl.DataFrame({"x": [1.0]}))
        .mark_rule(strokeDash=[4, 4], color="#64748B", clip=True)
        .encode(x=alt.X("x:Q", title=f"Parity ({metric_title} ratio vs. {privileged})"))
    )
    layers: list[alt.Chart] = [ref1, whisk, pts]
    if show_80_rule:
        ref80 = (
            alt.Chart(pl.DataFrame({"x": [0.8]}))
            .mark_rule(strokeDash=[3, 3], color="#DC2626", clip=True)
            .encode(x=alt.X("x:Q", title=f"Parity ({metric_title} ratio vs. {privileged})"))
        )
        layers.append(ref80)
    return alt.layer(*layers).properties(width=460, height=max(180, 42 * len(labels)))


def plot_fairness_posterior(
    *,
    lor_prior: np.ndarray,
    lor_post: dict[str, np.ndarray],
    privileged: str,
) -> alt.Chart:
    all_vals = [np.asarray(lor_prior, dtype=np.float64)] + [np.asarray(v, dtype=np.float64) for v in lor_post.values()]
    concat = np.concatenate([a[np.isfinite(a)] for a in all_vals if len(a) > 0])
    lo = float(np.quantile(concat, 0.005)) if len(concat) else -3.0
    hi = float(np.quantile(concat, 0.995)) if len(concat) else 3.0
    if hi <= lo + 1e-6:
        lo, hi = -2.0, 2.0
    grid = np.linspace(lo, hi, 220)

    rows: list[dict[str, Any]] = []
    order: list[str] = ["Prior"]
    pr_clean = lor_prior[np.isfinite(lor_prior)]
    if len(pr_clean) > 5 and js.safe_std(pr_clean, ddof=0) > 1e-9:
        pr_y = jg.gaussian_kde(pr_clean, grid)
    else:
        pr_y = stats.norm.pdf(grid, 0.0, 1.0)
    for xv, yv in zip(grid.tolist(), pr_y.tolist()):
        rows.append({"x": xv, "y": yv, "series": "Prior"})

    for g, arr in lor_post.items():
        order.append(g)
        c = arr[np.isfinite(arr)]
        if len(c) > 5 and js.safe_std(c, ddof=0) > 1e-9:
            y = jg.gaussian_kde(c, grid)
        else:
            y = np.zeros_like(grid)
        for xv, yv in zip(grid.tolist(), y.tolist()):
            rows.append({"x": xv, "y": yv, "series": g})

    df = pl.DataFrame(rows)
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2, clip=True)
        .encode(
            x=alt.X("x:Q", title=f"Log odds ratio vs. {privileged}"),
            y=alt.Y("y:Q", title="Density"),
            color=alt.Color("series:N", title="Distribution", sort=order),
            tooltip=[
                alt.Tooltip("series:N", title="Distribution"),
                alt.Tooltip("x:Q", title="Log OR", format=".3f"),
                alt.Tooltip("y:Q", title="Density", format=".3f"),
            ],
        )
    )
    ref0 = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(strokeDash=[4, 4], color="#64748B", clip=True)
        .encode(x=alt.X("x:Q", title=f"Log odds ratio vs. {privileged}"))
    )
    return (
        alt.layer(ref0, lines)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=480, height=320)
    )


def plot_fairness_workflow(selected_measure: str, active_path: list[str]) -> alt.Chart:
    """Decision-making workflow diagram highlighting the selected path and fairness measure."""
    nodes = [
        ("q1", 5.0, 9.0, "Ground truth relevant?"),
        ("pp", 1.2, 6.8, "Disparate Impact"),
        ("q2", 6.5, 6.8, "Classification focus?"),
        ("eo", 9.2, 4.8, "Equalized Odds"),
        ("q3", 4.5, 4.8, "Correct: Which class?"),
        ("q4c", 7.8, 3.0, "Incorrect: Costly error?"),
        ("ap", 5.8, 2.8, "Accuracy Parity"),
        ("q4a", 2.2, 2.8, "Positive: Costly error?"),
        ("q4b", 4.2, 2.8, "Negative: Costly error?"),
        ("prp", 1.2, 0.8, "Predictive Rate Parity"),
        ("tprp", 2.8, 0.8, "Equal Opportunity"),
        ("sp", 4.3, 0.8, "Specificity Parity"),
        ("npvp", 5.8, 0.8, "NPV Parity"),
        ("fprp", 7.4, 0.8, "FPR Parity"),
        ("fnrp", 9.0, 0.8, "FNR Parity"),
    ]
    edges = [
        ("q1", "pp", "No", "q1_no"),
        ("q1", "q2", "Yes", "q1_yes"),
        ("q2", "q3", "Correct", "q2_correct"),
        ("q2", "q4c", "Incorrect", "q2_incorrect"),
        ("q2", "eo", "Both", "q2_both"),
        ("q3", "q4a", "Positive", "q3_pos"),
        ("q3", "q4b", "Negative", "q3_neg"),
        ("q3", "ap", "Both", "q3_both"),
        ("q4a", "prp", "FP", "q4a_fp"),
        ("q4a", "tprp", "FN", "q4a_fn"),
        ("q4b", "sp", "FP", "q4b_fp"),
        ("q4b", "npvp", "FN", "q4b_fn"),
        ("q4c", "fprp", "FP", "q4c_fp"),
        ("q4c", "fnrp", "FN", "q4c_fn"),
    ]
    pos = {nid: (x, y) for nid, x, y, _ in nodes}
    active_set = set(active_path)
    # Mark active parent nodes
    active_nodes = {"q1", selected_measure}
    for src, dst, _, tag in edges:
        if tag in active_set:
            active_nodes.add(src)
            active_nodes.add(dst)

    edge_rows = []
    for src, dst, lbl, tag in edges:
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        edge_rows.append(
            {
                "x": x1,
                "y": y1,
                "x2": x2,
                "y2": y2,
                "mx": 0.5 * (x1 + x2),
                "my": 0.5 * (y1 + y2),
                "lbl": lbl,
                "state": "Selected" if tag in active_set else "Ignored",
            }
        )
    node_rows = [
        {
            "id": nid,
            "x": x,
            "y": y,
            "label": txt,
            "state": "Selected" if nid in active_nodes else "Ignored",
        }
        for nid, x, y, txt in nodes
    ]

    e_df = pl.DataFrame(edge_rows)
    n_df = pl.DataFrame(node_rows)
    state_order = ["Selected", "Ignored"]
    state_colors = ["#1D4ED8", "#CBD5E1"]

    segs = (
        alt.Chart(e_df)
        .mark_rule(strokeWidth=2, clip=True)
        .encode(
            x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[0, 10.2])),
            y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[0, 10.0])),
            x2="x2:Q",
            y2="y2:Q",
            color=alt.Color("state:N", title="Path", sort=state_order, scale=alt.Scale(domain=state_order, range=state_colors)),
        )
    )
    e_lbl = (
        alt.Chart(e_df)
        .mark_text(fontSize=9, dy=-6, clip=True)
        .encode(
            x=alt.X("mx:Q", axis=None, scale=alt.Scale(domain=[0, 10.2])),
            y=alt.Y("my:Q", axis=None, scale=alt.Scale(domain=[0, 10.0])),
            text="lbl:N",
        )
    )
    boxes = (
        alt.Chart(n_df)
        .mark_point(shape="square", filled=True, size=500, clip=True)
        .encode(
            x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[0, 10.2])),
            y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[0, 10.0])),
            color=alt.Color("state:N", title="Path", sort=state_order, scale=alt.Scale(domain=state_order, range=state_colors)),
            tooltip=[alt.Tooltip("label:N", title="Step"), alt.Tooltip("state:N", title="Path")],
        )
    )
    n_lbl = (
        alt.Chart(n_df)
        .mark_text(fontSize=10, dy=18, fontWeight="bold", clip=True)
        .encode(
            x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[0, 10.2])),
            y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[0, 10.0])),
            text="label:N",
        )
    )
    return (
        alt.layer(segs, e_lbl, boxes, n_lbl)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=620, height=440)
    )
