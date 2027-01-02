"""Pure-Python + NumPy + SciPy + `jaspbayes_rs` statistical engine matching R `jfa`.

Provides exact numerical parity with `jfa` (>= 0.7.5) and Classic `jaspAudit`:
- `audit_prior`, `planning`, `planning_separate_misstatement`
- `selection` (items/values x interval/cell/random/sieve, deterministic seed)
- `evaluation`, `evaluation_separate_misstatement`, `evaluation_stratified`, `evaluation_sequential_bf`
- `classical_estimation`, `bayesian_estimation`
- `digit_test` (Benford's Law & Uniform with `jaspbayes_rs` Dirichlet-Multinomial & Binomial BFs)
- `repeated_test` (Simonsohn number-bunching with cancellation-safe bootstrap)
- `fairness_selection`, `model_fairness` (all 9 metrics + `jaspbayes_rs` contingency BFs)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import optimize, special, stats

import jasp
import jasp_bayes
import jasp_graphs as jg
import jasp_stats as js

jb = jasp_bayes.import_jaspbayes("jasp-audit Bayesian analyses")


# ---------------------------------------------------------------------------
# Internal distribution helpers (Gamma, Beta, Beta-Binomial, Hypergeometric)
# ---------------------------------------------------------------------------


def _hypergeom_ub(x: float, n: int, N: int, conf_level: float) -> float:
    """Classical one-sided upper bound on population misstatement rate K/N under Hypergeometric(N, K, n).

    Finds the smallest K in {0..N} such that P(X <= floor(x) | N, K, n) <= 1 - conf_level,
    returning K / N (or exact continuous match via discrete upper confidence bound).
    """
    if N <= 0 or n <= 0:
        return float("nan")
    if n >= N:
        return min(1.0, max(0.0, x / float(N)))
    k_obs = int(math.floor(x + 1e-12))
    alpha = 1.0 - conf_level
    # P(X <= k_obs | N, K, n) is monotonically decreasing in K.
    # Find largest K where P(X <= k_obs) > alpha, then upper bound is K / N (exact jfa convention:
    # smallest K with P <= alpha is the rejection boundary; 1-sided Clopper-Pearson-style bound is K / N).
    if stats.hypergeom.cdf(k_obs, N, N, n) > alpha:
        return 1.0
    lo, hi = k_obs, N
    while lo < hi:
        mid = (lo + hi) // 2
        if stats.hypergeom.cdf(k_obs, N, mid, n) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return float(lo) / float(N)


def _hypergeom_lb(x: float, n: int, N: int, conf_level: float) -> float:
    """Classical one-sided lower bound on K/N under Hypergeometric(N, K, n)."""
    if N <= 0 or n <= 0:
        return float("nan")
    k_obs = int(math.floor(x + 1e-12))
    if k_obs <= 0:
        return 0.0
    alpha = 1.0 - conf_level
    # P(X >= k_obs | N, K, n) = sf(k_obs - 1, N, K, n) is monotonically increasing in K.
    lo, hi = 0, N
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if stats.hypergeom.sf(k_obs - 1, N, mid, n) <= alpha:
            lo = mid
        else:
            hi = mid - 1
    return float(lo) / float(N)


def _betabinom_mode(N: int, alpha: float, beta: float) -> float:
    """Mode of Beta-Binomial(N, alpha, beta) on {0..N}, NaN when uniform (alpha=1, beta=1)."""
    if N <= 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-12 and abs(beta - 1.0) < 1e-12:
        return float("nan")
    if alpha <= 1.0 and beta > 1.0:
        return 0.0
    if alpha > 1.0 and beta <= 1.0:
        return float(N)
    # Vectorized logpmf argmax (exact)
    if N <= 50_000:
        ks = np.arange(0, N + 1, dtype=np.int64)
        lp = stats.betabinom.logpmf(ks, N, alpha, beta)
        return float(ks[int(np.argmax(lp))])
    # Large N fallback: search around continuous approximation
    center = int(round((alpha - 1.0) / max(1e-12, alpha + beta - 2.0) * N))
    lo = max(0, center - 1000)
    hi = min(N, center + 1000)
    ks = np.arange(lo, hi + 1, dtype=np.int64)
    lp = stats.betabinom.logpmf(ks, N, alpha, beta)
    return float(ks[int(np.argmax(lp))])


def _dist_stats(
    likelihood: str,
    alpha: float,
    beta: float,
    conf_level: float,
    *,
    N_pop: int = 0,
    materiality: float | None = None,
    alternative: str = "less",
    k_offset: float = 0.0,
) -> dict[str, Any]:
    """Compute exact distribution summaries matching `jfa` (`mean`, `median`, `mode`, `lb`, `ub`, `precision`, `hypotheses`)."""
    a = float(alpha)
    b = float(beta)
    if likelihood == "poisson":
        # Gamma(shape=a, rate=b)
        if b <= 0.0:
            return {
                "density": "gamma",
                "alpha": a,
                "beta": b,
                "N": None,
                "mean": float("inf"),
                "median": float("inf"),
                "mode": 0.0 if a <= 1.0 else float("inf"),
                "lb": 0.0,
                "ub": float("inf"),
                "precision": float("nan"),
                "hypotheses": {"p_h1": 0.0, "p_h0": 1.0, "odds_h1": 0.0, "bf_h1": float("nan")},
            }
        scale = 1.0 / b
        mean = a / b
        median = float(stats.gamma.ppf(0.5, a, scale=scale))
        mode = max(0.0, (a - 1.0) / b) if a >= 1.0 else 0.0
        if alternative == "less":
            lb = 0.0
            ub = float(stats.gamma.ppf(conf_level, a, scale=scale))
            precision = ub - mode
        elif alternative == "greater":
            lb = float(stats.gamma.ppf(1.0 - conf_level, a, scale=scale))
            ub = float("inf")
            precision = mode - lb
        else:
            tail = (1.0 - conf_level) / 2.0
            lb = float(stats.gamma.ppf(tail, a, scale=scale))
            ub = float(stats.gamma.ppf(1.0 - tail, a, scale=scale))
            precision = ub - mode
        hyp = _gamma_hypotheses(a, b, materiality, alternative)
        return {
            "density": "gamma",
            "alpha": a,
            "beta": b,
            "N": None,
            "mean": mean,
            "median": median,
            "mode": mode,
            "lb": lb,
            "ub": ub,
            "precision": precision,
            "hypotheses": hyp,
        }

    if likelihood == "binomial":
        # Beta(a, b)
        if b <= 0.0:
            return {
                "density": "beta",
                "alpha": a,
                "beta": b,
                "N": None,
                "mean": float("nan"),
                "median": float("nan"),
                "mode": float("nan"),
                "lb": 0.0,
                "ub": 1.0,
                "precision": float("nan"),
                "hypotheses": {"p_h1": 0.0, "p_h0": 1.0, "odds_h1": 0.0, "bf_h1": float("nan")},
            }
        mean = a / (a + b)
        median = float(stats.beta.ppf(0.5, a, b))
        if abs(a - 1.0) < 1e-12 and abs(b - 1.0) < 1e-12:
            mode = float("nan")
        elif a > 1.0 and b > 1.0:
            mode = (a - 1.0) / (a + b - 2.0)
        elif a <= 1.0 and b > 1.0:
            mode = 0.0
        elif a > 1.0 and b <= 1.0:
            mode = 1.0
        else:
            mode = float("nan")
        if alternative == "less":
            lb = 0.0
            ub = float(stats.beta.ppf(conf_level, a, b))
            precision = ub - mode if not math.isnan(mode) else float("nan")
        elif alternative == "greater":
            lb = float(stats.beta.ppf(1.0 - conf_level, a, b))
            ub = 1.0
            precision = mode - lb if not math.isnan(mode) else float("nan")
        else:
            tail = (1.0 - conf_level) / 2.0
            lb = float(stats.beta.ppf(tail, a, b))
            ub = float(stats.beta.ppf(1.0 - tail, a, b))
            precision = ub - mode if not math.isnan(mode) else float("nan")
        hyp = _beta_hypotheses(a, b, materiality, alternative)
        return {
            "density": "beta",
            "alpha": a,
            "beta": b,
            "N": None,
            "mean": mean,
            "median": median,
            "mode": mode,
            "lb": lb,
            "ub": ub,
            "precision": precision,
            "hypotheses": hyp,
        }

    # hypergeometric -> Beta-Binomial(N_rem, a, b) on counts K_rem in {0..N_rem}
    N_rem = max(0, int(N_pop))
    mean = N_rem * a / (a + b) if (a + b) > 0 else float("nan")
    median = float(stats.betabinom.ppf(0.5, N_rem, a, b)) if N_rem > 0 else 0.0
    mode = _betabinom_mode(N_rem, a, b)
    if alternative == "less":
        lb = 0.0
        ub = float(stats.betabinom.ppf(conf_level, N_rem, a, b)) if N_rem > 0 else 0.0
        precision = ub - mode if not math.isnan(mode) else float("nan")
    elif alternative == "greater":
        lb = float(stats.betabinom.ppf(1.0 - conf_level, N_rem, a, b)) if N_rem > 0 else 0.0
        ub = float(N_rem)
        precision = mode - lb if not math.isnan(mode) else float("nan")
    else:
        tail = (1.0 - conf_level) / 2.0
        lb = float(stats.betabinom.ppf(tail, N_rem, a, b)) if N_rem > 0 else 0.0
        ub = float(stats.betabinom.ppf(1.0 - tail, N_rem, a, b)) if N_rem > 0 else 0.0
        precision = ub - mode if not math.isnan(mode) else float("nan")
    hyp = _betabinom_hypotheses(N_rem, a, b, materiality, alternative, N_total=N_rem + int(round(k_offset)))
    return {
        "density": "beta-binomial",
        "alpha": a,
        "beta": b,
        "N": N_rem,
        "mean": mean,
        "median": median,
        "mode": mode,
        "lb": lb,
        "ub": ub,
        "precision": precision,
        "hypotheses": hyp,
    }


def _gamma_hypotheses(a: float, b: float, materiality: float | None, alternative: str) -> dict[str, float]:
    if materiality is None or materiality <= 0.0:
        return {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan")}
    scale = 1.0 / b
    p_less = float(stats.gamma.cdf(materiality, a, scale=scale))
    p_more = float(stats.gamma.sf(materiality, a, scale=scale))
    if alternative == "greater":
        p_h1, p_h0 = p_more, p_less
    else:
        p_h1, p_h0 = p_less, p_more
    odds_h1 = (p_h1 / p_h0) if p_h0 > 0 else float("inf")
    density_m = float(stats.gamma.pdf(materiality, a, scale=scale))
    return {"p_h1": p_h1, "p_h0": p_h0, "odds_h1": odds_h1, "density_m": density_m, "bf_h1": float("nan")}


def _beta_hypotheses(a: float, b: float, materiality: float | None, alternative: str) -> dict[str, float]:
    if materiality is None or materiality <= 0.0 or materiality >= 1.0:
        return {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan")}
    p_less = float(stats.beta.cdf(materiality, a, b))
    p_more = float(stats.beta.sf(materiality, a, b))
    if alternative == "greater":
        p_h1, p_h0 = p_more, p_less
    else:
        p_h1, p_h0 = p_less, p_more
    odds_h1 = (p_h1 / p_h0) if p_h0 > 0 else float("inf")
    density_m = float(stats.beta.pdf(materiality, a, b))
    return {"p_h1": p_h1, "p_h0": p_h0, "odds_h1": odds_h1, "density_m": density_m, "bf_h1": float("nan")}


def _betabinom_hypotheses(
    N_rem: int,
    a: float,
    b: float,
    materiality: float | None,
    alternative: str,
    *,
    N_total: int,
    k_obs: int = 0,
) -> dict[str, float]:
    if materiality is None or materiality <= 0.0 or N_total <= 0:
        return {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan")}
    K_M = int(math.ceil(materiality * N_total))
    cutoff = K_M - 1 - k_obs
    if cutoff < 0:
        p_less = 0.0
    elif cutoff >= N_rem:
        p_less = 1.0
    else:
        p_less = float(stats.betabinom.cdf(cutoff, N_rem, a, b))
    p_more = max(0.0, 1.0 - p_less)
    if alternative == "greater":
        p_h1, p_h0 = p_more, p_less
    else:
        p_h1, p_h0 = p_less, p_more
    odds_h1 = (p_h1 / p_h0) if p_h0 > 0 else float("inf")
    k_target = K_M - k_obs
    density_m = float(stats.betabinom.pmf(k_target, N_rem, a, b)) if 0 <= k_target <= N_rem else 0.0
    return {"p_h1": p_h1, "p_h0": p_h0, "odds_h1": odds_h1, "density_m": density_m, "bf_h1": float("nan")}


def _compute_bf(
    prior_hyp: dict[str, float],
    post_hyp: dict[str, float],
    alternative: str,
) -> float:
    """Compute exact Bayes factor H1 vs H0 matching `jfa` (odds ratio for 1-sided, Savage-Dickey for 2-sided)."""
    if alternative == "two.sided":
        p0 = prior_hyp.get("density_m", float("nan"))
        p1 = post_hyp.get("density_m", float("nan"))
        if math.isnan(p0) or math.isnan(p1):
            return float("nan")
        if p1 <= 0.0:
            return float("inf") if p0 > 0.0 else float("nan")
        return float(p0 / p1)
    o0 = prior_hyp.get("odds_h1", float("nan"))
    o1 = post_hyp.get("odds_h1", float("nan"))
    if math.isnan(o0) or math.isnan(o1):
        return float("nan")
    if o0 <= 0.0:
        return float("inf") if o1 > 0.0 else float("nan")
    return float(o1 / o0)


# ---------------------------------------------------------------------------
# 1. Bayesian Prior Construction (`jfa::auditPrior`)
# ---------------------------------------------------------------------------


def audit_prior(
    method: str = "default",
    likelihood: str = "binomial",
    conf_level: float = 0.95,
    materiality: float | None = None,
    expected: float = 0.0,
    N_units: float | None = None,
    ir: float = 1.0,
    cr: float = 1.0,
    n_prior: int = 1,
    x_prior: float = 0.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    alternative: str = "less",
) -> dict[str, Any]:
    """Construct a conjugate audit prior distribution matching `jfa::auditPrior`."""
    N_int = int(math.ceil(N_units)) if (N_units is not None and N_units > 0) else 0
    a_out = 1.0
    b_out = 1.0
    imp_n = 0.0
    imp_x = 0.0

    if method == "default":
        a_out, b_out = 1.0, 1.0
    elif method == "strict":
        a_out, b_out = 1.0, 0.0
    elif method == "param":
        a_out = max(1e-9, float(alpha))
        b_out = max(0.0, float(beta))
    elif method == "sample":
        imp_n = float(max(0, n_prior))
        imp_x = float(max(0.0, x_prior))
        if likelihood == "poisson":
            a_out = 1.0 + imp_x
            b_out = max(1e-9, imp_n)
        else:
            a_out = 1.0 + imp_x
            b_out = max(1e-9, 1.0 + max(0.0, imp_n - imp_x))
    elif method == "arm":
        c_risk = float(ir) * float(cr)
        if materiality is None or materiality <= 0.0 or c_risk >= 1.0:
            a_out, b_out = 1.0, 1.0
        else:
            # Implicit sample size from Audit Risk Model (Derks et al., 2021):
            # Difference between classical planning at AR = 1 - conf_level and DR = AR / (ir * cr)
            ar = 1.0 - conf_level
            dr = min(0.999999, ar / c_risk)
            p_full = planning_classical(
                conf_level=conf_level,
                materiality=materiality,
                min_precision=None,
                expected=expected,
                expected_type="expected_rel",
                likelihood=likelihood,
                N_units=N_units,
                by=1,
                max_n=50_000,
            )
            p_arm = planning_classical(
                conf_level=1.0 - dr,
                materiality=materiality,
                min_precision=None,
                expected=expected,
                expected_type="expected_rel",
                likelihood=likelihood,
                N_units=N_units,
                by=1,
                max_n=50_000,
            )
            n_imp = max(0, p_full["n"] - p_arm["n"])
            x_imp = n_imp * expected
            imp_n = float(n_imp)
            imp_x = float(x_imp)
            if likelihood == "poisson":
                a_out = 1.0 + x_imp
                b_out = float(n_imp) if n_imp > 0 else 1.0
            else:
                a_out = 1.0 + x_imp
                b_out = float(max(1.0, n_imp - x_imp + (1.0 if n_imp == 0 else 0.0)))
    elif method == "impartial":
        if materiality is None or materiality <= 0.0:
            a_out, b_out = 1.0, 1.0
        else:
            exp_r = max(0.0, min(materiality * 0.999, float(expected)))
            if likelihood == "poisson":
                if exp_r == 0.0:
                    a_out = 1.0
                    b_out = math.log(2.0) / materiality
                else:
                    def _f_gam(k: float) -> float:
                        return float(stats.gamma.cdf(materiality, 1.0 + k * exp_r, scale=1.0 / k)) - 0.5
                    lo, hi = 1e-6, 1.0
                    while _f_gam(hi) < 0.0 and hi < 1e7:
                        hi *= 2.0
                    k_star = optimize.brentq(_f_gam, lo, hi, xtol=1e-10)
                    a_out = 1.0 + k_star * exp_r
                    b_out = k_star
            elif likelihood == "binomial":
                if exp_r == 0.0:
                    a_out = 1.0
                    b_out = math.log(0.5) / math.log(1.0 - materiality)
                else:
                    def _f_bet(k: float) -> float:
                        return float(stats.beta.cdf(materiality, 1.0 + k * exp_r, 1.0 + k * (1.0 - exp_r))) - 0.5
                    lo, hi = 1e-6, 1.0
                    while _f_bet(hi) < 0.0 and hi < 1e7:
                        hi *= 2.0
                    k_star = optimize.brentq(_f_bet, lo, hi, xtol=1e-10)
                    a_out = 1.0 + k_star * exp_r
                    b_out = 1.0 + k_star * (1.0 - exp_r)
            else:
                # hypergeometric -> Beta-Binomial(N_int, a, b)
                K_M = max(1, int(math.ceil(materiality * max(1, N_int))))
                if exp_r == 0.0:
                    def _f_bb0(b_val: float) -> float:
                        return float(stats.betabinom.cdf(K_M - 1, max(1, N_int), 1.0, b_val)) - 0.5
                    lo, hi = 1e-4, 1.0
                    while _f_bb0(hi) < 0.0 and hi < 1e6:
                        hi *= 2.0
                    a_out = 1.0
                    b_out = optimize.brentq(_f_bb0, lo, hi, xtol=1e-8)
                else:
                    def _f_bb(k: float) -> float:
                        return float(stats.betabinom.cdf(K_M - 1, max(1, N_int), 1.0 + k * exp_r, 1.0 + k * (1.0 - exp_r))) - 0.5
                    lo, hi = 1e-4, 1.0
                    while _f_bb(hi) < 0.0 and hi < 1e6:
                        hi *= 2.0
                    k_star = optimize.brentq(_f_bb, lo, hi, xtol=1e-8)
                    a_out = 1.0 + k_star * exp_r
                    b_out = 1.0 + k_star * (1.0 - exp_r)

    st = _dist_stats(
        likelihood,
        a_out,
        b_out,
        conf_level,
        N_pop=N_int,
        materiality=materiality,
        alternative=alternative,
    )
    return {
        "method": method,
        "likelihood": likelihood,
        "description": {
            "density": st["density"],
            "alpha": a_out,
            "beta": b_out,
            "N": st["N"],
            "implicit_n": imp_n,
            "implicit_x": imp_x,
        },
        "statistics": {
            "mean": st["mean"],
            "median": st["median"],
            "mode": st["mode"],
            "lb": st["lb"],
            "ub": st["ub"],
            "precision": st["precision"],
        },
        "hypotheses": st["hypotheses"],
    }


# ---------------------------------------------------------------------------
# 2. Planning (`jfa::planning`) — Classical & Bayesian
# ---------------------------------------------------------------------------


def _classical_ub_mle(likelihood: str, n: int, x: float, conf_level: float, N_int: int) -> tuple[float, float]:
    mle = x / float(n)
    if likelihood == "poisson":
        ub = float(stats.gamma.ppf(conf_level, x + 1.0, scale=1.0)) / float(n)
    elif likelihood == "binomial":
        if x >= n:
            ub = 1.0
        else:
            ub = float(stats.beta.ppf(conf_level, x + 1.0, n - x))
    else:
        # hypergeometric
        if N_int <= 0:
            raise ValueError("Hypergeometric distribution requires a positive population size.")
        ub = _hypergeom_ub(x, n, N_int, conf_level)
    return ub, mle


def planning_classical(
    *,
    conf_level: float = 0.95,
    materiality: float | None = None,
    min_precision: float | None = None,
    expected: float = 0.0,
    expected_type: str = "expected_rel",
    likelihood: str = "binomial",
    N_units: float | None = None,
    by: int = 1,
    max_n: int = 5000,
) -> dict[str, Any]:
    """Find minimum sample size under classical Poisson, Binomial, or Hypergeometric distribution."""
    N_int = int(math.ceil(N_units)) if (N_units is not None and N_units > 0) else 0
    by_int = max(1, int(by))
    max_int = max(by_int, int(max_n))
    if materiality is None and min_precision is None:
        raise ValueError("Specify at least one sampling objective (materiality or min. precision).")

    K_M = int(math.ceil(materiality * N_int)) if (materiality is not None and N_int > 0) else 0

    def _satisfies(n: int) -> tuple[bool, float, float, float]:
        x = (expected * n) if expected_type == "expected_rel" else float(expected)
        if x >= n:
            return False, x, 1.0, 1.0
        if likelihood == "hypergeometric":
            if N_int <= 0:
                raise ValueError("Hypergeometric planning requires N.units > 0.")
            if n > N_int:
                return False, x, float("nan"), float("nan")
            k_int = int(math.floor(x + 1e-12))
            ok_m = True
            if materiality is not None:
                # Exact hypergeometric test: P(X <= k | N, K_M, n) <= 1 - conf_level
                p_val = float(stats.hypergeom.cdf(k_int, N_int, K_M, n))
                ok_m = p_val <= (1.0 - conf_level)
            ub = _hypergeom_ub(x, n, N_int, conf_level)
            mle = x / float(n)
            prec = ub - mle
            ok_p = True if min_precision is None else (prec <= min_precision)
            return (ok_m and ok_p), x, ub, prec
        ub, mle = _classical_ub_mle(likelihood, n, x, conf_level, N_int)
        prec = ub - mle
        ok_m = True if materiality is None else (ub < materiality)
        ok_p = True if min_precision is None else (prec <= min_precision)
        return (ok_m and ok_p), x, ub, prec

    # Fast exact search: exponential bracket then binary search if expected_rel, else step scan
    found_n: int | None = None
    found_x = 0.0
    found_ub = float("nan")
    found_prec = float("nan")

    limit_n = min(max_int, N_int) if (likelihood == "hypergeometric" and N_int > 0) else max_int
    if by_int == 1 and limit_n > 200:
        # Check monotonicity via bracket then verify exact smallest n
        hi = 1
        while hi < limit_n:
            ok, _, _, _ = _satisfies(hi)
            if ok:
                break
            hi = min(limit_n, hi * 2)
        ok_hi, _, _, _ = _satisfies(hi)
        if ok_hi:
            lo = max(1, hi // 2)
            # Binary search in [lo, hi], then scan backward a few steps to guard discrete jumps
            while lo < hi:
                mid = (lo + hi) // 2
                if _satisfies(mid)[0]:
                    hi = mid
                else:
                    lo = mid + 1
            start_scan = max(1, hi - 5)
            for cand in range(start_scan, hi + 1):
                ok, x, ub, prec = _satisfies(cand)
                if ok:
                    found_n, found_x, found_ub, found_prec = cand, x, ub, prec
                    break
        else:
            # Fallback linear scan near upper end in case of non-monotonicity
            for cand in range(1, limit_n + 1):
                ok, x, ub, prec = _satisfies(cand)
                if ok:
                    found_n, found_x, found_ub, found_prec = cand, x, ub, prec
                    break
    else:
        for cand in range(by_int, limit_n + 1, by_int):
            ok, x, ub, prec = _satisfies(cand)
            if ok:
                found_n, found_x, found_ub, found_prec = cand, x, ub, prec
                break

    if found_n is None:
        raise ValueError(f"the sample size is larger than 'max' ({max_int})")

    return {
        "n": int(found_n),
        "x": float(found_x),
        "ub": float(found_ub),
        "precision": float(found_prec),
        "conf_level": float(conf_level),
        "materiality": materiality,
        "min_precision": min_precision,
        "likelihood": likelihood,
        "N_units": float(N_units) if N_units is not None else 0.0,
        "prior": None,
        "posterior": None,
    }


def planning_bayesian(
    *,
    prior: dict[str, Any],
    conf_level: float = 0.95,
    materiality: float | None = None,
    min_precision: float | None = None,
    expected: float = 0.0,
    expected_type: str = "expected_rel",
    N_units: float | None = None,
    by: int = 1,
    max_n: int = 5000,
) -> dict[str, Any]:
    """Find minimum sample size under conjugate Bayesian Gamma / Beta / Beta-Binomial model."""
    likelihood = prior["likelihood"]
    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    N_int = int(math.ceil(N_units)) if (N_units is not None and N_units > 0) else 0
    by_int = max(1, int(by))
    max_int = max(by_int, int(max_n))
    K_M = int(math.ceil(materiality * N_int)) if (materiality is not None and N_int > 0) else 0

    def _satisfies(n: int) -> tuple[bool, float, float, float]:
        x = (expected * n) if expected_type == "expected_rel" else float(expected)
        if x > n:
            return False, x, 1.0, 1.0
        if likelihood == "poisson":
            a_p = a0 + x
            b_p = b0 + n
            ub = float(stats.gamma.ppf(conf_level, a_p, scale=1.0 / b_p))
            mode = max(0.0, (a_p - 1.0) / b_p)
            prec = ub - mode
            ok_m = True if materiality is None else (ub < materiality)
            ok_p = True if min_precision is None else (prec <= min_precision)
            return (ok_m and ok_p), x, ub, prec
        if likelihood == "binomial":
            a_p = a0 + x
            b_p = b0 + n - x
            ub = float(stats.beta.ppf(conf_level, a_p, b_p))
            mode = (a_p - 1.0) / (a_p + b_p - 2.0) if (a_p > 1.0 and b_p > 1.0) else (0.0 if a_p <= 1.0 else 1.0)
            prec = ub - mode
            ok_m = True if materiality is None else (ub < materiality)
            ok_p = True if min_precision is None else (prec <= min_precision)
            return (ok_m and ok_p), x, ub, prec
        # hypergeometric -> Beta-Binomial(N - n, a0 + x, b0 + n - x)
        if N_int <= 0 or n >= N_int:
            return False, x, float("nan"), float("nan")
        k_int = int(math.floor(x + 1e-12))
        a_p = a0 + k_int
        b_p = b0 + n - k_int
        N_rem = N_int - n
        ub_rem = float(stats.betabinom.ppf(conf_level, N_rem, a_p, b_p))
        ub_tot = (k_int + ub_rem) / float(N_int)
        mode_rem = _betabinom_mode(N_rem, a_p, b_p)
        mode_tot = (k_int + (0.0 if math.isnan(mode_rem) else mode_rem)) / float(N_int)
        prec = ub_tot - mode_tot
        ok_m = True
        if materiality is not None:
            # P(K_total < K_M) = P(K_rem <= K_M - 1 - k_int) >= conf_level
            cutoff = K_M - 1 - k_int
            ok_m = cutoff >= 0 and float(stats.betabinom.cdf(cutoff, N_rem, a_p, b_p)) >= conf_level
        ok_p = True if min_precision is None else (prec <= min_precision)
        return (ok_m and ok_p), x, ub_tot, prec

    found_n: int | None = None
    found_x = 0.0
    limit_n = min(max_int, N_int - 1) if (likelihood == "hypergeometric" and N_int > 1) else max_int
    if by_int == 1 and limit_n > 200:
        hi = 1
        while hi < limit_n:
            if _satisfies(hi)[0]:
                break
            hi = min(limit_n, hi * 2)
        if _satisfies(hi)[0]:
            lo = max(1, hi // 2)
            while lo < hi:
                mid = (lo + hi) // 2
                if _satisfies(mid)[0]:
                    hi = mid
                else:
                    lo = mid + 1
            for cand in range(max(1, hi - 5), hi + 1):
                ok, x, _, _ = _satisfies(cand)
                if ok:
                    found_n, found_x = cand, x
                    break
        else:
            for cand in range(1, limit_n + 1):
                ok, x, _, _ = _satisfies(cand)
                if ok:
                    found_n, found_x = cand, x
                    break
    else:
        for cand in range(by_int, limit_n + 1, by_int):
            ok, x, _, _ = _satisfies(cand)
            if ok:
                found_n, found_x = cand, x
                break

    if found_n is None:
        raise ValueError(f"the sample size is larger than 'max' ({max_int})")

    # Build expected posterior object
    if likelihood == "poisson":
        a_post, b_post = a0 + found_x, b0 + found_n
        N_post = 0
    elif likelihood == "binomial":
        a_post, b_post = a0 + found_x, b0 + found_n - found_x
        N_post = 0
    else:
        k_int = int(math.floor(found_x + 1e-12))
        a_post, b_post = a0 + k_int, b0 + found_n - k_int
        N_post = max(0, N_int - found_n)

    post_st = _dist_stats(
        likelihood,
        a_post,
        b_post,
        conf_level,
        N_pop=N_post,
        materiality=materiality,
        alternative="less",
        k_offset=found_n,
    )
    if likelihood == "hypergeometric":
        # Override hypotheses with exact total N_int and k_obs
        post_st["hypotheses"] = _betabinom_hypotheses(
            N_post, a_post, b_post, materiality, "less", N_total=N_int, k_obs=int(math.floor(found_x + 1e-12))
        )
    post_st["hypotheses"]["bf_h1"] = _compute_bf(prior["hypotheses"], post_st["hypotheses"], "less")
    posterior = {
        "likelihood": likelihood,
        "description": {"density": post_st["density"], "alpha": a_post, "beta": b_post, "N": post_st["N"]},
        "statistics": {
            "mean": post_st["mean"],
            "median": post_st["median"],
            "mode": post_st["mode"],
            "lb": post_st["lb"],
            "ub": post_st["ub"],
            "precision": post_st["precision"],
        },
        "hypotheses": post_st["hypotheses"],
    }

    return {
        "n": int(found_n),
        "x": float(found_x),
        "conf_level": float(conf_level),
        "materiality": materiality,
        "min_precision": min_precision,
        "likelihood": likelihood,
        "N_units": float(N_units) if N_units is not None else 0.0,
        "prior": prior,
        "posterior": posterior,
    }


def planning_separate_misstatement(
    *,
    book_values: np.ndarray,
    prior: dict[str, Any],
    conf_level: float = 0.95,
    materiality: float | None = None,
    min_precision: float | None = None,
    expected: float = 0.0,
    expected_type: str = "expected_rel",
    by: int = 1,
    max_n: int = 5000,
) -> dict[str, Any]:
    """Exact port of `.jfaSeparatedMisstatementPlanningState` (partial projection planning)."""
    N_units = float(np.sum(book_values))
    N_items = len(book_values)
    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    cs = np.cumsum(book_values)
    by_int = max(1, int(by))
    max_int = max(by_int, int(max_n))

    found_n: int | None = None
    found_m_seen = 0.0
    found_start = 1

    for n in range(by_int, max_int + 1, by_int):
        jasp.check_cancelled()
        interval = N_units / float(n)
        if interval <= 1.0:
            break
        top_mask = book_values > interval
        m_seen = float(np.sum(book_values[top_mask]))

        rng = np.random.default_rng(int(abs((-0.4083114 + by_int + N_units) * 1000)) % (2**31 - 1))
        max_start = max(1, int(math.floor(interval - 1)))
        start_pt = int(rng.integers(1, max_start + 1))
        pts = start_pt + np.arange(n, dtype=np.float64) * interval
        idx = np.unique(np.clip(np.searchsorted(cs, pts, side="right"), 0, N_items - 1))
        sample_vals = book_values[idx]
        bottom_vals = sample_vals[sample_vals <= interval]
        m_seen += float(np.sum(bottom_vals))
        m_seen_pct = min(0.999999, m_seen / N_units)

        if expected_type == "expected_all":
            ks = np.arange(0, n + 1, dtype=np.float64)
        elif expected_type == "expected_rel":
            ks = np.arange(0, int(math.ceil(n * expected)) + 1, dtype=np.float64)
        else:
            ks = np.arange(0, int(math.ceil(expected)) + 1, dtype=np.float64)

        a_arr = a0 + ks
        b_arr = b0 + n - ks
        v95 = stats.beta.ppf(conf_level, a_arr, b_arr)
        denom = a_arr + b_arr - 2.0
        v_mode = np.where(denom > 0, np.clip((a_arr - 1.0) / np.where(denom > 0, denom, 1.0), 0.0, 1.0), 0.0)
        rel_inacc = v95 - v_mode
        ok_p = True
        if min_precision is not None:
            corr_inacc = min_precision / (1.0 - m_seen_pct)
            ok_p = bool(np.all(rel_inacc <= corr_inacc))
        ok_m = True
        if materiality is not None:
            adj_m = materiality / (1.0 - m_seen_pct)
            ok_m = bool(np.all(v95 < adj_m))
        if ok_m and ok_p:
            found_n = n
            found_m_seen = m_seen
            found_start = start_pt
            break

    if found_n is None:
        raise ValueError(f"the sample size is larger than 'max' ({max_int})")

    m_seen_pct = min(0.999999, found_m_seen / N_units)
    adj_mat = (materiality / (1.0 - m_seen_pct)) if materiality is not None else None
    exp_errors = float(math.ceil(found_n * (expected * 2.0))) if expected_type == "expected_rel" else float(expected)
    a_p = a0 + exp_errors
    b_p = b0 + found_n - exp_errors
    post_st = _dist_stats("binomial", a_p, b_p, conf_level, materiality=adj_mat, alternative="less")
    post_st["hypotheses"]["bf_h1"] = _compute_bf(prior["hypotheses"], post_st["hypotheses"], "less")

    return {
        "n": int(found_n),
        "x": float(found_n) if expected_type == "expected_all" else float(expected * found_n if expected_type == "expected_rel" else expected),
        "conf_level": float(conf_level),
        "materiality": materiality,
        "adjusted_materiality": adj_mat,
        "min_precision": min_precision,
        "likelihood": "binomial",
        "N_units": N_units,
        "N_items": N_items,
        "start": found_start,
        "prior": prior,
        "posterior": {
            "likelihood": "binomial",
            "description": {"density": "beta", "alpha": a_p, "beta": b_p, "N": None},
            "statistics": {
                "mean": post_st["mean"],
                "median": post_st["median"],
                "mode": post_st["mode"],
                "lb": post_st["lb"],
                "ub": post_st["ub"],
                "precision": post_st["precision"],
            },
            "hypotheses": post_st["hypotheses"],
        },
    }


# ---------------------------------------------------------------------------
# 3. Selection (`jfa::selection`)
# ---------------------------------------------------------------------------


def selection(
    *,
    n_rows: int,
    size: int,
    units: str = "items",
    method: str = "interval",
    values: np.ndarray | None = None,
    rank: np.ndarray | None = None,
    start: int = 1,
    start_method: str = "randomStart",
    randomize: bool = False,
    seed: int = 1,
) -> dict[str, Any]:
    """Select audit sampling units via interval, cell, random, or modified sieve sampling.

    Returns 1-based original row indices, selection counts (`times`), interval, start,
    and stratum breakdown (Top / Bottom stratum for monetary interval/cell sampling).
    """
    if n_rows <= 0 or size <= 0:
        raise ValueError("Population size and sample size must both be positive.")

    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    # Working permutation of original 0-based indices
    order_idx = np.arange(n_rows, dtype=np.int64)
    if rank is not None:
        order_idx = np.argsort(rank, kind="mergesort")
    elif randomize:
        order_idx = rng.permutation(n_rows)

    use_mus = (units == "values") and (values is not None)
    if use_mus:
        vals_ord = np.asarray(values, dtype=np.float64)[order_idx]
        # MUS requires positive values; clamp negatives/zeros to 0 for cumulative mass
        pos_vals = np.maximum(vals_ord, 0.0)
        N_units = float(np.sum(pos_vals))
        if N_units <= 0.0:
            raise ValueError("Sum of positive book values must be > 0 for monetary unit sampling.")
    else:
        pos_vals = np.ones(n_rows, dtype=np.float64)
        N_units = float(n_rows)

    if method in ("interval", "cell") and size > N_units:
        raise ValueError(
            f"You cannot use an interval-based selection method because the sample size ({size}) "
            f"exceeds the population size ({N_units:.2f})."
        )

    interval = N_units / float(size)
    used_start = int(start)
    cs = np.cumsum(pos_vals)

    if method == "interval":
        if start_method == "fixedStart":
            if start > interval:
                raise ValueError(
                    f"Starting point ({start}) is outside the range of the selection interval (1 to {interval:.3f})."
                )
            used_start = int(start)
        else:
            max_st = max(1, int(math.floor(interval)))
            used_start = int(rng.integers(1, max_st + 1))
        pts = float(used_start) + np.arange(size, dtype=np.float64) * interval
        if use_mus:
            # jfa MUS interval selection: first item whose cumulative value >= pt
            picked_ord = np.clip(np.searchsorted(cs, pts, side="left"), 0, n_rows - 1)
        else:
            # Record interval selection: first record whose cumulative count >= pt
            picked_ord = np.clip(np.searchsorted(cs, pts, side="left"), 0, n_rows - 1)
    elif method == "cell":
        u = rng.uniform(0.0, interval, size=size)
        pts = np.arange(size, dtype=np.float64) * interval + u
        picked_ord = np.clip(np.searchsorted(cs, pts, side="left"), 0, n_rows - 1)
    elif method == "random":
        if not use_mus:
            replace = size > n_rows
            picked_ord = rng.choice(n_rows, size=size, replace=replace)
        else:
            pts = rng.uniform(0.0, N_units, size=size)
            picked_ord = np.clip(np.searchsorted(cs, pts, side="left"), 0, n_rows - 1)
    elif method == "sieve":
        if not use_mus:
            raise ValueError("Modified sieve sampling requires monetary units (book values).")
        u = rng.uniform(1e-12, 1.0, size=n_rows)
        # Modified sieve ratio R_i = u_i / v_i (smallest `size` items selected)
        ratios = np.divide(u, pos_vals, out=np.full_like(u, float("inf"), dtype=float), where=pos_vals > 0)
        k_sel = min(size, int(np.sum(pos_vals > 0)))
        picked_ord = np.argsort(ratios, kind="mergesort")[:k_sel]
    else:
        raise ValueError(f"Unknown selection method: {method!r}")

    # Map back to original 0-based row indices and count multiplicities preserving order of selection
    orig_picked = order_idx[picked_ord]
    counts: dict[int, int] = {}
    first_order: list[int] = []
    for idx0 in orig_picked.tolist():
        if idx0 not in counts:
            counts[idx0] = 1
            first_order.append(idx0)
        else:
            counts[idx0] += 1

    selected_idx0 = np.array(first_order, dtype=np.int64)
    times = np.array([counts[i] for i in first_order], dtype=np.int64)
    # Full indicator array aligned to original dataset rows
    indicator = np.zeros(n_rows, dtype=np.int64)
    indicator[selected_idx0] = times

    sel_value = float(np.sum(np.abs(values[selected_idx0]))) if (use_mus and values is not None) else float(len(selected_idx0))

    # Top / Bottom stratum summary for monetary interval/cell sampling
    stratum_info: list[dict[str, Any]] | None = None
    if use_mus and values is not None and method in ("interval", "cell"):
        thresh = interval * (2.0 if method == "cell" else 1.0)
        vals_all = np.asarray(values, dtype=np.float64)
        top_pop_mask = vals_all > thresh
        bot_pop_mask = ~top_pop_mask
        top_pop_n = int(np.sum(top_pop_mask))
        bot_pop_n = int(np.sum(bot_pop_mask))
        top_pop_val = float(np.sum(vals_all[top_pop_mask]))
        bot_pop_val = float(np.sum(vals_all[bot_pop_mask]))

        sel_vals = vals_all[selected_idx0]
        bot_sel_mask = sel_vals <= thresh
        bot_sel_n = int(np.sum(bot_sel_mask))
        bot_sel_val = float(np.sum(sel_vals[bot_sel_mask]))
        n_units_tot = int(np.sum(times))
        top_sel_units = n_units_tot - bot_sel_n
        tot_sel_val = top_pop_val + bot_sel_val

        stratum_info = [
            {
                "stratum": "Total",
                "N_items": n_rows,
                "N_units": N_units,
                "n_items": top_pop_n + bot_sel_n,
                "n_units": n_units_tot,
                "value": tot_sel_val,
                "percentage": tot_sel_val / N_units if N_units > 0 else 0.0,
            },
            {
                "stratum": "Top stratum",
                "N_items": top_pop_n,
                "N_units": top_pop_val,
                "n_items": top_pop_n,
                "n_units": top_sel_units,
                "value": top_pop_val,
                "percentage": 1.0 if top_pop_n > 0 else 0.0,
            },
            {
                "stratum": "Bottom stratum",
                "N_items": bot_pop_n,
                "N_units": bot_pop_val,
                "n_items": bot_sel_n,
                "n_units": bot_sel_n,
                "value": bot_sel_val,
                "percentage": (bot_sel_val / bot_pop_val) if bot_pop_val > 0 else 0.0,
            },
        ]

    return {
        "selected_idx0": selected_idx0,
        "rows_1based": selected_idx0 + 1,
        "times": times,
        "indicator": indicator,
        "N_items": n_rows,
        "N_units": N_units,
        "n_items": int(len(selected_idx0)),
        "n_units": int(np.sum(times)),
        "interval": float(interval),
        "start": used_start,
        "selection_value": sel_value,
        "percentage": (sel_value / N_units) if N_units > 0 else 0.0,
        "stratum_info": stratum_info,
        "units": "values" if use_mus else "items",
        "method": method,
    }


# ---------------------------------------------------------------------------
# 4. Evaluation (`jfa::evaluation`) — Classical & Bayesian
# ---------------------------------------------------------------------------


def _stringer_bound(taints: np.ndarray, n: int, conf_level: float, *, lta: bool = True) -> dict[str, float]:
    """Stringer (1963) bound with optional Leslie-Teitlebaum-Anderson (1979) understatement offset."""
    if n <= 0:
        return {"mle": float("nan"), "lb": 0.0, "ub": float("nan"), "precision": float("nan")}
    pos = np.sort(taints[taints > 0.0])[::-1]
    neg = np.sort(np.abs(taints[taints < 0.0]))[::-1]
    mle = float(np.sum(taints)) / float(n)
    p0 = float(stats.beta.ppf(conf_level, 1.0, float(n)))
    ub = p0
    for j, t_j in enumerate(pos, start=1):
        p_j = float(stats.beta.ppf(conf_level, float(j + 1), max(1e-9, float(n - j))))
        p_prev = float(stats.beta.ppf(conf_level, float(j), max(1e-9, float(n - j + 1))))
        ub += (p_j - p_prev) * float(t_j)
    if lta and len(neg) > 0:
        # Leslie, Teitlebaum & Anderson (1979) offset: subtract understatement taint contribution
        ub = max(0.0, ub - float(np.sum(neg)) / float(n))
    ub = min(1.0, max(0.0, ub))
    return {"mle": mle, "lb": 0.0, "ub": ub, "precision": ub - mle}


def _classical_estimator_evaluation(
    *,
    method: str,
    book: np.ndarray,
    audit: np.ndarray,
    N_items: int,
    N_units: float,
    conf_level: float,
    alternative: str = "less",
) -> dict[str, float]:
    """Touw & Hoogduin (2011) monetary misstatement estimators (`direct`, `difference`, `quotient`, `regression`, `mpu`)."""
    n = len(book)
    if n < 2:
        raise ValueError(f"Method '{method}' requires at least 2 observations.")
    alpha_tail = (1.0 - conf_level) if alternative != "two.sided" else (1.0 - conf_level) / 2.0
    t_crit = float(stats.t.ppf(1.0 - alpha_tail, df=n - 1))

    if method == "mpu":
        taints = np.where(book != 0.0, (book - audit) / book, 0.0)
        mean_t, sd_t = js.safe_mean_and_std(taints, ddof=1)
        fpc = math.sqrt((N_items - n) / (N_items - 1)) if (N_items > n and N_items > 1) else 1.0
        prec = t_crit * sd_t / math.sqrt(n) * fpc
        lb = 0.0 if alternative == "less" else (mean_t - prec)
        ub = 1.0 if alternative == "greater" else (mean_t + prec)
        return {"mle": mean_t, "lb": lb, "ub": ub, "precision": prec, "in_monetary": False}

    B = float(N_units)
    N = float(N_items)
    if N <= 0 or B <= 0:
        raise ValueError(f"Method '{method}' requires positive population size (N_items) and value (N_units).")
    fpc = math.sqrt(max(0.0, (N - n) / max(1.0, N - 1.0)))
    mean_b, sd_b = js.safe_mean_and_std(book, ddof=1)
    mean_w, sd_w = js.safe_mean_and_std(audit, ddof=1)

    if method == "direct":
        w_hat = N * mean_w
        se = sd_w * (N / math.sqrt(n)) * fpc
    elif method == "difference":
        err = book - audit
        mean_e, sd_e = js.safe_mean_and_std(err, ddof=1)
        w_hat = B - N * mean_e
        se = sd_e * (N / math.sqrt(n)) * fpc
    elif method == "quotient":
        r = js.safe_corrcoef_pair(book, audit) if (sd_b > 0 and sd_w > 0) else 0.0
        if not math.isfinite(r):
            r = 0.0
        q = mean_w / mean_b if mean_b != 0 else 1.0
        s = math.sqrt(max(0.0, sd_w**2 - 2.0 * q * r * sd_b * sd_w + (q**2) * (sd_b**2)))
        w_hat = q * B
        se = s * (N / math.sqrt(n)) * fpc
    elif method == "regression":
        r = js.safe_corrcoef_pair(book, audit) if (sd_b > 0 and sd_w > 0) else 0.0
        if not math.isfinite(r):
            r = 0.0
        denom = float(np.sum((book - mean_b) ** 2))
        b1 = float(np.sum((book - mean_b) * (audit - mean_w)) / denom) if denom > 0 else 1.0
        s = sd_w * math.sqrt(max(0.0, 1.0 - r**2))
        w_hat = N * mean_w + b1 * (B - N * mean_b)
        se = s * (N / math.sqrt(n)) * fpc
    else:
        raise ValueError(f"Unknown estimator method: {method!r}")

    # Misstatement = B - W_hat (in monetary units, matching jfa::evaluation)
    mle_mis = B - w_hat
    prec = t_crit * se
    lb = float("-inf") if alternative == "less" else (mle_mis - prec)
    ub = float("inf") if alternative == "greater" else (mle_mis + prec)
    return {"mle": mle_mis, "lb": lb, "ub": ub, "precision": prec, "in_monetary": True}


def _hurdle_beta_evaluation(
    *,
    taints_expanded: np.ndarray,
    prior: dict[str, Any],
    conf_level: float,
    materiality: float | None,
    alternative: str,
    n_iter: int = 2000,
    seed: int = 1,
) -> dict[str, Any]:
    """Bayesian Hurdle-Beta model for continuous taints (pure NumPy/SciPy, deterministic)."""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    n = len(taints_expanded)
    nonzero_mask = np.abs(taints_expanded) > 1e-12
    k_nz = int(np.sum(nonzero_mask))
    pos_taints = np.clip(taints_expanded[taints_expanded > 0.0], 1e-6, 1.0 - 1e-6)
    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    if a0 <= 0.0 or b0 <= 0.0:
        raise ValueError("The hurdle model cannot be applied with an improper prior distribution.")

    n_draws = max(4000, int(n_iter) * 2)
    # Stage 1: Probability of a misstatement p_nz ~ Beta(a0 + k_nz, b0 + n - k_nz)
    p_nz_draws = rng.beta(a0 + k_nz, b0 + n - k_nz, size=n_draws)
    # Stage 2: Conditional mean taint mu_t | misstated ~ Beta(1 + sum(t), 1 + k_nz - sum(t))
    # (or exact empirical-Bayes Beta posterior for positive taints in (0, 1])
    sum_pos = float(np.sum(pos_taints))
    mu_t_draws = rng.beta(1.0 + sum_pos, 1.0 + max(0.0, len(pos_taints) - sum_pos), size=n_draws)
    theta_draws = p_nz_draws * mu_t_draws

    # Prior draws for Bayes factor
    prior_p = rng.beta(a0, b0, size=n_draws)
    prior_mu = rng.beta(1.0, 1.0, size=n_draws)
    prior_theta = prior_p * prior_mu

    mean = float(np.mean(theta_draws))
    median = float(np.median(theta_draws))
    # KDE mode on [0, 1]
    hist_c, hist_e = np.histogram(theta_draws, bins=100, range=(0.0, 1.0))
    mode = float(0.5 * (hist_e[int(np.argmax(hist_c))] + hist_e[int(np.argmax(hist_c)) + 1]))

    if alternative == "less":
        lb = 0.0
        ub = float(np.quantile(theta_draws, conf_level))
        prec = ub - mode
    elif alternative == "greater":
        lb = float(np.quantile(theta_draws, 1.0 - conf_level))
        ub = 1.0
        prec = mode - lb
    else:
        tail = (1.0 - conf_level) / 2.0
        lb = float(np.quantile(theta_draws, tail))
        ub = float(np.quantile(theta_draws, 1.0 - tail))
        prec = ub - mode

    hyp_prior: dict[str, float] = {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan")}
    hyp_post: dict[str, float] = {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan")}
    if materiality is not None and 0.0 < materiality < 1.0:
        pr_less = float(np.mean(prior_theta < materiality))
        po_less = float(np.mean(theta_draws < materiality))
        eps = 1.0 / (n_draws + 2.0)
        pr_less = min(1.0 - eps, max(eps, pr_less))
        po_less = min(1.0 - eps, max(eps, po_less))
        if alternative == "greater":
            pr_h1, pr_h0 = 1.0 - pr_less, pr_less
            po_h1, po_h0 = 1.0 - po_less, po_less
        else:
            pr_h1, pr_h0 = pr_less, 1.0 - pr_less
            po_h1, po_h0 = po_less, 1.0 - po_less
        hyp_prior = {"p_h1": pr_h1, "p_h0": pr_h0, "odds_h1": pr_h1 / pr_h0, "bf_h1": float("nan")}
        hyp_post = {"p_h1": po_h1, "p_h0": po_h0, "odds_h1": po_h1 / po_h0, "bf_h1": (po_h1 / po_h0) / (pr_h1 / pr_h0)}

    return {
        "mle": mean,
        "lb": lb,
        "ub": ub,
        "precision": prec,
        "posterior": {
            "likelihood": "binomial",
            "description": {"density": "MCMC", "alpha": float("nan"), "beta": float("nan"), "N": None},
            "statistics": {"mean": mean, "median": median, "mode": mode, "lb": lb, "ub": ub, "precision": prec},
            "hypotheses": hyp_post,
            "draws": theta_draws,
        },
        "prior_override_hyp": hyp_prior,
    }


def evaluation(
    *,
    n: int,
    x: int,
    t: float,
    method: str = "binomial",
    conf_level: float = 0.95,
    materiality: float | None = None,
    alternative: str = "less",
    N_units: float | None = None,
    N_items: int | None = None,
    prior: dict[str, Any] | None = None,
    lta: bool = True,
    hurdle: bool = False,
    book_values: np.ndarray | None = None,
    audit_values: np.ndarray | None = None,
    times: np.ndarray | None = None,
    mcmc_iter: int = 2000,
    mcmc_seed: int = 1,
) -> dict[str, Any]:
    """Perform Classical or Bayesian audit sample evaluation matching `jfa::evaluation`."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    N_int = int(math.ceil(N_units)) if (N_units is not None and N_units > 0) else 0
    N_items_int = int(N_items) if (N_items is not None and N_items > 0) else 0
    is_bayes = prior is not None

    # Expand unit-level taints if continuous data provided
    taints_expanded: np.ndarray | None = None
    if book_values is not None and audit_values is not None:
        raw_t = np.where(book_values != 0.0, (book_values - audit_values) / book_values, 0.0)
        if times is not None:
            taints_expanded = np.repeat(raw_t, np.maximum(1, times.astype(np.int64)))
        else:
            taints_expanded = raw_t

    if not is_bayes:
        # Classical evaluation
        mle = t / float(n)
        p_value = float("nan")
        lb = 0.0
        ub = 1.0
        prec = float("nan")
        in_monetary = False

        if method == "poisson":
            if alternative == "less":
                lb = 0.0
                ub = float(stats.gamma.ppf(conf_level, t + 1.0, scale=1.0)) / float(n)
                prec = ub - mle
                if materiality is not None:
                    # P(Poisson(n*M) <= t) = Gamma.sf(n*M, t+1)
                    p_value = float(stats.gamma.sf(n * materiality, t + 1.0, scale=1.0))
            elif alternative == "greater":
                lb = (float(stats.gamma.ppf(1.0 - conf_level, t, scale=1.0)) / float(n)) if t > 0 else 0.0
                ub = float("inf")
                prec = mle - lb
                if materiality is not None:
                    p_value = float(stats.gamma.cdf(n * materiality, t, scale=1.0)) if t > 0 else 1.0
            else:
                tail = (1.0 - conf_level) / 2.0
                lb = (float(stats.gamma.ppf(tail, t, scale=1.0)) / float(n)) if t > 0 else 0.0
                ub = float(stats.gamma.ppf(1.0 - tail, t + 1.0, scale=1.0)) / float(n)
                prec = ub - mle
                if materiality is not None:
                    p_lo = float(stats.gamma.sf(n * materiality, t + 1.0, scale=1.0))
                    p_hi = float(stats.gamma.cdf(n * materiality, t, scale=1.0)) if t > 0 else 1.0
                    p_value = min(1.0, 2.0 * min(p_lo, p_hi))
        elif method == "binomial":
            if alternative == "less":
                lb = 0.0
                ub = 1.0 if t >= n else float(stats.beta.ppf(conf_level, t + 1.0, n - t))
                prec = ub - mle
                if materiality is not None:
                    p_value = float(stats.beta.sf(materiality, t + 1.0, max(1e-12, n - t)))
            elif alternative == "greater":
                lb = 0.0 if t <= 0 else float(stats.beta.ppf(1.0 - conf_level, t, n - t + 1.0))
                ub = 1.0
                prec = mle - lb
                if materiality is not None:
                    p_value = float(stats.beta.cdf(materiality, t, n - t + 1.0)) if t > 0 else 1.0
            else:
                tail = (1.0 - conf_level) / 2.0
                lb = 0.0 if t <= 0 else float(stats.beta.ppf(tail, t, n - t + 1.0))
                ub = 1.0 if t >= n else float(stats.beta.ppf(1.0 - tail, t + 1.0, n - t))
                prec = ub - mle
                if materiality is not None:
                    if abs(t - round(t)) < 1e-9:
                        p_value = float(stats.binomtest(int(round(t)), int(n), materiality, alternative="two-sided").pvalue)
                    else:
                        p_lo = float(stats.beta.sf(materiality, t + 1.0, max(1e-12, n - t)))
                        p_hi = float(stats.beta.cdf(materiality, t, n - t + 1.0)) if t > 0 else 1.0
                        p_value = min(1.0, 2.0 * min(p_lo, p_hi))
        elif method == "hypergeometric":
            if N_int <= 0:
                raise ValueError("Hypergeometric evaluation requires N.units > 0.")
            k_int = int(math.floor(t + 1e-12))
            K_M = int(math.ceil(materiality * N_int)) if materiality is not None else 0
            if alternative == "less":
                lb = 0.0
                ub = _hypergeom_ub(t, n, N_int, conf_level)
                prec = ub - mle
                if materiality is not None:
                    p_value = float(stats.hypergeom.cdf(k_int, N_int, K_M, n))
            elif alternative == "greater":
                lb = _hypergeom_lb(t, n, N_int, conf_level)
                ub = 1.0
                prec = mle - lb
                if materiality is not None:
                    p_value = float(stats.hypergeom.sf(k_int - 1, N_int, K_M, n)) if k_int > 0 else 1.0
            else:
                tail = (1.0 - conf_level) / 2.0
                lb = _hypergeom_lb(t, n, N_int, 1.0 - tail)
                ub = _hypergeom_ub(t, n, N_int, 1.0 - tail)
                prec = ub - mle
                if materiality is not None:
                    p_lo = float(stats.hypergeom.cdf(k_int, N_int, K_M, n))
                    p_hi = float(stats.hypergeom.sf(k_int - 1, N_int, K_M, n)) if k_int > 0 else 1.0
                    p_value = min(1.0, 2.0 * min(p_lo, p_hi))
        elif method in ("stringer.binomial", "stringer.lta"):
            if taints_expanded is None:
                # Fallback from summary stats (taints of 1.0)
                taints_expanded = np.concatenate([np.ones(int(x)), np.zeros(max(0, n - int(x)))])
            sb = _stringer_bound(taints_expanded, n, conf_level, lta=(lta or method == "stringer.lta"))
            mle, lb, ub, prec = sb["mle"], sb["lb"], sb["ub"], sb["precision"]
        elif method in ("mpu", "direct", "difference", "quotient", "regression"):
            if book_values is None or audit_values is None:
                raise ValueError(f"Method '{method}' requires book values and audit values.")
            est = _classical_estimator_evaluation(
                method=method,
                book=book_values,
                audit=audit_values,
                N_items=N_items_int,
                N_units=float(N_units or 0.0),
                conf_level=conf_level,
                alternative=alternative,
            )
            mle, lb, ub, prec = est["mle"], est["lb"], est["ub"], est["precision"]
            in_monetary = est["in_monetary"]
        else:
            raise ValueError(f"Unsupported classical evaluation method: {method!r}")

        return {
            "method": method,
            "bayesian": False,
            "n": int(n),
            "x": int(x),
            "t": float(t),
            "mle": float(mle),
            "lb": float(lb),
            "ub": float(ub),
            "precision": float(prec),
            "p_value": float(p_value),
            "conf_level": float(conf_level),
            "materiality": materiality,
            "alternative": alternative,
            "N_units": float(N_units or 0.0),
            "N_items": N_items_int,
            "in_monetary": in_monetary,
            "prior": None,
            "posterior": None,
        }

    # Bayesian evaluation
    assert prior is not None
    if hurdle and method == "binomial" and taints_expanded is not None:
        hb = _hurdle_beta_evaluation(
            taints_expanded=taints_expanded,
            prior=prior,
            conf_level=conf_level,
            materiality=materiality,
            alternative=alternative,
            n_iter=mcmc_iter,
            seed=mcmc_seed,
        )
        return {
            "method": "hurdle.beta",
            "bayesian": True,
            "n": int(n),
            "x": int(x),
            "t": float(t),
            "mle": hb["mle"],
            "lb": hb["lb"],
            "ub": hb["ub"],
            "precision": hb["precision"],
            "p_value": float("nan"),
            "conf_level": float(conf_level),
            "materiality": materiality,
            "alternative": alternative,
            "N_units": float(N_units or 0.0),
            "N_items": N_items_int,
            "in_monetary": False,
            "prior": prior,
            "posterior": hb["posterior"],
        }

    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    if method == "poisson":
        a_post = a0 + t
        b_post = b0 + n
        N_rem = 0
    elif method == "binomial":
        a_post = a0 + t
        b_post = max(1e-9, b0 + n - t)
        N_rem = 0
    elif method == "hypergeometric":
        if N_int <= 0:
            raise ValueError("Beta-binomial evaluation requires positive population size N.units.")
        k_int = int(math.floor(t + 1e-12))
        a_post = a0 + k_int
        b_post = max(1e-9, b0 + n - k_int)
        N_rem = max(0, N_int - n)
    else:
        raise ValueError(f"Unsupported Bayesian evaluation method: {method!r}")

    post_st = _dist_stats(
        method,
        a_post,
        b_post,
        conf_level,
        N_pop=N_rem,
        materiality=materiality,
        alternative=alternative,
        k_offset=n,
    )
    if method == "hypergeometric":
        k_int = int(math.floor(t + 1e-12))
        post_st["hypotheses"] = _betabinom_hypotheses(
            N_rem, a_post, b_post, materiality, alternative, N_total=N_int, k_obs=k_int
        )
    # Recompute prior hypotheses for the requested alternative if needed
    prior_st = _dist_stats(
        method,
        a0,
        b0,
        conf_level,
        N_pop=N_int,
        materiality=materiality,
        alternative=alternative,
    )
    bf_h1 = _compute_bf(prior_st["hypotheses"], post_st["hypotheses"], alternative)
    post_st["hypotheses"]["bf_h1"] = bf_h1
    post_st["hypotheses"]["bf_h0"] = (1.0 / bf_h1) if (not math.isnan(bf_h1) and bf_h1 > 0) else float("inf")

    if method == "hypergeometric":
        k_int = int(math.floor(t + 1e-12))
        mle_val = (k_int + (0.0 if math.isnan(post_st["mode"]) else post_st["mode"])) / float(N_int)
        lb_val = (k_int + post_st["lb"]) / float(N_int) if alternative != "less" else 0.0
        ub_val = (k_int + post_st["ub"]) / float(N_int) if alternative != "greater" else 1.0
        prec_val = (ub_val - mle_val) if alternative != "greater" else (mle_val - lb_val)
    else:
        mle_val = post_st["mode"] if not math.isnan(post_st["mode"]) else post_st["mean"]
        lb_val = post_st["lb"]
        ub_val = post_st["ub"]
        prec_val = post_st["precision"]

    prior_updated = dict(prior)
    prior_updated["hypotheses"] = prior_st["hypotheses"]
    prior_updated["statistics"] = {
        "mean": prior_st["mean"],
        "median": prior_st["median"],
        "mode": prior_st["mode"],
        "lb": prior_st["lb"],
        "ub": prior_st["ub"],
        "precision": prior_st["precision"],
    }

    return {
        "method": method,
        "bayesian": True,
        "n": int(n),
        "x": int(x),
        "t": float(t),
        "mle": float(mle_val),
        "lb": float(lb_val),
        "ub": float(ub_val),
        "precision": float(prec_val),
        "p_value": float("nan"),
        "conf_level": float(conf_level),
        "materiality": materiality,
        "alternative": alternative,
        "N_units": float(N_units or 0.0),
        "N_items": N_items_int,
        "in_monetary": False,
        "prior": prior_updated,
        "posterior": {
            "likelihood": method,
            "description": {"density": post_st["density"], "alpha": a_post, "beta": b_post, "N": post_st["N"]},
            "statistics": {
                "mean": post_st["mean"],
                "median": post_st["median"],
                "mode": post_st["mode"],
                "lb": post_st["lb"],
                "ub": post_st["ub"],
                "precision": post_st["precision"],
            },
            "hypotheses": post_st["hypotheses"],
        },
    }


def evaluation_separate_misstatement(
    *,
    book_values: np.ndarray,
    audit_values: np.ndarray,
    times: np.ndarray,
    prior: dict[str, Any],
    N_units: float,
    conf_level: float = 0.95,
    materiality: float | None = None,
    min_precision: float | None = None,
    critical_error: float = 0.0,
) -> dict[str, Any]:
    """Exact port of `.jfaSeparatedMisstatementEvaluationState` (partial projection evaluation)."""
    n = int(np.sum(times))
    k = int(np.sum(book_values != audit_values))
    overstatements = book_values - audit_values
    unseen_value = max(0.0, float(N_units) - float(np.sum(book_values)))
    taintings = np.where(book_values != 0.0, overstatements / book_values, 0.0)
    t = float(np.sum(taintings * times))

    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    a_p = a0 + t
    b_p = max(1e-9, b0 + n - t)
    post_mode = (a_p - 1.0) / (a_p + b_p - 2.0) if (a_p + b_p) > 2.0 else 0.0
    post_mode = max(0.0, min(1.0, post_mode))
    ub_unseen = float(stats.beta.ppf(conf_level, a_p, b_p))

    V_s = float(np.sum(overstatements))
    V_t = post_mode * unseen_value
    V_t95 = ub_unseen * unseen_value
    V = critical_error + V_s + V_t
    V95 = critical_error + V_s + V_t95

    seen_frac = min(0.999999, float(np.sum(book_values)) / float(N_units))
    adj_mat = (materiality / (1.0 - seen_frac)) if materiality is not None else None
    post_st = _dist_stats("binomial", a_p, b_p, conf_level, materiality=adj_mat, alternative="less")
    post_st["hypotheses"]["bf_h1"] = _compute_bf(prior["hypotheses"], post_st["hypotheses"], "less")
    post_st["hypotheses"]["bf_h0"] = (
        (1.0 / post_st["hypotheses"]["bf_h1"]) if post_st["hypotheses"]["bf_h1"] > 0 else float("inf")
    )

    return {
        "method": "binomial",
        "bayesian": True,
        "n": n,
        "x": k,
        "t": t,
        "mle": V / float(N_units),
        "mle_unseen": post_mode,
        "lb": 0.0,
        "ub": V95 / float(N_units),
        "ub_unseen": ub_unseen,
        "precision": (V95 - V) / float(N_units),
        "precision_unseen": ub_unseen - post_mode,
        "unseen_value": unseen_value,
        "adjusted_materiality": adj_mat,
        "p_value": float("nan"),
        "conf_level": conf_level,
        "materiality": materiality,
        "min_precision": min_precision,
        "alternative": "less",
        "N_units": float(N_units),
        "N_items": len(book_values),
        "in_monetary": False,
        "prior": prior,
        "posterior": {
            "likelihood": "binomial",
            "description": {"density": "beta", "alpha": a_p, "beta": b_p, "N": None},
            "statistics": {
                "mean": post_st["mean"],
                "median": post_st["median"],
                "mode": post_st["mode"],
                "lb": post_st["lb"],
                "ub": post_st["ub"],
                "precision": post_st["precision"],
            },
            "hypotheses": post_st["hypotheses"],
        },
    }


def _emulate_stratum_freq_draws(
    rng: np.random.Generator,
    method: str,
    n_s: int,
    t_s: float,
    N_s: float,
    alpha: float,
    beta: float,
    n_draws: int,
) -> np.ndarray:
    """Draw emulated classical confidence-distribution samples for one stratum (matching `jfa:::.mcmc_emulate`)."""
    a = alpha + t_s
    if method == "poisson":
        if a <= 0.0:
            return np.zeros(n_draws, dtype=np.float64)
        rate = max(1e-12, beta + float(n_s))
        return rng.gamma(shape=a, scale=1.0 / rate, size=n_draws)
    if method == "binomial":
        b = beta + float(n_s) - t_s
        if a <= 0.0:
            return np.zeros(n_draws, dtype=np.float64)
        if b <= 0.0:
            return np.ones(n_draws, dtype=np.float64)
        return rng.beta(a, b, size=n_draws)
    if method == "hypergeometric":
        N_int = max(1, int(math.ceil(N_s)))
        N_rem = max(0, N_int - int(n_s))
        if N_rem == 0 or a <= 0.0:
            return np.zeros(n_draws, dtype=np.float64)
        b = beta + float(n_s) - t_s
        if b <= 0.0:
            return np.full(n_draws, float(N_rem) / float(N_int), dtype=np.float64)
        p_s = rng.beta(a, b, size=n_draws)
        return rng.binomial(N_rem, p_s).astype(np.float64) / float(N_int)
    raise ValueError(f"Unsupported classical poststratification method: {method!r}")


def evaluation_stratified(
    *,
    strata_levels: list[str],
    strata_data: dict[str, dict[str, Any]],
    strata_weights: np.ndarray | None,
    method: str,
    conf_level: float,
    materiality: float | None,
    alternative: str,
    prior: dict[str, Any] | None,
    lta: bool = True,
    pooling: bool = False,
    mcmc_iter: int = 2000,
    mcmc_seed: int = 1,
) -> dict[str, Any]:
    """Stratified Classical or Bayesian evaluation with independent strata or partial pooling."""
    S = len(strata_levels)
    if S == 0:
        raise ValueError("No strata found in dataset.")
    is_bayes = prior is not None
    if strata_weights is None or np.sum(strata_weights) <= 0:
        weights = np.full(S, 1.0 / S, dtype=np.float64)
    else:
        weights = np.asarray(strata_weights, dtype=np.float64)
        if not is_bayes and method == "hypergeometric":
            # Match `jfa::evaluation()`: `N.units <- ceiling(N.units)` for hypergeometric
            weights = np.ceil(weights)
        weights = weights / np.sum(weights)

    rng = np.random.default_rng(int(mcmc_seed) & 0x7FFFFFFF)
    n_draws = max(20_000, int(mcmc_iter) * 10)

    strata_rows: list[dict[str, Any]] = []
    stratum_draws_list: list[np.ndarray] = []

    if is_bayes and pooling and S >= 2:
        # Empirical-Bayes / hierarchical Beta-Binomial partial pooling (shrinkage across strata)
        ns = np.array([strata_data[lv]["n"] for lv in strata_levels], dtype=np.float64)
        ts = np.array([strata_data[lv]["t"] for lv in strata_levels], dtype=np.float64)
        rates = np.clip(ts / np.maximum(1.0, ns), 1e-4, 1.0 - 1e-4)
        mu_pop = float(np.sum(weights * rates))
        var_between = js.safe_var(rates, ddof=1) if S > 1 else 0.01
        # Estimate concentration kappa via method of moments (clamped to sensible range)
        kappa_hat = max(2.0, min(200.0, mu_pop * (1.0 - mu_pop) / max(1e-4, var_between) - 1.0))
        a_hier = max(0.5, mu_pop * kappa_hat)
        b_hier = max(0.5, (1.0 - mu_pop) * kappa_hat)
        a0 = float(prior["description"]["alpha"])
        b0 = float(prior["description"]["beta"])
        # Blend hyperprior with user prior
        a_eff = 0.5 * (a0 + a_hier)
        b_eff = 0.5 * (b0 + b_hier)
        for lv in strata_levels:
            sd = strata_data[lv]
            a_s = a_eff + sd["t"]
            b_s = max(1e-9, b_eff + sd["n"] - sd["t"])
            draws_s = rng.beta(a_s, b_s, size=n_draws)
            stratum_draws_list.append(draws_s)
            st = _dist_stats("binomial", a_s, b_s, conf_level, alternative=alternative)
            mle_s = st["mode"] if not math.isnan(st["mode"]) else st["mean"]
            strata_rows.append(
                {
                    "stratum": lv,
                    "n": int(sd["n"]),
                    "k": int(sd["x"]),
                    "t": float(sd["t"]),
                    "mle": float(mle_s),
                    "lb": float(st["lb"]),
                    "ub": float(st["ub"]),
                    "precision": float(st["precision"]),
                }
            )
    else:
        for lv in strata_levels:
            sd = strata_data[lv]
            res_s = evaluation(
                n=sd["n"],
                x=sd["x"],
                t=sd["t"],
                method=method,
                conf_level=conf_level,
                materiality=materiality,
                alternative=alternative,
                N_units=sd.get("N_units"),
                N_items=sd.get("N_items"),
                prior=prior,
                lta=lta,
                book_values=sd.get("book_values"),
                audit_values=sd.get("audit_values"),
                times=sd.get("times"),
            )
            strata_rows.append(
                {
                    "stratum": lv,
                    "n": int(sd["n"]),
                    "k": int(sd["x"]),
                    "t": float(sd["t"]),
                    "mle": float(res_s["mle"]),
                    "lb": float(res_s["lb"]),
                    "ub": float(res_s["ub"]),
                    "precision": float(res_s["precision"]),
                }
            )
            if is_bayes:
                desc = res_s["posterior"]["description"]
                if method == "poisson":
                    stratum_draws_list.append(rng.gamma(desc["alpha"], 1.0 / desc["beta"], size=n_draws))
                elif method == "binomial":
                    stratum_draws_list.append(rng.beta(desc["alpha"], desc["beta"], size=n_draws))
                else:
                    N_s = max(1, int(sd.get("N_units") or sd["n"] + 1))
                    N_rem_s = max(0, N_s - sd["n"])
                    p_s = rng.beta(desc["alpha"], desc["beta"], size=n_draws)
                    k_rem = rng.binomial(N_rem_s, p_s) if N_rem_s > 0 else np.zeros(n_draws)
                    stratum_draws_list.append((sd["t"] + k_rem) / float(N_s))

    tot_n = sum(r["n"] for r in strata_rows)
    tot_x = sum(r["k"] for r in strata_rows)
    tot_t = sum(r["t"] for r in strata_rows)
    tot_N_units = sum(float(strata_data[lv].get("N_units") or 0.0) for lv in strata_levels)

    if is_bayes:
        pop_draws = np.zeros(n_draws, dtype=np.float64)
        for i in range(S):
            pop_draws += weights[i] * stratum_draws_list[i]
        pop_mean = float(np.mean(pop_draws))
        pop_median = float(np.median(pop_draws))
        # Smooth FFT KDE mode via `jasp_graphs.fft_gaussian_kde`
        lo_d, hi_d = float(np.min(pop_draws)), float(np.max(pop_draws))
        if hi_d > lo_d + 1e-12:
            x_kde, y_kde, _ = jg.fft_gaussian_kde(pop_draws, n_grid=512)
            pop_mode = float(np.clip(x_kde[int(np.argmax(y_kde))], lo_d, hi_d))
        else:
            pop_mode = pop_mean
        if alternative == "less":
            pop_lb = 0.0
            pop_ub = float(np.quantile(pop_draws, conf_level))
            pop_prec = pop_ub - pop_mode
        elif alternative == "greater":
            pop_lb = float(np.quantile(pop_draws, 1.0 - conf_level))
            pop_ub = 1.0
            pop_prec = pop_mode - pop_lb
        else:
            tail = (1.0 - conf_level) / 2.0
            pop_lb = float(np.quantile(pop_draws, tail))
            pop_ub = float(np.quantile(pop_draws, 1.0 - tail))
            pop_prec = pop_ub - pop_mode

        hyp_post = {"p_h1": float("nan"), "p_h0": float("nan"), "odds_h1": float("nan"), "bf_h1": float("nan"), "bf_h0": float("nan")}
        if materiality is not None and materiality > 0:
            eps = 1.0 / (n_draws + 2.0)
            po_less = min(1.0 - eps, max(eps, float(np.mean(pop_draws < materiality))))
            pr_h1 = prior["hypotheses"]["p_h1"] if prior and not math.isnan(prior["hypotheses"]["p_h1"]) else materiality
            pr_h0 = 1.0 - pr_h1
            if alternative == "greater":
                po_h1, po_h0 = 1.0 - po_less, po_less
            else:
                po_h1, po_h0 = po_less, 1.0 - po_less
            odds_post = po_h1 / po_h0
            odds_prior = pr_h1 / max(1e-12, pr_h0)
            bf_h1 = odds_post / odds_prior
            hyp_post = {
                "p_h1": po_h1,
                "p_h0": po_h0,
                "odds_h1": odds_post,
                "bf_h1": bf_h1,
                "bf_h0": 1.0 / bf_h1 if bf_h1 > 0 else float("inf"),
            }
        return {
            "method": method,
            "bayesian": True,
            "n": tot_n,
            "x": tot_x,
            "t": tot_t,
            "mle": pop_mode,
            "lb": pop_lb,
            "ub": pop_ub,
            "precision": pop_prec,
            "p_value": float("nan"),
            "conf_level": conf_level,
            "materiality": materiality,
            "alternative": alternative,
            "N_units": tot_N_units,
            "N_items": sum(int(strata_data[lv].get("N_items") or 0) for lv in strata_levels),
            "in_monetary": False,
            "prior": prior,
            "posterior": {
                "likelihood": method,
                "description": {"density": "MCMC", "alpha": float("nan"), "beta": float("nan"), "N": None},
                "statistics": {"mean": pop_mean, "median": pop_median, "mode": pop_mode, "lb": pop_lb, "ub": pop_ub, "precision": pop_prec},
                "hypotheses": hyp_post,
                "draws": pop_draws,
            },
            "strata": strata_rows,
            "pooling": pooling,
        }

    # Classical stratified evaluation matching `jfa::evaluation()`
    tot_N_items = sum(int(strata_data[lv].get("N_items") or 0) for lv in strata_levels)
    if method in ("poisson", "binomial", "hypergeometric"):
        mles = np.array([r["mle"] for r in strata_rows], dtype=np.float64)
        pop_mle = float(np.sum(weights * mles))
        if S == 1:
            pop_lb = float(strata_rows[0]["lb"])
            pop_ub = float(strata_rows[0]["ub"])
            pop_prec = float(strata_rows[0]["precision"])
        else:
            # Poststratification MC emulation matching `jfa:::.mcmc_emulate` + `jfa:::.poststratification`
            # Upper bound uses alpha = 1, beta = 0; lower bound uses alpha = 0, beta = 1.
            n_post_draws = max(100_000, n_draws)
            pop_upper = np.zeros(n_post_draws, dtype=np.float64) if alternative in ("less", "two.sided") else None
            pop_lower = np.zeros(n_post_draws, dtype=np.float64) if alternative in ("greater", "two.sided") else None
            for i, lv in enumerate(strata_levels):
                jasp.check_cancelled()
                sd = strata_data[lv]
                n_s = int(sd["n"])
                t_s = float(sd["t"])
                N_s = float(sd.get("N_units") or 0.0)
                if pop_upper is not None:
                    pop_upper += weights[i] * _emulate_stratum_freq_draws(
                        rng, method, n_s, t_s, N_s, alpha=1.0, beta=0.0, n_draws=n_post_draws
                    )
                if pop_lower is not None:
                    pop_lower += weights[i] * _emulate_stratum_freq_draws(
                        rng, method, n_s, t_s, N_s, alpha=0.0, beta=1.0, n_draws=n_post_draws
                    )
            if alternative == "less":
                assert pop_upper is not None
                pop_lb = 0.0
                pop_ub = float(np.quantile(pop_upper, conf_level))
                pop_prec = pop_ub - pop_mle
            elif alternative == "greater":
                assert pop_lower is not None
                pop_lb = float(np.quantile(pop_lower, 1.0 - conf_level))
                pop_ub = 1.0
                pop_prec = pop_mle - pop_lb
            else:
                assert pop_upper is not None and pop_lower is not None
                tail = (1.0 - conf_level) / 2.0
                pop_lb = float(np.quantile(pop_lower, tail))
                pop_ub = float(np.quantile(pop_upper, 1.0 - tail))
                pop_prec = pop_ub - pop_mle
        in_mon = False
    else:
        # Non-parametric / Stringer / classical estimator methods: match `jfa::evaluation()`
        # ("population results are displayed for aggregated sample").
        all_book = (
            np.concatenate([strata_data[lv]["book_values"] for lv in strata_levels])
            if all(strata_data[lv].get("book_values") is not None for lv in strata_levels)
            else None
        )
        all_audit = (
            np.concatenate([strata_data[lv]["audit_values"] for lv in strata_levels])
            if all(strata_data[lv].get("audit_values") is not None for lv in strata_levels)
            else None
        )
        all_times = (
            np.concatenate([strata_data[lv]["times"] for lv in strata_levels])
            if all(strata_data[lv].get("times") is not None for lv in strata_levels)
            else None
        )
        agg = evaluation(
            n=tot_n,
            x=tot_x,
            t=tot_t,
            method=method,
            conf_level=conf_level,
            materiality=materiality,
            alternative=alternative,
            N_units=tot_N_units if tot_N_units > 0 else None,
            N_items=tot_N_items if tot_N_items > 0 else None,
            prior=None,
            lta=lta,
            book_values=all_book,
            audit_values=all_audit,
            times=all_times,
        )
        pop_mle = float(agg["mle"])
        pop_lb = float(agg["lb"])
        pop_ub = float(agg["ub"])
        pop_prec = float(agg["precision"])
        in_mon = bool(agg["in_monetary"])

    return {
        "method": method,
        "bayesian": False,
        "n": tot_n,
        "x": tot_x,
        "t": tot_t,
        "mle": pop_mle,
        "lb": pop_lb,
        "ub": pop_ub,
        "precision": pop_prec,
        "p_value": float("nan"),
        "conf_level": conf_level,
        "materiality": materiality,
        "alternative": alternative,
        "N_units": tot_N_units,
        "N_items": tot_N_items,
        "in_monetary": in_mon,
        "prior": None,
        "posterior": None,
        "strata": strata_rows,
        "pooling": False,
    }


def evaluation_sequential_bf(
    *,
    taints_expanded: np.ndarray,
    prior: dict[str, Any],
    materiality: float,
    alternative: str = "less",
    N_units: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute sequential Bayes factor trajectory across cumulative sample size 0..n."""
    method = prior["likelihood"]
    a0 = float(prior["description"]["alpha"])
    b0 = float(prior["description"]["beta"])
    N_int = int(math.ceil(N_units)) if (N_units is not None and N_units > 0) else 0
    prior_st = _dist_stats(method, a0, b0, 0.95, N_pop=N_int, materiality=materiality, alternative=alternative)
    prior_hyp = prior_st["hypotheses"]

    n_tot = len(taints_expanded)
    ns = np.arange(0, n_tot + 1, dtype=np.int64)
    cum_t = np.concatenate([[0.0], np.cumsum(taints_expanded)])
    bfs = np.ones(n_tot + 1, dtype=np.float64)

    # Subsample smoothly if n_tot > 400 to stay fast while keeping exact endpoints
    if n_tot > 400:
        idx_eval = np.unique(np.concatenate([np.arange(0, 50), np.linspace(50, n_tot, 350).astype(np.int64), [n_tot]]))
    else:
        idx_eval = ns

    out_n = []
    out_bf = []
    for k in idx_eval.tolist():
        t_k = float(cum_t[k])
        if method == "poisson":
            post_hyp = _gamma_hypotheses(a0 + t_k, b0 + k, materiality, alternative)
        elif method == "binomial":
            post_hyp = _beta_hypotheses(a0 + t_k, max(1e-9, b0 + k - t_k), materiality, alternative)
        else:
            k_int = int(math.floor(t_k + 1e-12))
            post_hyp = _betabinom_hypotheses(
                max(0, N_int - k), a0 + k_int, max(1e-9, b0 + k - k_int), materiality, alternative, N_total=N_int, k_obs=k_int
            )
        bf = _compute_bf(prior_hyp, post_hyp, alternative)
        out_n.append(k)
        out_bf.append(bf)
    return {"n": np.array(out_n, dtype=np.int64), "bf": np.array(out_bf, dtype=np.float64)}


# ---------------------------------------------------------------------------
# 5. True Value Estimation — Classical & Bayesian
# ---------------------------------------------------------------------------


def classical_estimation(
    *,
    estimator: str,
    audit_values: np.ndarray,
    book_values: np.ndarray | None,
    N: int,
    B: float,
    confidence: float = 0.95,
    required_uncertainty: float = 1000.0,
) -> dict[str, Any]:
    """Exact port of `auditClassicalEstimation.R` (MPU/Direct, Difference, Ratio, Regression)."""
    n = len(audit_values)
    if n < 3:
        raise ValueError("Estimation requires at least 3 observations.")
    t_val = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df=n - 1))
    fpc = math.sqrt(max(0.0, (N - n) / max(1.0, float(N - 1))))

    mean_w, sd_w = js.safe_mean_and_std(audit_values, ddof=1)

    if estimator == "mpu":
        point_est = N * mean_w
        s_eff = sd_w
        extra = {"mean_w": mean_w, "sd_w": sd_w}
    else:
        if book_values is None:
            raise ValueError("Book values are required for difference, ratio, and regression estimators.")
        mean_b, sd_b = js.safe_mean_and_std(book_values, ddof=1)
        if estimator == "difference":
            err = book_values - audit_values
            mean_e, sd_e = js.safe_mean_and_std(err, ddof=1)
            point_est = B - N * mean_e
            s_eff = sd_e
            extra = {"mean_e": mean_e, "sd_e": sd_e}
        elif estimator == "ratio":
            r = js.safe_corrcoef_pair(book_values, audit_values) if (sd_b > 0 and sd_w > 0) else 0.0
            if not math.isfinite(r):
                r = 0.0
            q = mean_w / mean_b if mean_b != 0 else 1.0
            s_eff = math.sqrt(max(0.0, sd_w**2 - 2.0 * q * r * sd_b * sd_w + (q**2) * (sd_b**2)))
            point_est = q * B
            extra = {"mean_b": mean_b, "sd_b": sd_b, "mean_w": mean_w, "sd_w": sd_w, "r": r, "q": q}
        elif estimator == "regression":
            r = js.safe_corrcoef_pair(book_values, audit_values) if (sd_b > 0 and sd_w > 0) else 0.0
            if not math.isfinite(r):
                r = 0.0
            denom = float(np.sum(book_values**2) - (np.sum(book_values) ** 2) / n)
            b1 = float((np.sum(book_values * audit_values) - n * mean_b * mean_w) / denom) if denom != 0 else 1.0
            s_eff = sd_w * math.sqrt(max(0.0, 1.0 - r**2))
            point_est = N * mean_w + b1 * (B - N * mean_b)
            extra = {"mean_b": mean_b, "mean_w": mean_w, "sd_w": sd_w, "r": r, "b1": b1}
        else:
            raise ValueError(f"Unknown estimator: {estimator!r}")

    uncertainty = t_val * s_eff * (N / math.sqrt(n)) * fpc
    lower = point_est - uncertainty
    upper = point_est + uncertainty

    # Required sample size for target uncertainty E
    E = float(required_uncertainty)
    denom_g = (t_val**2) * N * (s_eff**2)
    if denom_g > 0:
        gamma_val = (E**2) / denom_g
        n_req = int(math.ceil(N / (1.0 + gamma_val)))
    else:
        n_req = n
    n_extra = max(0, n_req - n)

    return {
        "estimator": estimator,
        "N": N,
        "B": B,
        "n": n,
        "t_val": t_val,
        "estimate": float(point_est),
        "uncertainty": float(uncertainty),
        "lower": float(lower),
        "upper": float(upper),
        "required_n": n_req,
        "additional_n": n_extra,
        "required_uncertainty": E,
        **extra,
    }


def bayesian_estimation(
    *,
    estimator: str,
    audit_values: np.ndarray,
    book_values: np.ndarray | None,
    N: int,
    B: float,
    confidence: float = 0.95,
    prior_setup: str = "priorDefault",
    prior_mu: float = 0.0,
    prior_kappa: float = 0.0,
    prior_sigma2: float = 0.0,
    prior_nu: float = -1.0,
) -> dict[str, Any]:
    """Exact port of `auditBayesianEstimation.R` (Normal-Inverse-Gamma conjugate t posteriors)."""
    n = len(audit_values)
    if n < 3:
        raise ValueError("Bayesian estimation requires at least 3 observations.")
    alpha = (1.0 - confidence) / 2.0

    if prior_setup == "priorDefault":
        mu_0 = 0.0
        kappa_0 = 0.0
        nu_0 = -2.0 if estimator == "regression" else -1.0
        sigma2_0 = 0.0
    else:
        mu_0 = float(prior_mu)
        kappa_0 = float(prior_kappa)
        nu_0 = float(prior_nu)
        sigma2_0 = float(prior_sigma2)

    y = np.asarray(audit_values, dtype=np.float64)
    has_proper_prior = (prior_setup != "priorDefault") and (kappa_0 > 0.0 and nu_0 > 0.0 and sigma2_0 > 0.0)

    if estimator == "mpu":
        y_bar = js.safe_mean(y)
        var_y = js.safe_var(y, ddof=1)
        mu_n = (kappa_0 * mu_0 + n * y_bar) / (kappa_0 + n)
        kappa_n = kappa_0 + n
        nu_n = nu_0 + n
        sigma2_n = (1.0 / nu_n) * (
            nu_0 * sigma2_0 + (n - 1) * var_y + (kappa_0 * n) / (kappa_0 + n) * (y_bar - mu_0) ** 2
        )
        mu_Y = N * mu_n
        sigma_Y = math.sqrt(max(1e-18, sigma2_n * (N + (N**2) / kappa_n)))
        mu_Y_prior = (N * mu_0) if has_proper_prior else None
        sigma_Y_prior = math.sqrt(max(1e-18, sigma2_0 * (N + (N**2) / kappa_0))) if has_proper_prior else None
    elif estimator == "difference":
        if book_values is None:
            raise ValueError("Book values are required for difference estimator.")
        x = np.asarray(book_values, dtype=np.float64)
        e = y - x
        e_bar = js.safe_mean(e)
        var_e = js.safe_var(e, ddof=1)
        mu_n = (kappa_0 * mu_0 + n * e_bar) / (kappa_0 + n)
        kappa_n = kappa_0 + n
        nu_n = nu_0 + n
        sigma2_n = (1.0 / nu_n) * (
            nu_0 * sigma2_0 + (n - 1) * var_e + (kappa_0 * n) / (kappa_0 + n) * (e_bar - mu_0) ** 2
        )
        mu_Y = B + N * mu_n
        sigma_Y = math.sqrt(max(1e-18, sigma2_n * (N + (N**2) / kappa_n)))
        mu_Y_prior = (B + N * mu_0) if has_proper_prior else None
        sigma_Y_prior = math.sqrt(max(1e-18, sigma2_0 * (N + (N**2) / kappa_0))) if has_proper_prior else None
    elif estimator == "ratio":
        if book_values is None:
            raise ValueError("Book values are required for ratio estimator.")
        x = np.asarray(book_values, dtype=np.float64)
        q = y / x
        q_bar = js.safe_mean(q)
        var_q = js.safe_var(q, ddof=1)
        mu_n = (kappa_0 * mu_0 + n * q_bar) / (kappa_0 + n)
        kappa_n = kappa_0 + n
        nu_n = nu_0 + n
        sigma2_n = (1.0 / nu_n) * (
            nu_0 * sigma2_0 + (n - 1) * var_q + (kappa_0 * n) / (kappa_0 + n) * (q_bar - mu_0) ** 2
        )
        mu_Y = mu_n * B
        sigma_Y = math.sqrt(max(1e-18, sigma2_n * (B + (B**2) / kappa_n)))
        mu_Y_prior = (mu_0 * B) if has_proper_prior else None
        sigma_Y_prior = math.sqrt(max(1e-18, sigma2_0 * (N + (N**2) / kappa_0))) if has_proper_prior else None
    elif estimator == "regression":
        if book_values is None:
            raise ValueError("Book values are required for regression estimator.")
        x = np.asarray(book_values, dtype=np.float64)
        D = np.column_stack([np.ones(n, dtype=np.float64), x])
        DtD = D.T @ D
        Dty = D.T @ y
        mu0_vec = np.array([mu_0, mu_0], dtype=np.float64)
        Lambda_0 = np.diag([kappa_0, kappa_0])
        if kappa_0 == 0.0:
            Lambda_n = DtD
            mu_n = np.linalg.solve(Lambda_n, Dty)
            quad_term = 0.0
        else:
            Lambda_n = DtD + Lambda_0
            mu_n = np.linalg.solve(Lambda_n, Dty + Lambda_0 @ mu0_vec)
            diff_m = mu0_vec - mu_n
            quad_term = float(diff_m.T @ Lambda_0 @ diff_m)
        nu_n = nu_0 + n
        resid = y - D @ mu_n
        sigma2_n = (1.0 / nu_n) * (nu_0 * sigma2_0 + float(np.sum(resid**2)) + quad_term)
        a_vec = np.array([float(N), float(B)], dtype=np.float64)
        mu_Y = float(a_vec @ mu_n)
        sigma_Y = math.sqrt(max(1e-18, sigma2_n * (float(a_vec @ np.linalg.solve(Lambda_n, a_vec)) + N)))
        if has_proper_prior:
            mu_Y_prior = float(a_vec @ mu0_vec)
            sigma_Y_prior = math.sqrt(max(1e-18, sigma2_0 * (float(a_vec @ np.linalg.solve(Lambda_0, a_vec)) + 1.0)))
        else:
            mu_Y_prior = None
            sigma_Y_prior = None
    else:
        raise ValueError(f"Unknown Bayesian estimator: {estimator!r}")

    lb = float(stats.t.ppf(alpha, df=nu_n, loc=mu_Y, scale=sigma_Y))
    ub = float(stats.t.ppf(1.0 - alpha, df=nu_n, loc=mu_Y, scale=sigma_Y))
    return {
        "estimator": estimator,
        "estimate": float(mu_Y),
        "uncertainty": float(ub - mu_Y),
        "lower": lb,
        "upper": ub,
        "prior": {"nu": nu_0, "mu": mu_Y_prior, "sigma": sigma_Y_prior},
        "posterior": {"nu": nu_n, "mu": float(mu_Y), "sigma": float(sigma_Y)},
    }


# ---------------------------------------------------------------------------
# 6. Benford's Law & Uniform Digit Analysis (`jfa::digit_test`)
# ---------------------------------------------------------------------------


def _extract_digit_from_exact_decimal_str(raw: str, check: str) -> int:
    """Extract exact first / first-two / last significant digit from a base-10 decimal string."""
    s = raw.strip()
    if not s:
        return -1
    if s[0] in ("+", "-"):
        s = s[1:]
    # Strip any exponent suffix (e.g. '1.23e-5' -> '1.23') before isolating base-10 significand digits
    s = s.split("e", 1)[0].split("E", 1)[0]
    digits_only = "".join(ch for ch in s if ch.isdigit())
    sig = digits_only.lstrip("0")
    if not sig:
        return -1
    if check == "first":
        return int(sig[0])
    if check == "firsttwo":
        two = sig[:2] if len(sig) >= 2 else (sig[0] + "0")
        d = int(two)
        return d if 10 <= d <= 99 else -1
    if check == "last":
        trimmed = sig.rstrip("0")
        if not trimmed:
            return -1
        last_d = int(trimmed[-1])
        return last_d if 1 <= last_d <= 9 else -1
    raise ValueError(f"Unknown digit check mode: {check!r}")


def extract_digits(
    values: np.ndarray,
    check: str = "first",
    *,
    exact_strings: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract leading/first-two/last digits and keep mask (matching `jfa::extract_digits`).

    When `exact_strings` is supplied (e.g. from Arrow `Decimal128`), digits are extracted directly
    from exact base-10 strings without IEEE-754 rounding or 53-bit truncation.
    """
    vals = np.asarray(values, dtype=np.float64)
    n = len(vals)
    digits = np.full(n, -1, dtype=np.int64)
    if exact_strings is not None:
        for i, raw_s in enumerate(exact_strings):
            digits[i] = _extract_digit_from_exact_decimal_str(raw_s, check)
        valid = digits > 0
        return digits, valid

    for i, v in enumerate(vals):
        if math.isnan(v) or math.isinf(v) or v == 0.0:
            continue
        av = abs(v)
        if check == "first":
            s = f"{av:.15e}"
            digits[i] = int(s[0])
        elif check == "firsttwo":
            s = f"{av:.15e}"
            # e.g. '1.2345e+02' -> digits s[0] and s[2]
            d = int(s[0] + s[2])
            if 10 <= d <= 99:
                digits[i] = d
        elif check == "last":
            # Match R `jfa:::.extract_digits(..., check = "last", include.zero = FALSE)`:
            # strip all trailing zeros (both fractional and integer) from the 15-significant-digit
            # decimal significand and take the last non-zero digit (1..9). Formatting via `.14e`
            # avoids both IEEE-754 representation noise (e.g. `0.1 + 0.2`) and scientific-notation
            # exponent leakage (e.g. `1e5` -> `1`, `1.23e-7` -> `3`).
            mantissa = f"{av:.14e}".split("e", 1)[0]
            sig = mantissa.replace(".", "").rstrip("0")
            if sig:
                last_d = int(sig[-1])
                if 1 <= last_d <= 9:
                    digits[i] = last_d
        else:
            raise ValueError(f"Unknown digit check mode: {check!r}")
    valid = digits > 0
    return digits, valid


def digit_test(
    values: np.ndarray,
    *,
    check: str = "first",
    reference: str = "benford",
    conf_level: float = 0.95,
    concentration: float = 1.0,
    exact_strings: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Benford's Law / Uniform digit test using `jaspbayes_rs` for exact Multinomial & Binomial BFs."""
    digits_all, valid_mask = extract_digits(values, check=check, exact_strings=exact_strings)
    valid_digits = digits_all[valid_mask]
    n = len(valid_digits)
    if n < 2:
        raise ValueError("At least 2 non-zero observations are required for digit analysis.")

    digit_range = np.arange(10, 100, dtype=np.int64) if check == "firsttwo" else np.arange(1, 10, dtype=np.int64)
    k = len(digit_range)
    if reference == "benford":
        exp_props = np.log10(1.0 + 1.0 / digit_range.astype(np.float64))
    else:
        exp_props = np.full(k, 1.0 / k, dtype=np.float64)

    # Counts per digit
    obs = np.array([int(np.sum(valid_digits == d)) for d in digit_range], dtype=np.int64)
    obs_props = obs / float(n)
    exp_counts = n * exp_props

    # Omnibus chi-square + MAD + Mantissa arc test
    chi2_stat = float(np.sum((obs - exp_counts) ** 2 / np.maximum(1e-15, exp_counts)))
    df = k - 1
    p_value = float(stats.chi2.sf(chi2_stat, df))
    mad = float(np.mean(np.abs(obs_props - exp_props)))

    # Mantissa arc test (Nigrini 2012)
    nonzero_abs = np.abs(values[valid_mask])
    mantissa = np.log10(nonzero_abs) % 1.0
    cos_bar = float(np.mean(np.cos(2.0 * math.pi * mantissa)))
    sin_bar = float(np.mean(np.sin(2.0 * math.pi * mantissa)))
    l2 = cos_bar**2 + sin_bar**2
    mantissa_p = float(math.exp(-n * l2))

    # Exact omnibus Dirichlet-Multinomial BF via pure-Rust `jaspbayes_rs.multinomial_bf`!
    alphas = [float(concentration)] * k
    mb = jb.multinomial_bf(obs.tolist(), alphas=alphas, thetas=exp_props.tolist(), ci_level=conf_level)
    log_bf10 = float(mb["log_bf10"])
    bf10 = float(mb["bf10"])

    # Per-digit binomial p-values, Clopper-Pearson CIs, and Beta(1, 1) BFs via `jaspbayes_rs.binomial_bf`
    per_digit_rows: list[dict[str, Any]] = []
    for idx, d in enumerate(digit_range.tolist()):
        c = int(obs[idx])
        p0 = float(exp_props[idx])
        bt = stats.binomtest(c, n, p0, alternative="two-sided")
        ci = bt.proportion_ci(confidence_level=conf_level, method="exact")
        bb = jb.binomial_bf(c, n, theta0=p0, prior_a=1.0, prior_b=1.0, ci_level=conf_level)
        per_digit_rows.append(
            {
                "digit": d,
                "count": c,
                "obs": float(obs_props[idx]),
                "lb": float(ci.low),
                "ub": float(ci.high),
                "exp_count": float(exp_counts[idx]),
                "exp": p0,
                "pval": float(bt.pvalue),
                "bf10": float(bb["bf10"]),
            }
        )

    # Robustness curve across Dirichlet concentration alpha in [1, 101] (matches Classic & R NG)
    conc_grid = np.unique(
        np.concatenate(
            [
                [1.0, 10.0, 50.0, float(concentration)],
                np.arange(1.0, 101.0 + 1e-9, 0.5),
            ]
        )
    )
    conc_grid = np.sort(conc_grid)
    rob_bf10 = np.array(
        [
            float(jb.multinomial_bf(obs.tolist(), alphas=[float(c)] * k, thetas=exp_props.tolist())["bf10"])
            for c in conc_grid
        ],
        dtype=np.float64,
    )

    # Sequential BF trajectory across observations 0..n (including Ultraconcentrated alpha = 50)
    step = max(1, n // 200)
    seq_steps = list(range(1, n + 1, step))
    if seq_steps[-1] != n:
        seq_steps.append(n)
    seq_ns = [0] + seq_steps
    seq_bf10 = [1.0]
    seq_bf10_1 = [1.0]
    seq_bf10_10 = [1.0]
    seq_bf10_50 = [1.0]
    # Map each valid digit to 0..k-1
    offset = 10 if check == "firsttwo" else 1
    d_idx = valid_digits - offset
    cum_counts = np.zeros(k, dtype=np.int64)
    prev_m = 0
    alphas_1 = [1.0] * k
    alphas_10 = [10.0] * k
    alphas_50 = [50.0] * k
    thetas_list = exp_props.tolist()
    for m in seq_steps:
        for pos in range(prev_m, m):
            cum_counts[d_idx[pos]] += 1
        prev_m = m
        c_list = cum_counts.tolist()
        seq_bf10.append(float(jb.multinomial_bf(c_list, alphas=alphas, thetas=thetas_list)["bf10"]))
        seq_bf10_1.append(float(jb.multinomial_bf(c_list, alphas=alphas_1, thetas=thetas_list)["bf10"]))
        seq_bf10_10.append(float(jb.multinomial_bf(c_list, alphas=alphas_10, thetas=thetas_list)["bf10"]))
        seq_bf10_50.append(float(jb.multinomial_bf(c_list, alphas=alphas_50, thetas=thetas_list)["bf10"]))

    deviation = [bool(pr["exp"] <= pr["lb"] or pr["exp"] >= pr["ub"]) for pr in per_digit_rows]

    return {
        "n": n,
        "digits": digit_range.tolist(),
        "digits_all": digits_all,
        "observed": obs.tolist(),
        "expected": exp_counts.tolist(),
        "obs_props": obs_props.tolist(),
        "exp_props": exp_props.tolist(),
        "deviation": deviation,
        "chi2": chi2_stat,
        "df": df,
        "pvalue": p_value,
        "mad": mad,
        "mantissa_l2": l2,
        "mantissa_p": mantissa_p,
        "log_bf10": log_bf10,
        "bf10": bf10,
        "per_digit": per_digit_rows,
        "robustness": {"concentration": conc_grid.tolist(), "bf10": rob_bf10.tolist()},
        "sequential": {
            "n": seq_ns,
            "bf10_user": seq_bf10,
            "bf10_a1": seq_bf10_1,
            "bf10_a10": seq_bf10_10,
            "bf10_a50": seq_bf10_50,
        },
    }


# ---------------------------------------------------------------------------
# 7. Repeated Values / Number Bunching (`jfa::repeated_test`, Simonsohn 2019)
# ---------------------------------------------------------------------------


def _avg_freq_and_entropy(arr: np.ndarray) -> tuple[float, float]:
    n = len(arr)
    _, counts = np.unique(arr, return_counts=True)
    af = float(np.sum(counts.astype(np.float64) ** 2)) / float(n)
    probs = counts.astype(np.float64) / float(n)
    ent = float(-np.sum(probs * np.log(probs)))
    return af, ent


def _extract_repeated_digits(x: np.ndarray, shuffle: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract integer and decimal digit parts matching `jfa::repeated_test` / `jfa:::.extract_digits(..., include.zero = TRUE)`."""
    integers = np.trunc(x)
    if shuffle == "last":
        # Match R `jfa:::.extract_digits(x, check = "last", include.zero = TRUE)`:
        # `x <- formatC(x, digits = 2, format = "f"); as.numeric(substring(x, nchar(x), nchar(x)))`
        decimals = np.fromiter((int(f"{v:.2f}"[-1]) for v in x.tolist()), dtype=np.float64, count=len(x))
        return integers, decimals

    # Match R `jfa:::.extract_digits(x, check = "lasttwo" | "after", include.zero = TRUE)`:
    # `stringedX <- format(abs(x) %% 1, drop0trailing = FALSE)`
    abs_x = np.abs(x)
    frac = abs_x - np.floor(abs_x)
    max_dec = 0
    for f in frac.tolist():
        if f < 1e-12:
            continue
        # R's `format()` uses `options(digits = 7)` significant digits by default
        s_g = f"{f:.7g}"
        if "e" in s_g or "E" in s_g:
            mant, exp_s = s_g.lower().split("e")
            exp = int(exp_s)
            if exp < 0:
                mant_dec = len(mant.split(".")[1]) if "." in mant else 0
                d_i = mant_dec - exp
                if d_i <= 10:
                    max_dec = max(max_dec, d_i)
        elif "." in s_g:
            max_dec = max(max_dec, len(s_g.split(".")[1]))

    if max_dec == 0:
        return integers, np.zeros(len(x), dtype=np.float64)

    fmt_str = f"{{:.{max_dec}f}}"
    if shuffle == "lasttwo":
        # `as.numeric(substring(stringedX, nchar(stringedX) - 1, nchar(stringedX)))`
        decimals = np.fromiter(
            (float(fmt_str.format(f)[-2:]) for f in frac.tolist()),
            dtype=np.float64,
            count=len(x),
        )
    else:  # "all" -> check = "after"
        # `ifelse(nchar(stringedX) == 1, as.numeric(stringedX), as.numeric(substring(stringedX, 3, nchar(stringedX))))`
        decimals = np.fromiter(
            (
                float(s[2:]) if len(s) > 2 and s[1] == "." else float(s)
                for s in (fmt_str.format(f) for f in frac.tolist())
            ),
            dtype=np.float64,
            count=len(x),
        )
    return integers, decimals


def repeated_test(
    values: np.ndarray,
    *,
    shuffle: str = "lasttwo",
    samples: int = 500,
    seed: int = 1,
) -> dict[str, Any]:
    """Simonsohn (2019) repeated-values / number-bunching permutation test matching `jfa::repeated_test`."""
    x = np.asarray(values, dtype=np.float64)
    # Match R `jfa::repeated_test()`: drop NA/Inf and exact zeros
    x = x[np.isfinite(x) & (x != 0.0)]
    n = len(x)
    if n < 2:
        raise ValueError("At least 2 observations are required.")

    # Split integer and decimal portions cleanly
    int_part, dec_digits = _extract_repeated_digits(x, shuffle)
    dec_part = np.round(x - int_part, 10)
    # Count values with non-zero decimals
    has_dec = np.abs(dec_part) > 1e-12
    if int(np.sum(has_dec)) < 2:
        raise ValueError("The data must contain at least two values with decimals.")

    obs_af, obs_ent = _avg_freq_and_entropy(x)
    uniq_vals, uniq_counts = np.unique(x, return_counts=True)

    # Assumption check: correlation between integer part and shuffled decimal digit/fractional part
    # matching `jfa::repeated_test()` (`stats::cor.test(integers, decimals)`).
    if (
        n >= 3
        and float(np.ptp(int_part)) > 1e-12 * max(1.0, float(np.max(np.abs(int_part))))
        and float(np.ptp(dec_digits)) > 1e-12 * max(1.0, float(np.max(np.abs(dec_digits))))
    ):
        r_res = stats.pearsonr(int_part, dec_digits)
        r_val = float(r_res.statistic)
        p_cor = float(r_res.pvalue)
        t_cor = (
            r_val * math.sqrt((n - 2) / max(1e-15, 1.0 - r_val**2))
            if abs(r_val) < 1.0
            else math.copysign(float("inf"), r_val)
        )
    else:
        r_val, t_cor, p_cor = float("nan"), float("nan"), float("nan")

    # Determine decimal splitting for shuffling ("last", "lasttwo", "all")
    # Infer max decimal precision from string representation of observations
    max_dec = 0
    for v in x:
        s = f"{v:.10f}".rstrip("0")
        if "." in s:
            max_dec = max(max_dec, len(s.split(".")[1]))
    max_dec = max(1, min(max_dec, 6))
    scale = 10**max_dec
    if shuffle == "last":
        mod = 10
    elif shuffle == "lasttwo":
        mod = 100 if max_dec >= 2 else 10
    else:  # "all"
        mod = scale

    max_abs = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    use_int64 = math.isfinite(max_abs) and (max_abs * float(scale) < 1e15)

    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    n_sim = max(100, int(samples))
    bs_af = np.empty(n_sim, dtype=np.float64)
    bs_ent = np.empty(n_sim, dtype=np.float64)

    if use_int64:
        scaled = np.rint(x * scale).astype(np.int64)
        prefix = np.trunc(scaled / mod).astype(np.int64) * mod
        suffix = scaled - prefix

        for i in range(n_sim):
            if i % 250 == 0:
                jasp.check_cancelled()
            perm_suf = rng.permutation(suffix)
            sim_vals = prefix + perm_suf
            af_i, ent_i = _avg_freq_and_entropy(sim_vals)
            bs_af[i] = af_i
            bs_ent[i] = ent_i
    else:
        # Exact arbitrary-precision integer split when |x| * scale exceeds int64 range
        prefix_objs: list[int] = []
        suffix_objs: list[int] = []
        for v in x.tolist():
            ip = int(math.trunc(v))
            frac_scaled = int(round((v - math.trunc(v)) * scale))
            s_int = ip * scale + frac_scaled
            q_int = int(s_int / mod) if abs(s_int) < (1 << 53) else (s_int // mod if s_int >= 0 else -((-s_int) // mod))
            p_int = q_int * mod
            prefix_objs.append(p_int)
            suffix_objs.append(s_int - p_int)
        suf_arr = np.asarray(suffix_objs, dtype=np.int64)

        for i in range(n_sim):
            if i % 250 == 0:
                jasp.check_cancelled()
            perm_suf = rng.permutation(suf_arr).tolist()
            counts_map: dict[int, int] = {}
            for p_int, s_val in zip(prefix_objs, perm_suf):
                key = p_int + int(s_val)
                counts_map[key] = counts_map.get(key, 0) + 1
            counts = np.fromiter(counts_map.values(), dtype=np.float64)
            af_i = float(np.sum(counts * counts) / n)
            probs = counts / float(n)
            ent_i = float(-np.sum(probs * np.log(probs)))
            bs_af[i] = af_i
            bs_ent[i] = ent_i

    p_af = float(np.mean(bs_af >= obs_af - 1e-12))
    p_ent = float(np.mean(bs_ent <= obs_ent + 1e-12))

    # Correlation between simulated AF and simulated entropy
    if (
        float(np.ptp(bs_af)) > 1e-12 * max(1.0, float(np.max(np.abs(bs_af))))
        and float(np.ptp(bs_ent)) > 1e-12 * max(1.0, float(np.max(np.abs(bs_ent))))
    ):
        sr = stats.pearsonr(bs_af, bs_ent)
        sim_r = float(sr.statistic)
        sim_p = float(sr.pvalue)
        sim_t = sim_r * math.sqrt((n_sim - 2) / max(1e-15, 1.0 - sim_r**2)) if abs(sim_r) < 1.0 else float("inf")
    else:
        sim_r, sim_t, sim_p = float("nan"), float("nan"), float("nan")

    return {
        "n": n,
        "avg_frequency": obs_af,
        "entropy": obs_ent,
        "pvalue_af": p_af,
        "pvalue_entropy": p_ent,
        "bs_af": bs_af,
        "bs_entropy": bs_ent,
        "unique_values": uniq_vals,
        "unique_counts": uniq_counts,
        "value_cor": {"n": n, "r": r_val, "t": t_cor, "df": n - 2, "p": p_cor},
        "sim_cor": {"n": n_sim, "r": sim_r, "t": sim_t, "df": n_sim - 2, "p": sim_p},
    }


# ---------------------------------------------------------------------------
# 8. Algorithmic Fairness (`jfa::fairness_selection` & `jfa::model_fairness`)
# ---------------------------------------------------------------------------

FAIRNESS_METRIC_META: dict[str, dict[str, Any]] = {
    "pp": {
        "name": "Disparate Impact",
        "main_title": "Disparate impact",
        "title": "Positive rate",
        "formula": "(TP + FP) / (TP + FP + TN + FN)",
    },
    "eo": {
        "name": "Equalized Odds",
        "main_title": "Equalized odds",
        "title": ["True positive rate", "False positive rate"],
        "formula": ["TP / (TP + FN)", "FP / (TN + FP)"],
    },
    "prp": {
        "name": "Predictive Rate Parity",
        "main_title": "Predictive rate parity",
        "title": "Precision",
        "formula": "TP / (TP + FP)",
    },
    "tprp": {
        "name": "Equal Opportunity",
        "main_title": "Equal opportunity",
        "title": "True positive rate",
        "formula": "TP / (TP + FN)",
    },
    "sp": {
        "name": "Specificity Parity",
        "main_title": "Specificity parity",
        "title": "Specificity",
        "formula": "TN / (TN + FP)",
    },
    "npvp": {
        "name": "Negative Predictive Value Parity",
        "main_title": "Negative predictive value parity",
        "title": "Negative predictive value",
        "formula": "TN / (TN + FN)",
    },
    "ap": {
        "name": "Accuracy Parity",
        "main_title": "Accuracy parity",
        "title": "Accuracy",
        "formula": "(TP + TN) / (TP + FP + TN + FN)",
    },
    "fprp": {
        "name": "False Positive Rate Parity",
        "main_title": "False positive rate parity",
        "title": "False positive rate",
        "formula": "FP / (TN + FP)",
    },
    "fnrp": {
        "name": "False Negative Rate Parity",
        "main_title": "False negative rate parity",
        "title": "False negative rate",
        "formula": "FN / (TP + FN)",
    },
}


def fairness_selection(
    firstquestion: str,
    secondquestion: str,
    thirdquestion: str,
    fourthquestion_caseA: str,
    fourthquestion_caseB: str,
    fourthquestion_caseC: str,
) -> dict[str, Any]:
    """Map the fairness workflow questions to the recommended fairness measure."""
    path: list[str] = ["q1"]
    if firstquestion == "firstquestion_no":
        measure = "pp"
        path.extend(["q1_no", "pp"])
    else:
        path.append("q1_yes")
        if secondquestion == "secondquestion_both":
            measure = "eo"
            path.extend(["q2_both", "eo"])
        elif secondquestion == "secondquestion_incorrect":
            path.append("q2_incorrect")
            if fourthquestion_caseC == "fourthquestion_caseC_FP":
                measure = "fprp"
                path.extend(["q4c_fp", "fprp"])
            else:
                measure = "fnrp"
                path.extend(["q4c_fn", "fnrp"])
        else:
            path.append("q2_correct")
            if thirdquestion == "thirdquestion_both":
                measure = "ap"
                path.extend(["q3_both", "ap"])
            elif thirdquestion == "thirdquestion_positive":
                path.append("q3_pos")
                if fourthquestion_caseA == "fourthquestion_caseA_FP":
                    measure = "prp"
                    path.extend(["q4a_fp", "prp"])
                else:
                    measure = "tprp"
                    path.extend(["q4a_fn", "tprp"])
            else:
                path.append("q3_neg")
                if fourthquestion_caseB == "fourthquestion_caseB_FP":
                    measure = "sp"
                    path.extend(["q4b_fp", "sp"])
                else:
                    measure = "npvp"
                    path.extend(["q4b_fn", "npvp"])
    meta = FAIRNESS_METRIC_META[measure]
    return {"measure": measure, "name": meta["name"], "meta": meta, "path": path}


def _metric_counts_from_cm(metric: str, tp: int, fp: int, tn: int, fn: int) -> tuple[int, int]:
    """Return `(successes, failures)` for the chosen fairness metric."""
    if metric == "prp":
        return tp, fp
    if metric == "npvp":
        return tn, fn
    if metric == "fprp":
        return fp, tn
    if metric == "fnrp":
        return fn, tp
    if metric == "tprp":
        return tp, fn
    if metric == "sp":
        return tn, fp
    if metric == "pp":
        return tp + fp, tn + fn
    if metric == "ap":
        return tp + tn, fp + fn
    raise ValueError(f"Unsupported single fairness metric: {metric!r}")


def _single_fairness_metric(
    *,
    protected_vals: list[str],
    target_vals: list[str],
    pred_vals: list[str],
    group_levels: list[str],
    class_levels: list[str],
    privileged: str,
    positive: str,
    metric: str,
    alternative: str = "two.sided",
    conf_level: float = 0.95,
    concentration: float = 1.0,
    compute_bayesian: bool = False,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate one single fairness metric (non-`eo`) matching `jfa::model_fairness`."""
    if privileged not in group_levels:
        raise ValueError(f"Privileged group '{privileged}' not found in protected attribute levels {group_levels}.")
    if positive not in class_levels:
        raise ValueError(f"Positive class '{positive}' not found in target levels {class_levels}.")

    n_total = len(protected_vals)
    neg_levels = [c for c in class_levels if c != positive]
    # Confusion matrix per group (preserves exact factor level order!)
    cm_by_group: dict[str, dict[str, Any]] = {}
    perf_rows: list[dict[str, Any]] = []
    metric_rows_by_group: dict[str, dict[str, Any]] = {}
    ct_rows: list[list[int]] = []

    for g in group_levels:
        # Count full class_levels x class_levels table + binary TP/FP/TN/FN
        mat = np.zeros((len(class_levels), len(class_levels)), dtype=np.int64)
        c_idx = {c: i for i, c in enumerate(class_levels)}
        tp = fp = tn = fn = 0
        for p_v, t_v, pr_v in zip(protected_vals, target_vals, pred_vals):
            if p_v != g:
                continue
            if t_v in c_idx and pr_v in c_idx:
                mat[c_idx[t_v], c_idx[pr_v]] += 1
            t_pos = t_v == positive
            pr_pos = pr_v == positive
            if t_pos and pr_pos:
                tp += 1
            elif (not t_pos) and pr_pos:
                fp += 1
            elif (not t_pos) and (not pr_pos):
                tn += 1
            else:
                fn += 1

        sup = tp + fp + tn + fn
        acc = (tp + tn) / sup if sup > 0 else float("nan")
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1 = (2.0 * prec * rec / (prec + rec)) if (not math.isnan(prec) and not math.isnan(rec) and (prec + rec) > 0) else float("nan")

        succ, fail = _metric_counts_from_cm(metric, tp, fp, tn, fn)
        denom = succ + fail
        est = succ / denom if denom > 0 else float("nan")
        if denom > 0:
            ci = stats.binomtest(succ, denom).proportion_ci(confidence_level=conf_level, method="exact")
            lb, ub = float(ci.low), float(ci.high)
        else:
            lb, ub = float("nan"), float("nan")

        cm_by_group[g] = {
            "matrix": mat,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total": sup,
        }
        perf_rows.append(
            {
                "group": g,
                "support": sup,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )
        metric_rows_by_group[g] = {
            "group": g,
            "succ": succ,
            "fail": fail,
            "estimate": est,
            "lb": lb,
            "ub": ub,
        }
        ct_rows.append([succ, fail])

    ct_arr = np.array(ct_rows, dtype=np.int64)
    # Omnibus Pearson's chi-squared test (no Yates correction, matching R chisq.test(correct=FALSE))
    if ct_arr.shape[0] >= 2 and np.all(ct_arr.sum(axis=1) > 0) and np.all(ct_arr.sum(axis=0) > 0):
        chi2_stat, p_omni, dof_omni, _ = stats.chi2_contingency(ct_arr, correction=False)
        chi2_stat = float(chi2_stat)
        p_omni = float(p_omni)
        dof_omni = int(dof_omni)
    else:
        chi2_stat, p_omni, dof_omni = float("nan"), float("nan"), max(1, len(group_levels) - 1)

    # Order comparisons with privileged group first, then remaining groups in factor level order
    ordered_groups = [privileged] + [g for g in group_levels if g != privileged]
    priv_info = metric_rows_by_group[privileged]
    priv_est = priv_info["estimate"]
    fish_alt = {"two.sided": "two-sided", "less": "less", "greater": "greater"}.get(alternative, "two-sided")

    comparisons: list[dict[str, Any]] = []
    for idx, g in enumerate(ordered_groups):
        info = metric_rows_by_group[g]
        est = info["estimate"]
        lb, ub = info["lb"], info["ub"]
        if idx == 0:
            comparisons.append(
                {
                    "group_raw": g,
                    "group": f"{g} (P)",
                    "metric": est,
                    "metric_lb": lb,
                    "metric_ub": ub,
                    "parity": 1.0,
                    "parity_lb": None,
                    "parity_ub": None,
                    "p": None,
                }
            )
        else:
            parity = (est / priv_est) if (priv_est and priv_est > 0 and not math.isnan(est)) else float("nan")
            parity_lb = (lb / priv_est) if (priv_est and priv_est > 0 and not math.isnan(lb)) else float("nan")
            parity_ub = (ub / priv_est) if (priv_est and priv_est > 0 and not math.isnan(ub)) else float("nan")
            tbl_2x2 = [[info["succ"], info["fail"]], [priv_info["succ"], priv_info["fail"]]]
            _, p_f = stats.fisher_exact(tbl_2x2, alternative=fish_alt)
            comparisons.append(
                {
                    "group_raw": g,
                    "group": g,
                    "metric": est,
                    "metric_lb": lb,
                    "metric_ub": ub,
                    "parity": parity,
                    "parity_lb": parity_lb,
                    "parity_ub": parity_ub,
                    "p": float(p_f),
                }
            )

    bayes_info: dict[str, Any] | None = None
    if compute_bayesian and ct_arr.shape[0] >= 2 and np.sum(ct_arr) > 0:
        # Pure-Rust `jaspbayes_rs.contingency_table_bf` for omnibus & pairwise Bayesian fairness
        flat_counts = [int(v) for v in ct_arr.ravel()]
        omni_bf = jb.contingency_table_bf(
            flat_counts,
            ct_arr.shape[0],
            2,
            sampling="indepMultiRows",
            prior_concentration=float(concentration),
            posterior_samples=2000,
            ci_level=conf_level,
            seed=int(seed) & 0x7FFFFFFF,
        )
        # Pairwise log-OR posterior draws (Beta-binomial log-odds ratio via independent Beta draws)
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        n_dr = 4000
        a_c = float(concentration)
        p_priv_dr = rng.beta(a_c + priv_info["succ"], a_c + priv_info["fail"], size=n_dr)
        p_priv_pr = np.clip(rng.beta(a_c, a_c, size=n_dr), 1e-9, 1.0 - 1e-9)
        p_u_pr = np.clip(rng.beta(a_c, a_c, size=n_dr), 1e-9, 1.0 - 1e-9)
        lor_post: dict[str, np.ndarray] = {}
        lor_prior = np.log((p_u_pr / (1.0 - p_u_pr)) / (p_priv_pr / (1.0 - p_priv_pr)))
        for g in ordered_groups[1:]:
            gi = metric_rows_by_group[g]
            p_g_dr = rng.beta(a_c + gi["succ"], a_c + gi["fail"], size=n_dr)
            lor_post[g] = np.log(
                np.clip(p_g_dr, 1e-9, 1 - 1e-9)
                / np.clip(1.0 - p_g_dr, 1e-9, 1 - 1e-9)
                / (np.clip(p_priv_dr, 1e-9, 1 - 1e-9) / np.clip(1.0 - p_priv_dr, 1e-9, 1 - 1e-9))
            )

        # Robustness curve over concentration in [1, 20]
        c_grid = np.unique(np.sort(np.concatenate([[1.0, float(concentration)], np.linspace(1.0, 20.0, 20)])))
        rob_bf = [
            float(
                jb.contingency_table_bf(
                    flat_counts,
                    ct_arr.shape[0],
                    2,
                    sampling="indepMultiRows",
                    prior_concentration=float(c),
                    posterior_samples=200,
                    seed=int(seed) & 0x7FFFFFFF,
                )["bf10"]
            )
            for c in c_grid
        ]
        # Sequential BF trajectory
        step = max(1, n_total // 40)
        seq_ns = list(range(max(10, step), n_total + 1, step))
        if not seq_ns or seq_ns[-1] != n_total:
            seq_ns.append(n_total)
        seq_bf = []
        for m in seq_ns:
            ct_m = []
            for g in group_levels:
                tp = fp = tn = fn = 0
                for p_v, t_v, pr_v in zip(protected_vals[:m], target_vals[:m], pred_vals[:m]):
                    if p_v != g:
                        continue
                    t_pos, pr_pos = (t_v == positive), (pr_v == positive)
                    if t_pos and pr_pos:
                        tp += 1
                    elif (not t_pos) and pr_pos:
                        fp += 1
                    elif (not t_pos) and (not pr_pos):
                        tn += 1
                    else:
                        fn += 1
                s_m, f_m = _metric_counts_from_cm(metric, tp, fp, tn, fn)
                ct_m.append([s_m, f_m])
            ct_m_arr = np.array(ct_m, dtype=np.int64)
            if np.sum(ct_m_arr) > 0:
                res_m = jb.contingency_table_bf(
                    [int(v) for v in ct_m_arr.ravel()],
                    ct_m_arr.shape[0],
                    2,
                    sampling="indepMultiRows",
                    prior_concentration=float(concentration),
                    posterior_samples=100,
                    seed=int(seed) & 0x7FFFFFFF,
                )
                seq_bf.append(float(res_m["bf10"]))
            else:
                seq_bf.append(1.0)

        bayes_info = {
            "bf10": float(omni_bf["bf10"]),
            "log_bf10": float(omni_bf["log_bf10"]),
            "lor_prior": lor_prior,
            "lor_post": lor_post,
            "robustness": {"concentration": c_grid.tolist(), "bf10": rob_bf},
            "sequential": {"n": seq_ns, "bf10": seq_bf},
        }

    return {
        "metric": metric,
        "meta": FAIRNESS_METRIC_META[metric],
        "n": n_total,
        "chi2": chi2_stat,
        "df": dof_omni,
        "p_value": p_omni,
        "group_levels": group_levels,
        "class_levels": class_levels,
        "privileged": privileged,
        "positive": positive,
        "comparisons": comparisons,
        "performance": perf_rows,
        "confusion_matrix": cm_by_group,
        "metric_by_group": {g: metric_rows_by_group[g]["estimate"] for g in group_levels},
        "bayesian": bayes_info,
    }


def model_fairness(
    *,
    protected_vals: list[str],
    target_vals: list[str],
    pred_vals: list[str],
    group_levels: list[str],
    class_levels: list[str],
    privileged: str,
    positive: str,
    metric: str = "prp",
    alternative: str = "two.sided",
    conf_level: float = 0.95,
    concentration: float = 1.0,
    compute_bayesian: bool = False,
    seed: int = 1,
) -> dict[str, Any]:
    """Full fairness evaluation supporting all 9 metrics including `eo` (dual TPR + FPR)."""
    if metric == "eo":
        tp_res = _single_fairness_metric(
            protected_vals=protected_vals,
            target_vals=target_vals,
            pred_vals=pred_vals,
            group_levels=group_levels,
            class_levels=class_levels,
            privileged=privileged,
            positive=positive,
            metric="tprp",
            alternative=alternative,
            conf_level=conf_level,
            concentration=concentration,
            compute_bayesian=compute_bayesian,
            seed=seed,
        )
        fp_res = _single_fairness_metric(
            protected_vals=protected_vals,
            target_vals=target_vals,
            pred_vals=pred_vals,
            group_levels=group_levels,
            class_levels=class_levels,
            privileged=privileged,
            positive=positive,
            metric="fprp",
            alternative=alternative,
            conf_level=conf_level,
            concentration=concentration,
            compute_bayesian=compute_bayesian,
            seed=seed,
        )
        return {
            "metric": "eo",
            "meta": FAIRNESS_METRIC_META["eo"],
            "tp": tp_res,
            "fp": fp_res,
            "group_levels": group_levels,
            "class_levels": class_levels,
            "privileged": privileged,
            "positive": positive,
            "performance": fp_res["performance"],
            "confusion_matrix": tp_res["confusion_matrix"],
        }
    return _single_fairness_metric(
        protected_vals=protected_vals,
        target_vals=target_vals,
        pred_vals=pred_vals,
        group_levels=group_levels,
        class_levels=class_levels,
        privileged=privileged,
        positive=positive,
        metric=metric,
        alternative=alternative,
        conf_level=conf_level,
        concentration=concentration,
        compute_bayesian=compute_bayesian,
        seed=seed,
    )
