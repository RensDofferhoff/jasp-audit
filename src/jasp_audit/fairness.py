"""Algorithmic Fairness Evaluation & Workflow analyses (`auditClassicalFairness`, `auditClassicalFairnessWorkflow`).

Preserves exact Arrow Dictionary / factor level ordering via `jasp.factor_levels()`,
supports all 9 fairness metrics (including dual-metric Equalized Odds `eo`),
and uses `jaspbayes_rs.contingency_table_bf` for Bayesian fairness plots.
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

import jasp

from ._common import audit_section, coerce_prob, coerce_single_var, display_col_name, format_pval_text, make_footnotes
from ._jfa_engine import FAIRNESS_METRIC_META, fairness_selection, model_fairness
from ._plots import (
    plot_bf_robustness_concentration,
    plot_fairness_parity,
    plot_fairness_posterior,
    plot_fairness_workflow,
    plot_sequential_bf,
)


class FairnessOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    workflow: bool = False
    target: str = jasp.Var(min_levels=2)
    predictions: str = jasp.Var(min_levels=2)
    protected: str = jasp.Var(min_levels=2)
    conf_level: float = 0.95
    metric: str = "prp"
    privileged: str = ""
    positive: str = ""
    alternative: str = "two.sided"
    bayesFactorType: str = "BF10"
    explanatoryText: bool = True

    comparisonsTable: bool = True
    performanceTable: bool = False
    confusionTable: bool = False
    confusionTableProportions: bool = False
    confusionTableTransposed: bool = False

    parityPlot: bool = False
    posteriorPlot: bool = False
    robustnessPlot: bool = False
    sequentialPlot: bool = False

    concentration: float = 1.0
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        d = dict(raw)
        for k in ("target", "predictions", "protected", "privileged", "positive", "metric"):
            if k in d:
                d[k] = coerce_single_var(d[k])
        if "conf_level" in d:
            d["conf_level"] = coerce_prob(d["conf_level"], default=0.95)
        return d


class FairnessWorkflowOptions(FairnessOptions):
    workflow: bool = True
    firstquestion: str = "firstquestion_no"
    secondquestion: str = "secondquestion_both"
    thirdquestion: str = "thirdquestion_both"
    fourthquestion_caseA: str = "fourthquestion_caseA_FP"
    fourthquestion_caseB: str = "fourthquestion_caseB_FP"
    fourthquestion_caseC: str = "fourthquestion_caseC_FP"
    workflowPlot: bool = False
    evaluationChecked: bool = False


_WORKFLOW_EXPLANATIONS: dict[str, str] = {
    "Disparate Impact": (
        "Definition: The algorithm is fair if its use results in the same positive rate (TP + FP) / N "
        "across privileged and unprivileged groups (often evaluated against the EEOC 80% rule)."
    ),
    "Equalized Odds": (
        "Definition: Equalized odds combines both the true positive rate TP / (TP + FN) and the "
        "false positive rate FP / (TN + FP) across privileged and unprivileged groups."
    ),
    "Predictive Rate Parity": (
        "Definition: Predictive rate parity is based on precision TP / (TP + FP), comparing how often "
        "positive predictions are correct across groups."
    ),
    "Equal Opportunity": (
        "Definition: Equal opportunity is based on the true positive rate TP / (TP + FN), comparing "
        "sensitivity across privileged and unprivileged groups."
    ),
    "Specificity Parity": (
        "Definition: Specificity parity is based on the true negative rate TN / (TN + FP) across groups."
    ),
    "Negative Predictive Value Parity": (
        "Definition: Negative predictive value parity is based on TN / (TN + FN) across groups."
    ),
    "Accuracy Parity": (
        "Definition: Accuracy parity compares overall classification accuracy (TP + TN) / N across groups."
    ),
    "False Positive Rate Parity": (
        "Definition: False positive rate parity compares FP / (TN + FP) across privileged and unprivileged groups."
    ),
    "False Negative Rate Parity": (
        "Definition: False negative rate parity compares FN / (TP + FN) across privileged and unprivileged groups."
    ),
}


@jasp.step(cache="auto", max_rows=500_000)
def _step_fairness(
    view: jasp.DatasetView,
    protected_col: str,
    target_col: str,
    pred_col: str,
    privileged: str,
    positive: str,
    metric: str,
    alternative: str,
    conf_level: float,
    concentration: float,
    compute_bayesian: bool,
    seed: int,
) -> dict[str, Any]:
    df = view.to_polars().drop_nulls([protected_col, target_col, pred_col])
    if df.height == 0:
        raise ValueError("No complete observations found for fairness analysis.")
    # Preserve exact factor level ordering via `jasp.factor_levels()`!
    group_levels = jasp.factor_levels(df[protected_col])
    target_levels = jasp.factor_levels(df[target_col])
    pred_levels = jasp.factor_levels(df[pred_col])
    class_levels = list(dict.fromkeys([*target_levels, *pred_levels]))

    return model_fairness(
        protected_vals=df[protected_col].cast(pl.Utf8).to_list(),
        target_vals=df[target_col].cast(pl.Utf8).to_list(),
        pred_vals=df[pred_col].cast(pl.Utf8).to_list(),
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


def _render_fairness_evaluation(
    report: jasp.Report,
    data: jasp.Dataset,
    opts: FairnessOptions,
    *,
    metric: str,
    section_id: str = "fairness",
    section_title: str = "Assessing Model Fairness",
) -> None:
    meta = FAIRNESS_METRIC_META.get(metric, FAIRNESS_METRIC_META["prp"])
    is_eo = metric == "eo"
    ready = bool(
        opts.protected
        and opts.target
        and opts.predictions
        and opts.privileged
        and opts.positive
        and opts.protected in data.columns
        and opts.target in data.columns
        and opts.predictions in data.columns
    )
    need_bayes = bool(opts.posteriorPlot or opts.robustnessPlot or opts.sequentialPlot)

    res: dict[str, Any] | None = None
    with audit_section(report, section_id, section_title) as sec:
        if ready:
            try:
                view = data.select(list(dict.fromkeys([opts.protected, opts.target, opts.predictions])))
                res = _step_fairness(
                    view,
                    opts.protected,
                    opts.target,
                    opts.predictions,
                    opts.privileged,
                    opts.positive,
                    metric,
                    opts.alternative,
                    float(opts.conf_level),
                    float(opts.concentration),
                    need_bayes,
                    int(opts.seed),
                )
            except Exception as exc:
                sec.diagnostic(level="error", code="fairness_error", message=str(exc))
                return

        prot_lbl = display_col_name(data, opts.protected)

        # Table 1: Omnibus Test
        omni_cols = [jasp.TableColumn(key="group", label="", type="string")]
        if is_eo:
            omni_cols.append(jasp.TableColumn(key="metric", label="Metric", type="string"))
        omni_cols.extend(
            [
                jasp.TableColumn(key="n", label="n", type="int"),
                jasp.TableColumn(key="value", label="X\u00b2", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
        )
        m_title_str = " and ".join(meta["title"]) if is_eo else str(meta["title"])
        omni_fns = [f"The null hypothesis specifies that the {m_title_str.lower()} is equal across protected groups."]
        omni_rows: list[dict[str, Any]] = []
        if not ready:
            if opts.protected and opts.target and opts.predictions and (not opts.privileged or not opts.positive):
                omni_fns.append("Please specify a privileged group and positive class to start the analysis.")
        elif res is not None:
            if is_eo:
                omni_rows.append(
                    {
                        "group": prot_lbl,
                        "metric": "True positive rate",
                        "n": res["tp"]["n"],
                        "value": res["tp"]["chi2"],
                        "df": res["tp"]["df"],
                        "p": res["tp"]["p_value"],
                    }
                )
                omni_rows.append(
                    {
                        "group": "",
                        "metric": "False positive rate",
                        "n": res["fp"]["n"],
                        "value": res["fp"]["chi2"],
                        "df": res["fp"]["df"],
                        "p": res["fp"]["p_value"],
                    }
                )
            else:
                omni_rows.append(
                    {
                        "group": prot_lbl,
                        "n": res["n"],
                        "value": res["chi2"],
                        "df": res["df"],
                        "p": res["p_value"],
                    }
                )
        sec.table(
            f"{section_id}_omnibus",
            f"Omnibus Test - {meta['main_title']}",
            columns=omni_cols,
            rows=omni_rows,
            footnotes=make_footnotes(omni_fns, prefix=f"{section_id}_omni_fn"),
        )

        # Table 2: Comparisons to Privileged (P) Group
        if opts.comparisonsTable:
            ci_pct = f"{opts.conf_level * 100:.0f}%"

            def _emit_comp_table(tid: str, ttitle: str, m_hdr: str, sub_res: dict[str, Any] | None, m_code: str) -> None:
                c_cols = [
                    jasp.TableColumn(key="group", label="", type="string"),
                    jasp.TableColumn(key="metric", label=m_hdr, type="number"),
                    jasp.TableColumn(key="metric_lb", label=f"{ci_pct} CI Lower", type="number"),
                    jasp.TableColumn(key="metric_ub", label=f"{ci_pct} CI Upper", type="number"),
                    jasp.TableColumn(key="parity", label="Parity", type="number"),
                    jasp.TableColumn(key="parity_lb", label=f"Parity {ci_pct} Lower", type="number"),
                    jasp.TableColumn(key="parity_ub", label=f"Parity {ci_pct} Upper", type="number"),
                    jasp.TableColumn(key="p", label="p", type="pvalue"),
                ]
                fns_c = [
                    f"Tests equality of {m_hdr.lower()} between each unprivileged group and the privileged (P) group.",
                    "p-values are uncorrected for multiple comparisons and based on Fisher's exact test.",
                ]
                if m_code == "pp":
                    fns_c.append("According to the 80% rule, parity < 0.80 indicates adverse impact.")
                rows_c = [
                    {
                        "group": r["group"],
                        "metric": r["metric"],
                        "metric_lb": r["metric_lb"],
                        "metric_ub": r["metric_ub"],
                        "parity": r["parity"],
                        "parity_lb": r["parity_lb"],
                        "parity_ub": r["parity_ub"],
                        "p": r["p"],
                    }
                    for r in (sub_res["comparisons"] if sub_res is not None else [])
                ]
                sec.table(tid, ttitle, columns=c_cols, rows=rows_c, footnotes=make_footnotes(fns_c, prefix=f"{tid}_fn"))

            if is_eo:
                _emit_comp_table(
                    f"{section_id}_comparisons_tpr",
                    "Comparisons to Privileged (P) Group - True Positive Rate",
                    "True positive rate",
                    res["tp"] if res else None,
                    "tprp",
                )
                _emit_comp_table(
                    f"{section_id}_comparisons_fpr",
                    "Comparisons to Privileged (P) Group - False Positive Rate",
                    "False positive rate",
                    res["fp"] if res else None,
                    "fprp",
                )
            else:
                _emit_comp_table(
                    f"{section_id}_comparisons",
                    "Comparisons to Privileged (P) Group",
                    str(meta["title"]),
                    res,
                    metric,
                )

        # Table 3: Model Performance
        if opts.performanceTable:
            sec.table(
                f"{section_id}_performance",
                "Model Performance",
                columns=[
                    jasp.TableColumn(key="group", label="", type="string"),
                    jasp.TableColumn(key="support", label="Support", type="int"),
                    jasp.TableColumn(key="accuracy", label="Accuracy", type="number"),
                    jasp.TableColumn(key="precision", label="Precision", type="number"),
                    jasp.TableColumn(key="recall", label="Recall", type="number"),
                    jasp.TableColumn(key="f1", label="F1 Score", type="number"),
                ],
                rows=res["performance"] if res is not None else [],
            )

        # Table 4: Confusion Matrix
        if opts.confusionTable and res is not None:
            cls_lvls = res["class_levels"]
            grp_lvls = res["group_levels"]
            cm_map = res["confusion_matrix"]
            prop_mode = opts.confusionTableProportions
            cell_t = "number" if prop_mode else "int"

            if not opts.confusionTableTransposed:
                cm_cols = [
                    jasp.TableColumn(key="group", label="", type="string"),
                    jasp.TableColumn(key="obs", label="Observed", type="string"),
                ]
                for i_c, c_lbl in enumerate(cls_lvls):
                    cm_cols.append(jasp.TableColumn(key=f"pred_{i_c}", label=f"Predicted: {c_lbl}", type=cell_t))
            else:
                cm_cols = [
                    jasp.TableColumn(key="group", label="", type="string"),
                    jasp.TableColumn(key="pred", label="Predicted", type="string"),
                ]
                for i_c, c_lbl in enumerate(cls_lvls):
                    cm_cols.append(jasp.TableColumn(key=f"obs_{i_c}", label=f"Observed: {c_lbl}", type=cell_t))

            if is_eo:
                cm_cols.append(jasp.TableColumn(key="fmetric", label="True positive rate", type="number"))
                cm_cols.append(jasp.TableColumn(key="smetric", label="False positive rate", type="number"))
            else:
                cm_cols.append(jasp.TableColumn(key="metric", label=str(meta["title"]), type="number"))

            cm_rows: list[dict[str, Any]] = []
            for g in grp_lvls:
                mat = cm_map[g]["matrix"]
                tot_g = float(cm_map[g]["total"])
                for r_i, r_lbl in enumerate(cls_lvls):
                    row_cm: dict[str, Any] = {"group": g if r_i == 0 else ""}
                    if not opts.confusionTableTransposed:
                        row_cm["obs"] = r_lbl
                        for c_i in range(len(cls_lvls)):
                            v = mat[r_i, c_i]
                            row_cm[f"pred_{c_i}"] = (float(v) / tot_g if tot_g > 0 else 0.0) if prop_mode else int(v)
                    else:
                        row_cm["pred"] = r_lbl
                        for c_i in range(len(cls_lvls)):
                            v = mat[c_i, r_i]
                            row_cm[f"obs_{c_i}"] = (float(v) / tot_g if tot_g > 0 else 0.0) if prop_mode else int(v)
                    if is_eo:
                        row_cm["fmetric"] = res["tp"]["metric_by_group"][g] if r_i == 0 else None
                        row_cm["smetric"] = res["fp"]["metric_by_group"][g] if r_i == 0 else None
                    else:
                        row_cm["metric"] = res["metric_by_group"][g] if r_i == 0 else None
                    cm_rows.append(row_cm)

            cm_fns = [
                f"Positive class is '{opts.positive}'. TP = positive correctly predicted, TN = negative correctly predicted."
            ]
            if is_eo:
                cm_fns.append(f"True positive rate = {meta['formula'][0]}; False positive rate = {meta['formula'][1]}.")
            else:
                cm_fns.append(f"{meta['title']} = {meta['formula']}.")
            sec.table(f"{section_id}_confusion", "Confusion Matrix", columns=cm_cols, rows=cm_rows, footnotes=make_footnotes(cm_fns, prefix=f"{section_id}_cm_fn"))

        # Plots
        if res is not None:
            if opts.parityPlot:
                if is_eo:
                    sec.plot(
                        f"{section_id}_parity_tpr",
                        "Parity Estimates Plot - True Positive Rate Parity",
                        plot_fairness_parity(
                            comparisons=res["tp"]["comparisons"],
                            metric_title="True positive rate",
                            privileged=opts.privileged,
                        ),
                    )
                    sec.plot(
                        f"{section_id}_parity_fpr",
                        "Parity Estimates Plot - False Positive Rate Parity",
                        plot_fairness_parity(
                            comparisons=res["fp"]["comparisons"],
                            metric_title="False positive rate",
                            privileged=opts.privileged,
                        ),
                    )
                else:
                    sec.plot(
                        f"{section_id}_parity",
                        "Parity Estimates Plot",
                        plot_fairness_parity(
                            comparisons=res["comparisons"],
                            metric_title=str(meta["title"]),
                            privileged=opts.privileged,
                            show_80_rule=(metric == "pp"),
                        ),
                    )

            bayes_sub = (res["tp"]["bayesian"] if is_eo else res["bayesian"]) if need_bayes else None
            if bayes_sub is not None:
                if opts.posteriorPlot and bayes_sub["lor_post"]:
                    sec.plot(
                        f"{section_id}_posterior",
                        "Prior and Posterior Distribution Plot",
                        plot_fairness_posterior(
                            lor_prior=bayes_sub["lor_prior"],
                            lor_post=bayes_sub["lor_post"],
                            privileged=opts.privileged,
                        ),
                    )
                if opts.robustnessPlot:
                    sec.plot(
                        f"{section_id}_robustness",
                        "Bayes Factor Robustness Plot",
                        plot_bf_robustness_concentration(
                            concentrations=bayes_sub["robustness"]["concentration"],
                            bf10_vals=bayes_sub["robustness"]["bf10"],
                            user_concentration=opts.concentration,
                            bf_type=opts.bayesFactorType,
                        ),
                    )
                if opts.sequentialPlot:
                    sec.plot(
                        f"{section_id}_sequential",
                        "Sequential Analysis Plot",
                        plot_sequential_bf(
                            n_vals=bayes_sub["sequential"]["n"],
                            bf_vals=bayes_sub["sequential"]["bf10"],
                            bf_type=opts.bayesFactorType,
                        ),
                    )

    if res is not None and opts.explanatoryText:
        alpha = 1.0 - opts.conf_level
        with audit_section(report, "conclusion", "Conclusion") as csec:
            if is_eo:
                p_a = res["tp"]["p_value"]
                p_b = res["fp"]["p_value"]
                rej = (not math.isnan(p_a) and p_a < alpha) or (not math.isnan(p_b) and p_b < alpha)
                csec.text(
                    "conclusion_text",
                    (
                        f"The p-values are {format_pval_text(p_a)} (TPR) and {format_pval_text(p_b)} (FPR). "
                        f"The null hypothesis of equal TPR and FPR across protected groups "
                        f"{'is rejected' if rej else 'is not rejected'}."
                    ),
                )
            else:
                pv = res["p_value"]
                rej = (not math.isnan(pv)) and pv < alpha
                csec.text(
                    "conclusion_text",
                    (
                        f"The p-value is {format_pval_text(pv)} and the null hypothesis of equal "
                        f"{str(meta['title']).lower()} across protected groups {'is rejected' if rej else 'is not rejected'}."
                    ),
                )


# ---------------------------------------------------------------------------
# Registered NEO Analyses
# ---------------------------------------------------------------------------


@jasp.analysis("auditClassicalFairness", options_model=FairnessOptions)
def run_classical_fairness(data: jasp.Dataset, opts: FairnessOptions) -> jasp.Report:
    report = jasp.Report()
    meta = FAIRNESS_METRIC_META.get(opts.metric, FAIRNESS_METRIC_META["prp"])
    if opts.explanatoryText:
        with audit_section(report, "procedure", "Procedure") as psec:
            alpha_pct = f"{(1.0 - opts.conf_level) * 100:.2f}%"
            psec.text(
                "procedure_text",
                (
                    f"This procedure evaluates algorithmic fairness using {meta['main_title'].lower()} at "
                    f"type-I error rate {alpha_pct}, comparing unprivileged groups against the privileged group "
                    f"({opts.privileged or '...'}) for the positive class ({opts.positive or '...'})."
                ),
            )
    _render_fairness_evaluation(report, data, opts, metric=opts.metric)
    return report


@jasp.analysis("auditClassicalFairnessWorkflow", options_model=FairnessWorkflowOptions)
def run_classical_fairness_workflow(data: jasp.Dataset, opts: FairnessWorkflowOptions) -> jasp.Report:
    report = jasp.Report()
    if opts.explanatoryText:
        with audit_section(report, "procedure", "Procedure") as psec:
            psec.text(
                "procedure_text",
                (
                    "The fairness decision-making workflow selects the most appropriate algorithmic fairness measure "
                    "based on domain questions and then evaluates model fairness across protected groups."
                ),
            )

    sel = fairness_selection(
        opts.firstquestion,
        opts.secondquestion,
        opts.thirdquestion,
        opts.fourthquestion_caseA,
        opts.fourthquestion_caseB,
        opts.fourthquestion_caseC,
    )

    with audit_section(report, "selection", "Selection") as ssec:
        msg = f"The most suitable fairness measure is {sel['name']}."
        if opts.explanatoryText:
            expl = _WORKFLOW_EXPLANATIONS.get(sel["name"], "")
            if expl:
                msg = f"{msg} {expl}"
        ssec.text("selected_fairness_measure", msg)
        if opts.workflowPlot:
            ssec.plot(
                "fairness_workflow_plot",
                "Decision-Making Workflow Plot",
                plot_fairness_workflow(sel["measure"], sel["path"]),
            )

    if opts.evaluationChecked:
        _render_fairness_evaluation(
            report,
            data,
            opts,
            metric=sel["measure"],
            section_id="evaluation",
            section_title="Evaluation",
        )
    return report
