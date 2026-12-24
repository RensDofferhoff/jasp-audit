"""Pydantic option models for the 7 Audit Sampling analyses.

Covers every QML control name across `auditClassicalPlanning`, `auditBayesianPlanning`,
`auditSelection`, `auditClassicalEvaluation`, `auditBayesianEvaluation`,
`auditClassicalWorkflow`, and `auditBayesianWorkflow` (with QML `{value, types}` unwrapping).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp

from ._common import coerce_percent_or_prop, coerce_prob, coerce_single_var, coerce_var_list, unwrap_qml


def _normalize_sampling_dict(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    d = dict(raw)
    # Single-variable QML envelopes
    for k in ("id", "values", "values.audit", "values_audit", "times", "rank", "stratum"):
        if k in d:
            d[k] = coerce_single_var(d[k])
    # Multi-variable QML envelope
    if "variables" in d:
        d["variables"] = coerce_var_list(d["variables"])
    # Confidence & percent fields
    for k, default in (
        ("conf_level", 0.95),
        ("tableAssumptionsConfidence", 0.95),
    ):
        if k in d:
            d[k] = coerce_prob(d[k], default=default)
    for k, default in (
        ("materiality_rel_val", 0.01),
        ("min_precision_rel_val", 0.02),
        ("expected_rel_val", 0.0),
        ("expected_pop_rate", 0.0),
        ("overallMaterialityPercentage", 0.01),
    ):
        if k in d:
            d[k] = coerce_percent_or_prop(d[k], default=default)
    # Also accept camelCase alias `exportSample` -> `export_sample`
    if "exportSample" in d and "export_sample" not in d:
        d["export_sample"] = bool(unwrap_qml(d["exportSample"]))
    if "indicatorName" in d and "name_indicator" not in d:
        d["name_indicator"] = str(unwrap_qml(d["indicatorName"]) or "")
    return d


class _BaseAuditSamplingOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_all(cls, data: Any) -> Any:
        return _normalize_sampling_dict(data)


class ClassicalPlanningOptions(_BaseAuditSamplingOptions):
    workflow: bool = False
    bayesian: bool = False
    separateMisstatement: bool = False
    prior_method: str = "arm"
    area: str = "less"

    # Sampling objectives
    materiality_test: bool = True
    materiality_type: str = "materiality_rel"
    materiality_rel_val: float = 0.01
    materiality_abs_val: float = 0.0
    min_precision_test: bool = False
    min_precision_rel_val: float = 0.02
    conf_level: float = 0.95

    # Expected errors
    expected_type: str = "expected_rel"
    expected_rel_val: float = 0.0
    expected_abs_val: float = 0.0

    # Population
    n_items: int = 0
    n_units: float = 0.0

    # Audit Risk Model
    ir: str = "high"
    irCustom: float = 1.0
    cr: str = "high"
    crCustom: float = 1.0
    car: str = "high"
    carCustom: float = 1.0

    # Display & Report
    explanatoryText: bool = True
    display: str = "number"
    tableBookDist: bool = False
    tablePrior: bool = False
    plotBookDist: bool = False
    plotSampleSizes: bool = False
    plotErrorDist: bool = False
    plotPrior: bool = False
    plotPriorWithPosterior: bool = True
    plotPriorPredictive: bool = False

    # Advanced
    likelihood: str = "binomial"
    by: int = 1
    max: int = 5000


class BayesianPlanningOptions(ClassicalPlanningOptions):
    bayesian: bool = True
    prior_method: str = "default"
    alpha: float = 1.0
    beta: float = 1.0
    n_prior: int = 1
    x_prior: float = 0.0
    expected_pop_rate: float = 0.0


class SelectionOptions(_BaseAuditSamplingOptions):
    workflow: bool = False

    id: str = ""
    values: str = jasp.Var(min_numeric_levels=1)
    rank: str = jasp.Var(min_numeric_levels=1)
    variables: list[str] = Field(default_factory=list)

    n: int = 0
    seed: int = 1
    randomize: bool = False
    units: str = "items"
    sampling_method: str = "interval"
    startMethod: str = "randomStart"
    start: int = 1

    explanatoryText: bool = True
    tableDescriptives: bool = False
    tableSample: bool = False
    tableSampleSort: bool = False
    tableSampleSortOrder: str = "descending"

    # NEO Dataset & Column Output controls (NO FileSelector / disk I/O!)
    name_indicator: str = ""
    export_sample: bool = False
    export_dataset_title: str = ""


class ClassicalEvaluationOptions(_BaseAuditSamplingOptions):
    workflow: bool = False
    bayesian: bool = False
    separateMisstatement: bool = False
    prior_method: str = "arm"
    by: int = 1
    max: int = 5000

    # Variables
    id: str = ""
    values: str = jasp.Var(min_numeric_levels=1)
    values_audit: str = Field(default="", alias="values.audit")
    times: str = ""
    stratum: str = ""

    # Objectives
    materiality_test: bool = True
    materiality_type: str = "materiality_rel"
    materiality_rel_val: float = 0.01
    materiality_abs_val: float = 0.0
    min_precision_test: bool = False
    min_precision_rel_val: float = 0.02
    conf_level: float = 0.95

    # Data Type & Summary stats
    dataType: str = "stats"
    n: int = 0
    x: float = 0.0

    # Population
    n_items: int = 0
    n_units: float = 0.0

    # ARM
    ir: str = "high"
    irCustom: float = 1.0
    cr: str = "high"
    crCustom: float = 1.0
    car: str = "high"
    carCustom: float = 1.0

    # Display & Report
    explanatoryText: bool = True
    display: str = "number"
    tableTaints: bool = False
    tablePriorPosterior: bool = False
    tableCorrections: bool = False
    tableAssumptions: bool = False
    tableAssumptionsConfidence: float = 0.95
    plotObjectives: bool = False
    plotEstimates: bool = False
    plotSequentialAnalysis: bool = False
    plotPosterior: bool = False
    plotPosteriorInfo: bool = True
    plotPosteriorPredictive: bool = False
    plotScatter: bool = False
    plotScatterCorrelation: bool = False
    plotScatterId: bool = False
    overallMateriality: bool = False
    overallMaterialityType: str = "overallMaterialityRelative"
    overallMaterialityPercentage: float = 0.01
    overallMaterialityAmount: float = 0.0

    # Method & Critical Items
    method: str = "binomial"
    lta: bool = True
    area: str = "less"
    critical_items: Any = None
    critical_negative: bool = True
    critical_name: str = ""
    critical_action: str = "inspect"


class BayesianEvaluationOptions(ClassicalEvaluationOptions):
    bayesian: bool = True
    prior_method: str = "default"
    alpha: float = 1.0
    beta: float = 1.0
    n_prior: int = 1
    x_prior: float = 0.0
    expected_type: str = "expected_rel"
    expected_rel_val: float = 0.0
    expected_abs_val: float = 0.0
    expected_pop_rate: float = 0.0

    # Algorithm / MCMC
    pooling: bool = False
    hurdle: bool = False
    warmup: int = 1000
    iter: int = 2000
    chains: int = 4
    mcmc_seed: int = Field(default=1, alias="mcmc.seed")


class ClassicalWorkflowOptions(ClassicalEvaluationOptions):
    workflow: bool = True
    bayesian: bool = False
    dataType: str = "data"
    prior_method: str = "arm"

    # Planning extras
    likelihood: str = "binomial"
    expected_type: str = "expected_rel"
    expected_rel_val: float = 0.0
    expected_abs_val: float = 0.0
    tableBookDist: bool = False
    tablePrior: bool = False
    plotBookDist: bool = False
    plotSampleSizes: bool = False
    plotErrorDist: bool = False
    plotPrior: bool = False
    plotPriorWithPosterior: bool = True
    plotPriorPredictive: bool = False

    # Workflow stage toggles
    samplingChecked: bool = False
    executionChecked: bool = False
    pasteVariables: bool = False
    evaluationChecked: bool = False

    # Selection stage
    add_sel_vars: bool = False
    rank: str = jasp.Var(min_numeric_levels=1)
    variables: list[str] = Field(default_factory=list)
    seed: int = 1
    randomize: bool = False
    units: str = "items"
    sampling_method: str = "interval"
    startMethod: str = "randomStart"
    start: int = 1
    tableDescriptives: bool = False
    tableSample: bool = False
    tableSampleSort: bool = False
    tableSampleSortOrder: str = "descending"

    # Execution stage
    annotation: str = "binary"
    indicator_col: str = "selected"
    variable_col: str = "auditResult"
    critical_name: str = "critical"
    performAudit: Any = None


class BayesianWorkflowOptions(ClassicalWorkflowOptions):
    bayesian: bool = True
    prior_method: str = "default"
    alpha: float = 1.0
    beta: float = 1.0
    n_prior: int = 1
    x_prior: float = 0.0
    expected_pop_rate: float = 0.0
    pooling: bool = False
    hurdle: bool = False
    warmup: int = 1000
    iter: int = 2000
    chains: int = 4
    mcmc_seed: int = Field(default=1, alias="mcmc.seed")
