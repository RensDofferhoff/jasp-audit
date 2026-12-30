"""Pydantic option models for the 7 Audit Sampling analyses.

Covers every QML control name across `auditClassicalPlanning`, `auditBayesianPlanning`,
`auditSelection`, `auditClassicalEvaluation`, `auditBayesianEvaluation`,
`auditClassicalWorkflow`, and `auditBayesianWorkflow` via `jasp.OptionsModel`.
"""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, Field

import jasp


class ClassicalPlanningOptions(jasp.OptionsModel):
    workflow: jasp.QmlBool = False
    bayesian: jasp.QmlBool = False
    separateMisstatement: jasp.QmlBool = False
    prior_method: jasp.QmlStr = "arm"
    area: jasp.QmlStr = "less"

    # Sampling objectives
    materiality_test: jasp.QmlBool = True
    materiality_type: jasp.QmlStr = "materiality_rel"
    materiality_rel_val: jasp.QmlProportion = 0.01
    materiality_abs_val: jasp.QmlFloat = 0.0
    min_precision_test: jasp.QmlBool = False
    min_precision_rel_val: jasp.QmlProportion = 0.02
    conf_level: jasp.QmlCI = 0.95

    # Expected errors
    expected_type: jasp.QmlStr = "expected_rel"
    expected_rel_val: jasp.QmlProportion = 0.0
    expected_abs_val: jasp.QmlFloat = 0.0

    # Population
    n_items: jasp.QmlInt = 0
    n_units: jasp.QmlFloat = 0.0

    # Audit Risk Model
    ir: jasp.QmlStr = "high"
    irCustom: jasp.QmlFloat = 1.0
    cr: jasp.QmlStr = "high"
    crCustom: jasp.QmlFloat = 1.0
    car: jasp.QmlStr = "high"
    carCustom: jasp.QmlFloat = 1.0

    # Display & Report
    explanatoryText: jasp.QmlBool = True
    display: jasp.QmlStr = "number"
    tableBookDist: jasp.QmlBool = False
    tablePrior: jasp.QmlBool = False
    plotBookDist: jasp.QmlBool = False
    plotSampleSizes: jasp.QmlBool = False
    plotErrorDist: jasp.QmlBool = False
    plotPrior: jasp.QmlBool = False
    plotPriorWithPosterior: jasp.QmlBool = True
    plotPriorPredictive: jasp.QmlBool = False

    # Advanced
    likelihood: jasp.QmlStr = "binomial"
    by: jasp.QmlInt = 1
    max: jasp.QmlInt = 5000


class BayesianPlanningOptions(ClassicalPlanningOptions):
    bayesian: jasp.QmlBool = True
    prior_method: jasp.QmlStr = "default"
    alpha: jasp.QmlFloat = 1.0
    beta: jasp.QmlFloat = 1.0
    n_prior: jasp.QmlInt = 1
    x_prior: jasp.QmlFloat = 0.0
    expected_pop_rate: jasp.QmlProportion = 0.0


class SelectionOptions(jasp.OptionsModel):
    workflow: jasp.QmlBool = False

    id: jasp.QmlVar = ""
    values: jasp.QmlVar = jasp.Var(min_numeric_levels=1)
    rank: jasp.QmlVar = jasp.Var(min_numeric_levels=1)
    variables: jasp.QmlVars = Field(default_factory=list)

    n: jasp.QmlInt = 0
    seed: jasp.QmlInt = 1
    randomize: jasp.QmlBool = False
    units: jasp.QmlStr = "items"
    sampling_method: jasp.QmlStr = "interval"
    startMethod: jasp.QmlStr = "randomStart"
    start: jasp.QmlInt = 1

    explanatoryText: jasp.QmlBool = True
    tableDescriptives: jasp.QmlBool = False
    tableSample: jasp.QmlBool = False
    tableSampleSort: jasp.QmlBool = False
    tableSampleSortOrder: jasp.QmlStr = "descending"

    # NEO Dataset & Column Output controls (NO FileSelector / disk I/O!)
    name_indicator: jasp.QmlStr = Field(
        default="",
        validation_alias=AliasChoices("name_indicator", "indicatorName", "nameIndicator"),
    )
    export_sample: jasp.QmlBool = False
    export_dataset_title: jasp.QmlStr = ""


class ClassicalEvaluationOptions(jasp.OptionsModel):
    workflow: jasp.QmlBool = False
    bayesian: jasp.QmlBool = False
    separateMisstatement: jasp.QmlBool = False
    prior_method: jasp.QmlStr = "arm"
    by: jasp.QmlInt = 1
    max: jasp.QmlInt = 5000

    # Variables
    id: jasp.QmlVar = ""
    values: jasp.QmlVar = jasp.Var(min_numeric_levels=1)
    values_audit: jasp.QmlVar = Field(default="", alias="values.audit")
    times: jasp.QmlVar = ""
    stratum: jasp.QmlVar = ""

    # Objectives
    materiality_test: jasp.QmlBool = True
    materiality_type: jasp.QmlStr = "materiality_rel"
    materiality_rel_val: jasp.QmlProportion = 0.01
    materiality_abs_val: jasp.QmlFloat = 0.0
    min_precision_test: jasp.QmlBool = False
    min_precision_rel_val: jasp.QmlProportion = 0.02
    conf_level: jasp.QmlCI = 0.95

    # Data Type & Summary stats
    dataType: jasp.QmlStr = "stats"
    n: jasp.QmlInt = 0
    x: jasp.QmlFloat = 0.0

    # Population
    n_items: jasp.QmlInt = 0
    n_units: jasp.QmlFloat = 0.0

    # ARM
    ir: jasp.QmlStr = "high"
    irCustom: jasp.QmlFloat = 1.0
    cr: jasp.QmlStr = "high"
    crCustom: jasp.QmlFloat = 1.0
    car: jasp.QmlStr = "high"
    carCustom: jasp.QmlFloat = 1.0

    # Display & Report
    explanatoryText: jasp.QmlBool = True
    display: jasp.QmlStr = "number"
    tableTaints: jasp.QmlBool = False
    tablePriorPosterior: jasp.QmlBool = False
    tableCorrections: jasp.QmlBool = False
    tableAssumptions: jasp.QmlBool = False
    tableAssumptionsConfidence: jasp.QmlCI = 0.95
    plotObjectives: jasp.QmlBool = False
    plotEstimates: jasp.QmlBool = False
    plotSequentialAnalysis: jasp.QmlBool = False
    plotPosterior: jasp.QmlBool = False
    plotPosteriorInfo: jasp.QmlBool = True
    plotPosteriorPredictive: jasp.QmlBool = False
    plotScatter: jasp.QmlBool = False
    plotScatterCorrelation: jasp.QmlBool = False
    plotScatterId: jasp.QmlBool = False
    overallMateriality: jasp.QmlBool = False
    overallMaterialityType: jasp.QmlStr = "overallMaterialityRelative"
    overallMaterialityPercentage: jasp.QmlProportion = 0.01
    overallMaterialityAmount: jasp.QmlFloat = 0.0

    # Method & Critical Items
    method: jasp.QmlStr = "binomial"
    lta: jasp.QmlBool = True
    area: jasp.QmlStr = "less"
    critical_items: Any = None
    critical_negative: jasp.QmlBool = True
    critical_name: jasp.QmlStr = ""
    critical_action: jasp.QmlStr = "inspect"


class BayesianEvaluationOptions(ClassicalEvaluationOptions):
    bayesian: jasp.QmlBool = True
    prior_method: jasp.QmlStr = "default"
    alpha: jasp.QmlFloat = 1.0
    beta: jasp.QmlFloat = 1.0
    n_prior: jasp.QmlInt = 1
    x_prior: jasp.QmlFloat = 0.0
    expected_type: jasp.QmlStr = "expected_rel"
    expected_rel_val: jasp.QmlProportion = 0.0
    expected_abs_val: jasp.QmlFloat = 0.0
    expected_pop_rate: jasp.QmlProportion = 0.0

    # Algorithm / MCMC
    pooling: jasp.QmlBool = False
    hurdle: jasp.QmlBool = False
    warmup: jasp.QmlInt = 1000
    iter: jasp.QmlInt = 2000
    chains: jasp.QmlInt = 4
    mcmc_seed: jasp.QmlInt = Field(default=1, alias="mcmc.seed")


class ClassicalWorkflowOptions(ClassicalEvaluationOptions):
    workflow: jasp.QmlBool = True
    bayesian: jasp.QmlBool = False
    dataType: jasp.QmlStr = "data"
    prior_method: jasp.QmlStr = "arm"

    # Planning extras
    likelihood: jasp.QmlStr = "binomial"
    expected_type: jasp.QmlStr = "expected_rel"
    expected_rel_val: jasp.QmlProportion = 0.0
    expected_abs_val: jasp.QmlFloat = 0.0
    tableBookDist: jasp.QmlBool = False
    tablePrior: jasp.QmlBool = False
    plotBookDist: jasp.QmlBool = False
    plotSampleSizes: jasp.QmlBool = False
    plotErrorDist: jasp.QmlBool = False
    plotPrior: jasp.QmlBool = False
    plotPriorWithPosterior: jasp.QmlBool = True
    plotPriorPredictive: jasp.QmlBool = False

    # Workflow stage toggles
    samplingChecked: jasp.QmlBool = False
    executionChecked: jasp.QmlBool = False
    pasteVariables: jasp.QmlBool = False
    evaluationChecked: jasp.QmlBool = False

    # Selection stage
    add_sel_vars: jasp.QmlBool = False
    rank: jasp.QmlVar = jasp.Var(min_numeric_levels=1)
    variables: jasp.QmlVars = Field(default_factory=list)
    seed: jasp.QmlInt = 1
    randomize: jasp.QmlBool = False
    units: jasp.QmlStr = "items"
    sampling_method: jasp.QmlStr = "interval"
    startMethod: jasp.QmlStr = "randomStart"
    start: jasp.QmlInt = 1
    tableDescriptives: jasp.QmlBool = False
    tableSample: jasp.QmlBool = False
    tableSampleSort: jasp.QmlBool = False
    tableSampleSortOrder: jasp.QmlStr = "descending"

    # Execution stage
    annotation: jasp.QmlStr = "binary"
    indicator_col: jasp.QmlStr = "selected"
    variable_col: jasp.QmlStr = "auditResult"
    critical_name: jasp.QmlStr = "critical"
    performAudit: Any = None


class BayesianWorkflowOptions(ClassicalWorkflowOptions):
    bayesian: jasp.QmlBool = True
    prior_method: jasp.QmlStr = "default"
    alpha: jasp.QmlFloat = 1.0
    beta: jasp.QmlFloat = 1.0
    n_prior: jasp.QmlInt = 1
    x_prior: jasp.QmlFloat = 0.0
    expected_pop_rate: jasp.QmlProportion = 0.0
    pooling: jasp.QmlBool = False
    hurdle: jasp.QmlBool = False
    warmup: jasp.QmlInt = 1000
    iter: jasp.QmlInt = 2000
    chains: jasp.QmlInt = 4
    mcmc_seed: jasp.QmlInt = Field(default=1, alias="mcmc.seed")
