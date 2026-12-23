"""NEO JASP Python NG Audit module (`jaspAuditNeo`).

Ports all 13 Classic `jaspAudit` analyses to the NEO Python NG SDK:
- Audit Sampling: `auditClassicalWorkflow`, `auditBayesianWorkflow`, `auditClassicalPlanning`,
  `auditBayesianPlanning`, `auditSelection`, `auditClassicalEvaluation`, `auditBayesianEvaluation`
- True Value Estimation: `auditClassicalEstimation`, `auditBayesianEstimation`
- Data Auditing: `auditClassicalBenfordsLaw`, `auditClassicalNumberBunching`
- Algorithm Auditing: `auditClassicalFairnessWorkflow`, `auditClassicalFairness`
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .benfords_law import BenfordsLawOptions, run_benfords_law
from .estimation import (
    BayesianEstimationOptions,
    ClassicalEstimationOptions,
    run_bayesian_estimation,
    run_classical_estimation,
)
from .evaluation import run_bayesian_evaluation, run_classical_evaluation
from .fairness import (
    FairnessOptions,
    FairnessWorkflowOptions,
    run_classical_fairness,
    run_classical_fairness_workflow,
)
from .number_bunching import NumberBunchingOptions, run_number_bunching
from .planning import run_bayesian_planning, run_classical_planning
from .sampling_options import (
    BayesianEvaluationOptions,
    BayesianPlanningOptions,
    BayesianWorkflowOptions,
    ClassicalEvaluationOptions,
    ClassicalPlanningOptions,
    ClassicalWorkflowOptions,
    SelectionOptions,
)
from .selection import run_selection
from .workflow import run_bayesian_workflow, run_classical_workflow

_UI_DIR = Path(str(files("jasp_audit") / "jaspAuditNeo"))

MODULE = jasp.JaspModule(
    name="jaspAuditNeo",
    version="0.1.0",
    analyses={
        "auditClassicalWorkflow": run_classical_workflow,
        "auditBayesianWorkflow": run_bayesian_workflow,
        "auditClassicalPlanning": run_classical_planning,
        "auditBayesianPlanning": run_bayesian_planning,
        "auditSelection": run_selection,
        "auditClassicalEvaluation": run_classical_evaluation,
        "auditBayesianEvaluation": run_bayesian_evaluation,
        "auditClassicalEstimation": run_classical_estimation,
        "auditBayesianEstimation": run_bayesian_estimation,
        "auditClassicalBenfordsLaw": run_benfords_law,
        "auditClassicalNumberBunching": run_number_bunching,
        "auditClassicalFairnessWorkflow": run_classical_fairness_workflow,
        "auditClassicalFairness": run_classical_fairness,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "ClassicalWorkflowOptions",
    "BayesianWorkflowOptions",
    "ClassicalPlanningOptions",
    "BayesianPlanningOptions",
    "SelectionOptions",
    "ClassicalEvaluationOptions",
    "BayesianEvaluationOptions",
    "ClassicalEstimationOptions",
    "BayesianEstimationOptions",
    "BenfordsLawOptions",
    "NumberBunchingOptions",
    "FairnessOptions",
    "FairnessWorkflowOptions",
    "run_classical_workflow",
    "run_bayesian_workflow",
    "run_classical_planning",
    "run_bayesian_planning",
    "run_selection",
    "run_classical_evaluation",
    "run_bayesian_evaluation",
    "run_classical_estimation",
    "run_bayesian_estimation",
    "run_benfords_law",
    "run_number_bunching",
    "run_classical_fairness_workflow",
    "run_classical_fairness",
]
