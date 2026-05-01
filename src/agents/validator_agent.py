import time
from typing import Any, Dict, List, Optional, Type, Union

from ..core import Hypothesis, HypothesisValidation, ValidationStatus
from ..tools import Config, Logger, Utils
from .agent_base import AgentBase, AgentMessage, AgentResponse, AgentStatus


class ValidatorAgent(AgentBase):
    def __init__(
        self,
        agent_id: str = "validator_001",
        agent_name: str = "Validator Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type="validator",
            config=config,
            logger=logger,
        )

        self._validation_results: List[HypothesisValidation] = []

    def get_capabilities(self) -> List[str]:
        return [
            "check_logical_consistency",
            "validate_empirical_feasibility",
            "generate_validation_code",
            "execute_validation_scripts",
            "assess_statistical_validity",
            "verify_ethical_compliance",
            "compile_validation_report",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse(
                success=False,
                errors=["No task provided to ValidatorAgent"],
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            if task_type == "validate_hypothesis":
                response = self._validate_hypothesis(task)
            elif task_type == "check_logical_consistency":
                response = self._check_logical_consistency(task)
            elif task_type == "validate_empirical_feasibility":
                response = self._validate_empirical_feasibility(task)
            elif task_type == "generate_validation_code":
                response = self._generate_validation_code(task)
            elif task_type == "execute_validation":
                response = self._execute_validation(task)
            elif task_type == "compile_report":
                response = self._compile_report(task)
            else:
                response = AgentResponse(
                    success=False,
                    errors=[f"Unknown task type: {task_type}"],
                )

            execution_time = time.time() - start_time
            self.record_execution(task, response, execution_time)

            return response

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"ValidatorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse(
                success=False,
                errors=[error_msg],
            )

    def _validate_hypothesis(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        validation_types = task.get("validation_types", [
            "logical_consistency",
            "empirical_feasibility",
        ])

        if not hypothesis_data:
            return AgentResponse(
                success=False,
                errors=["Hypothesis data is required for validation"],
            )

        hypothesis_id = self._get_hypothesis_id(hypothesis_data)

        all_validations = []
        overall_status = ValidationStatus.PENDING
        total_score = 0.0
        validation_count = 0

        for val_type in validation_types:
            if val_type == "logical_consistency":
                result = self._perform_logical_check(hypothesis_data)
                all_validations.append(result)
            elif val_type == "empirical_feasibility":
                result = self._perform_empirical_check(hypothesis_data)
                all_validations.append(result)
            elif val_type == "statistical_validity":
                result = self._perform_statistical_check(hypothesis_data)
                all_validations.append(result)
            elif val_type == "ethical_compliance":
                result = self._perform_ethical_check(hypothesis_data)
                all_validations.append(result)

        for val in all_validations:
            if val.status == ValidationStatus.FAILED:
                overall_status = ValidationStatus.FAILED
                break
            elif val.status == ValidationStatus.PARTIAL:
                if overall_status != ValidationStatus.FAILED:
                    overall_status = ValidationStatus.PARTIAL
            elif val.status == ValidationStatus.PASSED and overall_status == ValidationStatus.PENDING:
                overall_status = ValidationStatus.PASSED

            total_score += val.score
            validation_count += 1

        overall_score = total_score / max(validation_count, 1) if validation_count > 0 else 0.0

        summary_validation = HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=hypothesis_id,
            validation_type="comprehensive",
            status=overall_status,
            score=overall_score,
            details={
                "individual_validations": [v.to_dict() for v in all_validations],
                "validation_count": validation_count,
            },
        )

        self._validation_results.append(summary_validation)

        return AgentResponse(
            success=True,
            data={
                "hypothesis_id": hypothesis_id,
                "overall_status": overall_status.value,
                "overall_score": overall_score,
                "validations": [v.to_dict() for v in all_validations],
                "summary": summary_validation.to_dict(),
            },
        )

    def _get_hypothesis_id(self, hypothesis_data: Any) -> str:
        if isinstance(hypothesis_data, dict):
            return hypothesis_data.get("id", "unknown")
        elif hasattr(hypothesis_data, "id"):
            return hypothesis_data.id
        return "unknown"

    def _perform_logical_check(self, hypothesis_data: Any) -> HypothesisValidation:
        description = ""
        if isinstance(hypothesis_data, dict):
            description = hypothesis_data.get("description", "")
        elif hasattr(hypothesis_data, "description"):
            description = hypothesis_data.description

        logical_issues = []

        if not description or len(description.strip()) < 20:
            logical_issues.append("Hypothesis description is too vague or incomplete")

        if "if" in description.lower() and "then" not in description.lower():
            logical_issues.append("Conditional statement without clear consequence")

        contradiction_keywords = [
            "impossible",
            "contradicts",
            "cannot both",
            "mutually exclusive",
        ]
        for keyword in contradiction_keywords:
            if keyword in description.lower():
                logical_issues.append(f"Potential logical contradiction detected: '{keyword}'")

        if logical_issues:
            score = 0.3
            status = ValidationStatus.PARTIAL
        else:
            score = 0.85
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=self._get_hypothesis_id(hypothesis_data),
            validation_type="logical_consistency",
            status=status,
            score=score,
            details={
                "logical_issues": logical_issues,
                "issue_count": len(logical_issues),
            },
        )

    def _perform_empirical_check(self, hypothesis_data: Any) -> HypothesisValidation:
        description = ""
        if isinstance(hypothesis_data, dict):
            description = hypothesis_data.get("description", "")
        elif hasattr(hypothesis_data, "description"):
            description = hypothesis_data.description

        feasibility_indicators = [
            "experiment" in description.lower(),
            "data" in description.lower(),
            "measure" in description.lower(),
            "test" in description.lower(),
            "observ" in description.lower(),
            "quantif" in description.lower(),
        ]

        testability_score = sum(feasibility_indicators) / len(feasibility_indicators)

        if testability_score >= 0.5:
            score = 0.6 + testability_score * 0.3
            status = ValidationStatus.PASSED
        else:
            score = 0.3 + testability_score * 0.3
            status = ValidationStatus.PARTIAL

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=self._get_hypothesis_id(hypothesis_data),
            validation_type="empirical_feasibility",
            status=status,
            score=score,
            details={
                "testability_score": testability_score,
                "feasibility_indicators": {
                    "experiment_mentioned": "experiment" in description.lower(),
                    "data_mentioned": "data" in description.lower(),
                    "measurement_discussed": "measure" in description.lower(),
                    "testing_discussed": "test" in description.lower(),
                },
            },
        )

    def _perform_statistical_check(self, hypothesis_data: Any) -> HypothesisValidation:
        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=self._get_hypothesis_id(hypothesis_data),
            validation_type="statistical_validity",
            status=ValidationStatus.PENDING,
            score=0.0,
            details={
                "message": "Statistical validation requires data and code execution",
                "status": "requires_implementation",
            },
        )

    def _perform_ethical_check(self, hypothesis_data: Any) -> HypothesisValidation:
        description = ""
        if isinstance(hypothesis_data, dict):
            description = hypothesis_data.get("description", "")
        elif hasattr(hypothesis_data, "description"):
            description = hypothesis_data.description

        ethical_concerns = []
        sensitive_topics = [
            "human",
            "patient",
            "animal",
            "genetic",
            "embryo",
            "stem cell",
            "biological weapon",
            "chemical weapon",
        ]

        for topic in sensitive_topics:
            if topic in description.lower():
                ethical_concerns.append(f"Potential ethical review needed: involves '{topic}'")

        if ethical_concerns:
            score = 0.5
            status = ValidationStatus.PARTIAL
        else:
            score = 0.9
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=self._get_hypothesis_id(hypothesis_data),
            validation_type="ethical_compliance",
            status=status,
            score=score,
            details={
                "ethical_concerns": ethical_concerns,
                "concern_count": len(ethical_concerns),
                "recommendation": "Requires formal ethical review before experimentation" if ethical_concerns else "No immediate ethical concerns detected",
            },
        )

    def _check_logical_consistency(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse(
                success=False,
                errors=["Hypothesis data is required"],
            )

        validation = self._perform_logical_check(hypothesis_data)
        self._validation_results.append(validation)

        return AgentResponse(
            success=True,
            data={
                "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
                "validation": validation.to_dict(),
            },
        )

    def _validate_empirical_feasibility(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse(
                success=False,
                errors=["Hypothesis data is required"],
            )

        validation = self._perform_empirical_check(hypothesis_data)
        self._validation_results.append(validation)

        return AgentResponse(
            success=True,
            data={
                "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
                "validation": validation.to_dict(),
            },
        )

    def _generate_validation_code(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        validation_type = task.get("validation_type", "general")

        if not self._llm:
            code = self._generate_template_code(validation_type)
            return AgentResponse(
                success=True,
                data={
                    "code": code,
                    "note": "Generated using template (LLM not available)",
                },
            )

        description = ""
        if isinstance(hypothesis_data, dict):
            description = hypothesis_data.get("description", "")
        elif hasattr(hypothesis_data, "description"):
            description = hypothesis_data.description

        system_template = """You are a scientific validation code generator. 
Your task is to generate Python code that validates a scientific hypothesis.

The code should:
1. Be well-documented with comments
2. Include necessary imports
3. Be modular and reusable
4. Include test cases or example usage
5. Handle edge cases and errors
6. Output clear validation results

Focus on generating practical, executable validation code."""

        human_template = """Hypothesis Description:
{description}

Validation Type: {validation_type}

Generate Python validation code:"""

        prompt = self.create_prompt(system_template, human_template)

        response = self.invoke_llm(
            prompt,
            description=description,
            validation_type=validation_type,
        )

        return response

    def _generate_template_code(self, validation_type: str) -> str:
        templates = {
            "general": '''"""
General Hypothesis Validation Template
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List


def validate_hypothesis(
    hypothesis_statement: str,
    data: pd.DataFrame,
    significance_level: float = 0.05
) -> Dict[str, Any]:
    """
    Validate a scientific hypothesis using statistical methods.
    
    Args:
        hypothesis_statement: The hypothesis to validate
        data: The dataset to use for validation
        significance_level: The statistical significance threshold
    
    Returns:
        Dictionary containing validation results
    """
    
    results = {
        "hypothesis": hypothesis_statement,
        "status": "pending",
        "validated": False,
        "metrics": {},
        "recommendations": []
    }
    
    print(f"Validating hypothesis: {hypothesis_statement}")
    print(f"Dataset shape: {data.shape}")
    
    try:
        descriptive_stats = data.describe()
        results["metrics"]["descriptive_statistics"] = descriptive_stats.to_dict()
        
        results["status"] = "analyzed"
        results["validated"] = True
        
    except Exception as e:
        results["status"] = "error"
        results["error_message"] = str(e)
        results["recommendations"].append("Check data format and completeness")
    
    return results


if __name__ == "__main__":
    sample_data = pd.DataFrame({
        'feature_1': np.random.normal(0, 1, 100),
        'feature_2': np.random.normal(0.5, 1, 100),
    })
    
    result = validate_hypothesis(
        "Sample hypothesis statement",
        sample_data
    )
    
    print("Validation Results:")
    for key, value in result.items():
        print(f"{key}: {value}")
''',
            "statistical": '''"""
Statistical Validation Template
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List


def perform_t_test(
    group_1: np.ndarray,
    group_2: np.ndarray,
    alternative: str = "two-sided"
) -> Dict[str, Any]:
    """
    Perform independent t-test between two groups.
    """
    
    t_stat, p_value = stats.ttest_ind(
        group_1, group_2,
        alternative=alternative,
        equal_var=False
    )
    
    return {
        "test_type": "independent_t_test",
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "alternative_hypothesis": alternative,
        "group_1_mean": float(np.mean(group_1)),
        "group_2_mean": float(np.mean(group_2)),
        "group_1_std": float(np.std(group_1)),
        "group_2_std": float(np.std(group_2)),
    }


def perform_correlation_analysis(
    var_1: np.ndarray,
    var_2: np.ndarray,
    method: str = "pearson"
) -> Dict[str, Any]:
    """
    Perform correlation analysis between two variables.
    """
    
    if method == "pearson":
        corr, p_value = stats.pearsonr(var_1, var_2)
    elif method == "spearman":
        corr, p_value = stats.spearmanr(var_1, var_2)
    else:
        raise ValueError(f"Unknown correlation method: {method}")
    
    return {
        "method": method,
        "correlation_coefficient": float(corr),
        "p_value": float(p_value),
    }


if __name__ == "__main__":
    np.random.seed(42)
    
    group_a = np.random.normal(10, 2, 50)
    group_b = np.random.normal(12, 2, 50)
    
    t_test_result = perform_t_test(group_a, group_b)
    print("T-Test Results:")
    for key, value in t_test_result.items():
        print(f"  {key}: {value}")
    
    var_x = np.random.normal(0, 1, 100)
    var_y = var_x * 0.5 + np.random.normal(0, 0.5, 100)
    
    corr_result = perform_correlation_analysis(var_x, var_y)
    print("\nCorrelation Results:")
    for key, value in corr_result.items():
        print(f"  {key}: {value}")
''',
        }

        return templates.get(validation_type, templates["general"])

    def _execute_validation(self, task: Dict[str, Any]) -> AgentResponse:
        validation_code = task.get("code", "")
        if not validation_code:
            return AgentResponse(
                success=False,
                errors=["Validation code is required for execution"],
            )

        return AgentResponse(
            success=True,
            data={
                "message": "Code execution requires code interpreter module",
                "code_preview": validation_code[:500],
                "status": "ready_for_execution",
            },
        )

    def _compile_report(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        validations = task.get("validations", self._validation_results)

        hypothesis_id = self._get_hypothesis_id(hypothesis_data)

        report = {
            "hypothesis_id": hypothesis_id,
            "report_generated_at": Utils.timestamp(),
            "summary": {
                "total_validations": len(validations),
                "passed_count": sum(1 for v in validations if v.status == ValidationStatus.PASSED),
                "failed_count": sum(1 for v in validations if v.status == ValidationStatus.FAILED),
                "partial_count": sum(1 for v in validations if v.status == ValidationStatus.PARTIAL),
                "pending_count": sum(1 for v in validations if v.status == ValidationStatus.PENDING),
            },
            "validations": [v.to_dict() for v in validations],
            "recommendations": [],
        }

        if report["summary"]["failed_count"] > 0:
            report["recommendations"].append(
                "Some validations failed. Review the specific failures and revise the hypothesis."
            )
        elif report["summary"]["partial_count"] > 0:
            report["recommendations"].append(
                "Some validations have partial results. Additional data or analysis may be needed."
            )
        elif report["summary"]["passed_count"] == report["summary"]["total_validations"]:
            report["recommendations"].append(
                "All validations passed. Proceed to experimental testing for final confirmation."
            )

        overall_score = sum(v.score for v in validations) / max(len(validations), 1) if validations else 0.0
        report["overall_score"] = overall_score

        return AgentResponse(
            success=True,
            data=report,
        )

    @property
    def validation_results(self) -> List[HypothesisValidation]:
        return self._validation_results.copy()
