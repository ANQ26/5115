import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union, Callable

from ..tools import Logger, Utils


class ValidationOutcome(Enum):
    VALIDATED = "validated"
    PARTIALLY_VALIDATED = "partially_validated"
    NOT_VALIDATED = "not_validated"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


@dataclass
class ValidationReport:
    hypothesis_id: str
    hypothesis_title: str
    hypothesis_description: str
    
    outcome: ValidationOutcome = ValidationOutcome.INCONCLUSIVE
    overall_score: float = 0.0
    
    logical_consistency_score: float = 0.0
    empirical_feasibility_score: float = 0.0
    statistical_significance_score: float = 0.0
    ethical_compliance_score: float = 0.0
    
    test_results: List[Dict[str, Any]] = field(default_factory=list)
    code_execution_results: List[Dict[str, Any]] = field(default_factory=list)
    
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    generated_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_title": self.hypothesis_title,
            "hypothesis_description": self.hypothesis_description,
            "outcome": self.outcome.value,
            "overall_score": self.overall_score,
            "scores": {
                "logical_consistency": self.logical_consistency_score,
                "empirical_feasibility": self.empirical_feasibility_score,
                "statistical_significance": self.statistical_significance_score,
                "ethical_compliance": self.ethical_compliance_score,
            },
            "test_results": self.test_results,
            "code_execution_results": self.code_execution_results,
            "issues": self.issues,
            "warnings": self.warnings,
            "recommendations": self.recommendations,
            "metadata": self.metadata,
            "generated_at": self.generated_at,
        }

    def calculate_overall_score(self) -> float:
        scores = []
        weights = []

        if self.logical_consistency_score > 0:
            scores.append(self.logical_consistency_score)
            weights.append(0.30)

        if self.empirical_feasibility_score > 0:
            scores.append(self.empirical_feasibility_score)
            weights.append(0.25)

        if self.statistical_significance_score > 0:
            scores.append(self.statistical_significance_score)
            weights.append(0.30)

        if self.ethical_compliance_score > 0:
            scores.append(self.ethical_compliance_score)
            weights.append(0.15)

        if not scores:
            self.overall_score = 0.0
            return 0.0

        total_weight = sum(weights)
        if total_weight == 0:
            self.overall_score = 0.0
            return 0.0

        normalized_weights = [w / total_weight for w in weights]
        self.overall_score = sum(s * w for s, w in zip(scores, normalized_weights))

        return self.overall_score

    def determine_outcome(self) -> ValidationOutcome:
        if self.overall_score >= 0.8:
            return ValidationOutcome.VALIDATED
        elif self.overall_score >= 0.6:
            return ValidationOutcome.PARTIALLY_VALIDATED
        elif self.overall_score >= 0.4:
            return ValidationOutcome.NOT_VALIDATED
        else:
            return ValidationOutcome.INCONCLUSIVE


class ResultParser:
    P_VALUE_THRESHOLD = 0.05
    CORRELATION_STRONG = 0.7
    CORRELATION_MODERATE = 0.4
    CORRELATION_WEAK = 0.1

    def __init__(self, logger: Optional[Logger] = None):
        self.logger = logger or Logger()
        self._parsing_rules: Dict[str, Callable] = {}
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        self._parsing_rules = {
            "p_value": self._parse_p_value,
            "correlation": self._parse_correlation,
            "t_test": self._parse_t_test,
            "regression": self._parse_regression,
            "confidence_interval": self._parse_confidence_interval,
            "mean_difference": self._parse_mean_difference,
        }

    def parse_execution_result(
        self,
        execution_result: Dict[str, Any],
        hypothesis_description: str = "",
    ) -> Dict[str, Any]:
        result = {
            "parsed_success": False,
            "raw_output": execution_result.get("output", ""),
            "raw_error": execution_result.get("error"),
            "extracted_metrics": {},
            "interpretation": "",
            "statistical_significance": None,
            "effect_size": None,
            "warnings": [],
            "issues": [],
        }

        if not execution_result.get("success", False):
            result["issues"].append(f"Execution failed: {execution_result.get('error', 'Unknown error')}")
            return result

        output = execution_result.get("output", "")
        variables = execution_result.get("variables", {})

        try:
            if variables:
                result["extracted_metrics"] = self._extract_metrics_from_variables(variables)

            if output:
                output_metrics = self._extract_metrics_from_output(output)
                result["extracted_metrics"].update(output_metrics)

            result["statistical_significance"] = self._assess_significance(
                result["extracted_metrics"]
            )
            result["effect_size"] = self._assess_effect_size(
                result["extracted_metrics"]
            )
            result["interpretation"] = self._generate_interpretation(
                result["extracted_metrics"],
                hypothesis_description
            )

            result["parsed_success"] = True

        except Exception as e:
            result["issues"].append(f"Parsing error: {str(e)}")
            self.logger.warning(f"Result parsing failed: {e}")

        return result

    def _extract_metrics_from_variables(self, variables: Dict[str, Any]) -> Dict[str, Any]:
        metrics = {}

        for key, value in variables.items():
            key_lower = key.lower()

            if "p_value" in key_lower or "pvalue" in key_lower:
                try:
                    metrics["p_value"] = float(value)
                except (TypeError, ValueError):
                    pass

            elif "correlation" in key_lower or "r_value" in key_lower:
                try:
                    metrics["correlation"] = float(value)
                except (TypeError, ValueError):
                    pass

            elif "t_stat" in key_lower or "t_value" in key_lower:
                try:
                    metrics["t_statistic"] = float(value)
                except (TypeError, ValueError):
                    pass

            elif "r_squared" in key_lower or "r2" in key_lower:
                try:
                    metrics["r_squared"] = float(value)
                except (TypeError, ValueError):
                    pass

            elif "mean" in key_lower:
                try:
                    metrics[f"mean_{key}"] = float(value)
                except (TypeError, ValueError):
                    pass

            elif "result" in key_lower or "validation" in key_lower:
                if isinstance(value, dict):
                    metrics.update(self._flatten_dict(value, prefix=key))
                elif isinstance(value, (int, float)):
                    metrics[key] = value

            elif isinstance(value, dict):
                nested_metrics = self._extract_metrics_from_variables(value)
                for nested_key, nested_value in nested_metrics.items():
                    metrics[f"{key}.{nested_key}"] = nested_value

        return metrics

    def _extract_metrics_from_output(self, output: str) -> Dict[str, Any]:
        metrics = {}

        patterns = {
            "p_value": [
                r"p[-\s]?value\s*[=:]\s*([0-9.eE+-]+)",
                r"p\s*=\s*([0-9.eE+-]+)",
            ],
            "correlation": [
                r"r\s*=\s*(-?[0-9.]+)",
                r"correlation\s*[=:]\s*(-?[0-9.]+)",
            ],
            "t_statistic": [
                r"t[-\s]?stat(istic)?\s*[=:]\s*(-?[0-9.eE+-]+)",
                r"t\s*=\s*(-?[0-9.eE+-]+)",
            ],
            "r_squared": [
                r"R[-\s]?squared\s*[=:]\s*([0-9.]+)",
                r"R2\s*[=:]\s*([0-9.]+)",
                r"r\^?2\s*[=:]\s*([0-9.]+)",
            ],
            "mean": [
                r"mean\s*[=:]\s*(-?[0-9.eE+-]+)",
                r"average\s*[=:]\s*(-?[0-9.eE+-]+)",
            ],
            "df": [
                r"df\s*[=:]\s*([0-9]+)",
                r"degrees?\s+of\s+freedom\s*[=:]\s*([0-9]+)",
            ],
        }

        for metric_name, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = re.findall(pattern, output, re.IGNORECASE)
                if matches:
                    try:
                        last_match = matches[-1]
                        if metric_name == "p_value" or "p_value" in metric_name.lower():
                            value = float(last_match)
                            if 0 <= value <= 1:
                                metrics["p_value"] = value
                        elif metric_name == "correlation":
                            value = float(last_match)
                            if -1 <= value <= 1:
                                metrics["correlation"] = value
                        else:
                            metrics[metric_name] = float(last_match)
                    except (TypeError, ValueError):
                        continue

        significance_patterns = [
            (r"significant", "significant_mentioned"),
            (r"not\s+significant", "not_significant_mentioned"),
            (r"reject\s+(the\s+)?null", "reject_null"),
            (r"fail\s+to\s+reject", "fail_to_reject"),
            (r"p\s*<\s*0\.05", "p_less_than_05"),
            (r"p\s*>\s*0\.05", "p_greater_than_05"),
        ]

        for pattern, flag_name in significance_patterns:
            if re.search(pattern, output, re.IGNORECASE):
                metrics[flag_name] = True

        return metrics

    def _flatten_dict(self, d: Dict, prefix: str = "") -> Dict[str, Any]:
        result = {}
        for key, value in d.items():
            new_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                result.update(self._flatten_dict(value, new_key))
            elif isinstance(value, (int, float, str, bool)):
                result[new_key] = value
        return result

    def _assess_significance(self, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        assessment = {
            "is_significant": None,
            "p_value": None,
            "threshold": self.P_VALUE_THRESHOLD,
            "interpretation": "",
        }

        p_value = metrics.get("p_value")
        if p_value is not None:
            assessment["p_value"] = p_value
            if p_value < self.P_VALUE_THRESHOLD:
                assessment["is_significant"] = True
                assessment["interpretation"] = (
                    f"Statistically significant (p = {p_value:.4f} < {self.P_VALUE_THRESHOLD})"
                )
            else:
                assessment["is_significant"] = False
                assessment["interpretation"] = (
                    f"Not statistically significant (p = {p_value:.4f} >= {self.P_VALUE_THRESHOLD})"
                )

        if metrics.get("p_less_than_05"):
            assessment["is_significant"] = True
            assessment["interpretation"] = "Output indicates statistical significance (p < 0.05)"

        if metrics.get("p_greater_than_05"):
            assessment["is_significant"] = False
            assessment["interpretation"] = "Output indicates no statistical significance (p > 0.05)"

        if metrics.get("reject_null"):
            assessment["is_significant"] = True
            assessment["interpretation"] = "Null hypothesis rejected"

        if metrics.get("fail_to_reject"):
            assessment["is_significant"] = False
            assessment["interpretation"] = "Failed to reject null hypothesis"

        return assessment if assessment["is_significant"] is not None else None

    def _assess_effect_size(self, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        assessment = {
            "effect_size": None,
            "magnitude": None,
            "interpretation": "",
        }

        correlation = metrics.get("correlation")
        if correlation is not None:
            abs_corr = abs(correlation)
            assessment["effect_size"] = correlation

            if abs_corr >= self.CORRELATION_STRONG:
                assessment["magnitude"] = "strong"
                assessment["interpretation"] = f"Strong correlation (r = {correlation:.3f})"
            elif abs_corr >= self.CORRELATION_MODERATE:
                assessment["magnitude"] = "moderate"
                assessment["interpretation"] = f"Moderate correlation (r = {correlation:.3f})"
            elif abs_corr >= self.CORRELATION_WEAK:
                assessment["magnitude"] = "weak"
                assessment["interpretation"] = f"Weak correlation (r = {correlation:.3f})"
            else:
                assessment["magnitude"] = "negligible"
                assessment["interpretation"] = f"Negligible correlation (r = {correlation:.3f})"

        r_squared = metrics.get("r_squared")
        if r_squared is not None and assessment["effect_size"] is None:
            assessment["effect_size"] = r_squared
            if r_squared >= 0.5:
                assessment["magnitude"] = "large"
                assessment["interpretation"] = f"Large effect size (R² = {r_squared:.3f})"
            elif r_squared >= 0.13:
                assessment["magnitude"] = "medium"
                assessment["interpretation"] = f"Medium effect size (R² = {r_squared:.3f})"
            elif r_squared >= 0.02:
                assessment["magnitude"] = "small"
                assessment["interpretation"] = f"Small effect size (R² = {r_squared:.3f})"
            else:
                assessment["magnitude"] = "very small"
                assessment["interpretation"] = f"Very small effect size (R² = {r_squared:.3f})"

        return assessment if assessment["effect_size"] is not None else None

    def _generate_interpretation(
        self,
        metrics: Dict[str, Any],
        hypothesis_description: str,
    ) -> str:
        parts = []

        significance = self._assess_significance(metrics)
        if significance:
            parts.append(significance["interpretation"])

        effect_size = self._assess_effect_size(metrics)
        if effect_size:
            parts.append(effect_size["interpretation"])

        if metrics.get("significant_mentioned") and not metrics.get("not_significant_mentioned"):
            parts.append("The results suggest statistical significance.")

        if metrics.get("not_significant_mentioned"):
            parts.append("The results do not show statistical significance.")

        if not parts:
            if metrics:
                metric_str = ", ".join(f"{k}: {v}" for k, v in list(metrics.items())[:5])
                parts.append(f"Extracted metrics: {metric_str}")
            else:
                parts.append("No clear statistical interpretation could be extracted.")

        return " ".join(parts)

    def _parse_p_value(self, value: Any) -> Dict[str, Any]:
        try:
            p = float(value)
            return {
                "value": p,
                "significant": p < self.P_VALUE_THRESHOLD,
                "threshold": self.P_VALUE_THRESHOLD,
            }
        except (TypeError, ValueError):
            return {"value": None, "error": "Invalid p-value format"}

    def _parse_correlation(self, value: Any) -> Dict[str, Any]:
        try:
            r = float(value)
            abs_r = abs(r)
            magnitude = "negligible"
            if abs_r >= self.CORRELATION_STRONG:
                magnitude = "strong"
            elif abs_r >= self.CORRELATION_MODERATE:
                magnitude = "moderate"
            elif abs_r >= self.CORRELATION_WEAK:
                magnitude = "weak"

            return {
                "value": r,
                "absolute": abs_r,
                "magnitude": magnitude,
                "direction": "positive" if r > 0 else "negative" if r < 0 else "none",
            }
        except (TypeError, ValueError):
            return {"value": None, "error": "Invalid correlation format"}

    def _parse_t_test(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return {
                "t_statistic": value.get("t_statistic"),
                "p_value": value.get("p_value"),
                "df": value.get("df"),
                "interpretation": self._interpret_t_test(value),
            }
        return {"value": str(value), "raw": value}

    def _interpret_t_test(self, result: Dict[str, Any]) -> str:
        t = result.get("t_statistic")
        p = result.get("p_value")

        if p is None:
            return "Insufficient data for interpretation"

        if p < self.P_VALUE_THRESHOLD:
            return f"Significant difference (t={t}, p={p:.4f})"
        else:
            return f"No significant difference (t={t}, p={p:.4f})"

    def _parse_regression(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            r2 = value.get("r_squared") or value.get("r2")
            coefficients = value.get("coefficients", [])

            return {
                "r_squared": r2,
                "adjusted_r_squared": value.get("adjusted_r_squared"),
                "coefficients": coefficients,
                "equation": value.get("equation"),
            }
        return {"value": str(value), "raw": value}

    def _parse_confidence_interval(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                lower = float(value[0])
                upper = float(value[1])
                return {
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "width": upper - lower,
                    "midpoint": (lower + upper) / 2,
                    "contains_zero": lower <= 0 <= upper,
                }
            except (TypeError, ValueError):
                pass
        return {"value": str(value), "raw": value}

    def _parse_mean_difference(self, value: Any) -> Dict[str, Any]:
        try:
            diff = float(value)
            return {
                "difference": diff,
                "absolute_difference": abs(diff),
                "direction": "positive" if diff > 0 else "negative" if diff < 0 else "zero",
            }
        except (TypeError, ValueError):
            return {"value": str(value), "raw": value}

    def add_parsing_rule(self, name: str, rule_func: Callable) -> None:
        self._parsing_rules[name] = rule_func
        self.logger.info(f"Added parsing rule: {name}")

    def remove_parsing_rule(self, name: str) -> None:
        if name in self._parsing_rules:
            del self._parsing_rules[name]
            self.logger.info(f"Removed parsing rule: {name}")

    def compile_validation_report(
        self,
        hypothesis: Any,
        execution_results: List[Dict[str, Any]],
        agent_validations: Optional[List[Any]] = None,
    ) -> ValidationReport:
        from ..core import Hypothesis, HypothesisValidation, ValidationStatus

        hypothesis_id = ""
        hypothesis_title = ""
        hypothesis_description = ""

        if isinstance(hypothesis, dict):
            hypothesis_id = hypothesis.get("id", "unknown")
            hypothesis_title = hypothesis.get("title", "Untitled")
            hypothesis_description = hypothesis.get("description", "")
        elif isinstance(hypothesis, Hypothesis):
            hypothesis_id = hypothesis.id
            hypothesis_title = hypothesis.title
            hypothesis_description = hypothesis.description

        report = ValidationReport(
            hypothesis_id=hypothesis_id,
            hypothesis_title=hypothesis_title,
            hypothesis_description=hypothesis_description,
        )

        if isinstance(hypothesis, Hypothesis):
            report.logical_consistency_score = hypothesis.logical_consistency_score
            report.empirical_feasibility_score = hypothesis.feasibility_score

        parsed_results = []
        total_significance_score = 0.0
        significance_count = 0

        for exec_result in execution_results:
            parsed = self.parse_execution_result(
                exec_result, hypothesis_description
            )
            parsed_results.append(parsed)
            report.code_execution_results.append(parsed)

            significance = parsed.get("statistical_significance")
            if significance and significance.get("is_significant") is not None:
                if significance["is_significant"]:
                    total_significance_score += 0.8
                else:
                    total_significance_score += 0.3
                significance_count += 1

            if parsed.get("issues"):
                report.issues.extend(parsed["issues"])
            if parsed.get("warnings"):
                report.warnings.extend(parsed["warnings"])

        if significance_count > 0:
            report.statistical_significance_score = total_significance_score / significance_count

        if agent_validations:
            for validation in agent_validations:
                if isinstance(validation, HypothesisValidation):
                    report.test_results.append(validation.to_dict())

                    if validation.validation_type == "logical_consistency":
                        report.logical_consistency_score = max(
                            report.logical_consistency_score,
                            validation.score
                        )
                    elif validation.validation_type == "empirical_feasibility":
                        report.empirical_feasibility_score = max(
                            report.empirical_feasibility_score,
                            validation.score
                        )
                    elif validation.validation_type == "ethical_compliance":
                        report.ethical_compliance_score = max(
                            report.ethical_compliance_score,
                            validation.score
                        )

                    if validation.status == ValidationStatus.FAILED:
                        report.issues.append(
                            f"Validation failed: {validation.validation_type} - {validation.error_message or 'No details'}"
                        )
                    elif validation.status == ValidationStatus.PARTIAL:
                        report.warnings.append(
                            f"Partial validation: {validation.validation_type}"
                        )
                elif isinstance(validation, dict):
                    report.test_results.append(validation)

        report.calculate_overall_score()
        report.outcome = report.determine_outcome()

        report.recommendations = self._generate_recommendations(report)

        report.metadata = {
            "total_executions": len(execution_results),
            "successful_parses": sum(1 for r in parsed_results if r.get("parsed_success")),
            "agent_validations_count": len(agent_validations) if agent_validations else 0,
        }

        return report

    def _generate_recommendations(self, report: ValidationReport) -> List[str]:
        recommendations = []

        if report.outcome == ValidationOutcome.VALIDATED:
            recommendations.append(
                "The hypothesis shows strong validation evidence. Consider proceeding to experimental verification."
            )
        elif report.outcome == ValidationOutcome.PARTIALLY_VALIDATED:
            recommendations.append(
                "Partial validation achieved. Additional data or refined analysis may strengthen the results."
            )
        elif report.outcome == ValidationOutcome.NOT_VALIDATED:
            recommendations.append(
                "Hypothesis not validated by current analysis. Consider revising the hypothesis or collecting additional data."
            )
        else:
            recommendations.append(
                "Validation results are inconclusive. More comprehensive testing or data is needed."
            )

        if report.issues:
            recommendations.append(
                f"Address {len(report.issues)} issue(s) identified during validation."
            )

        if report.warnings:
            recommendations.append(
                f"Review {len(report.warnings)} warning(s) for potential improvements."
            )

        if report.statistical_significance_score == 0:
            recommendations.append(
                "Consider adding statistical tests to provide quantitative validation."
            )

        if report.logical_consistency_score < 0.5:
            recommendations.append(
                "Review the logical structure of the hypothesis for clarity and consistency."
            )

        return recommendations
