import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from ..core import Hypothesis, HypothesisValidation, ValidationStatus
from ..tools import Config, Logger, Utils
from .agent_base import AgentBase, AgentMessage, AgentResponse, AgentStatus, AgentType


class ValidationType(Enum):
    LOGICAL_CONSISTENCY = "logical_consistency"
    EMPIRICAL_FEASIBILITY = "empirical_feasibility"
    STATISTICAL_VALIDITY = "statistical_validity"
    ETHICAL_COMPLIANCE = "ethical_compliance"
    CODE_VALIDATION = "code_validation"
    COMPREHENSIVE = "comprehensive"


class CodeValidationResult(BaseModel):
    code_generated: str = Field(description="The generated validation code")
    execution_success: bool = Field(description="Whether code executed successfully")
    execution_output: str = Field(description="Output from code execution")
    execution_error: Optional[str] = Field(description="Error if execution failed", default=None)
    execution_time: float = Field(description="Time taken to execute", default=0.0)
    parsed_results: Dict[str, Any] = Field(description="Parsed results from execution", default_factory=dict)
    warnings: List[str] = Field(description="Warnings during execution", default_factory=list)


class EnhancedValidationReport(BaseModel):
    hypothesis_id: str
    validation_type: str
    overall_status: str
    overall_score: float
    validations: List[Dict[str, Any]] = Field(default_factory=list)
    code_validation: Optional[Dict[str, Any]] = Field(default=None)
    recommendations: List[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: Utils.timestamp())


VALIDATOR_SYSTEM_PROMPT = """You are a scientific validation expert. Your role is to evaluate hypotheses for validity, testability, and logical coherence.

## Your Expertise:
1. **Logical Analysis**: Identify contradictions, circular reasoning, and structural issues
2. **Testability Assessment**: Determine if hypotheses can be empirically tested
3. **Statistical Validation**: Design appropriate statistical tests
4. **Code Generation**: Write Python code to validate hypotheses
5. **Ethical Review**: Identify potential ethical concerns

## Validation Principles:

### Logical Consistency Check
- Look for internal contradictions
- Identify circular reasoning
- Check for missing premises
- Evaluate conditional structure (if-then completeness)
- Assess clarity and precision of language

### Testability Assessment
- Identify measurable variables
- Determine if predictions are falsifiable
- Evaluate operationalizability
- Assess data requirements
- Consider methodological feasibility

### Statistical Considerations
- Suggest appropriate statistical tests
- Identify required sample sizes
- Consider effect size estimation
- Plan for multiple comparisons
- Address potential confounders

### Ethical Considerations
- Human subjects research concerns
- Animal welfare implications
- Data privacy requirements
- Potential harm assessment
- Institutional review needs

## Output Requirements:
For each validation, provide:
1. Clear assessment of the dimension being evaluated
2. Specific strengths identified
3. Specific weaknesses or concerns
4. Concrete recommendations for improvement
5. Quantitative score (0-1) with justification
6. If code validation is requested, write executable Python code

Be thorough, critical, and constructive. Focus on actionable insights that improve the hypothesis."""


class ValidatorAgent(AgentBase):
    """
    Enhanced Validator Agent with:
    - LLM-driven comprehensive validation
    - Code interpreter integration
    - Multi-dimensional hypothesis evaluation
    - Automatic validation code generation and execution
    - Structured validation reports
    """

    def _get_system_prompt(self) -> str:
        return VALIDATOR_SYSTEM_PROMPT

    def __init__(
        self,
        agent_id: str = "validator_001",
        agent_name: str = "Validator Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        code_interpreter=None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type=AgentType.VALIDATOR,
            config=config,
            logger=logger,
        )

        self._code_interpreter = code_interpreter
        self._validation_results: List[HypothesisValidation] = []

    def get_capabilities(self) -> List[str]:
        return [
            "llm_driven_logical_analysis",
            "testability_assessment",
            "statistical_validation_design",
            "automatic_validation_code_generation",
            "sandboxed_code_execution",
            "ethical_compliance_review",
            "comprehensive_validation_reporting",
            "hypothesis_refinement_suggestions",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse.from_error(
                "No task provided to ValidatorAgent",
                agent_id=self.agent_id,
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            self._update_progress("init", 0.1, f"Starting validation task: {task_type}")

            if task_type == "validate_hypothesis":
                response = self._validate_hypothesis_enhanced(task)
            elif task_type == "check_logical_consistency":
                response = self._check_logical_consistency_llm(task)
            elif task_type == "validate_empirical_feasibility":
                response = self._validate_empirical_feasibility_llm(task)
            elif task_type == "generate_validation_code":
                response = self._generate_validation_code_llm(task)
            elif task_type == "execute_validation_code":
                response = self._execute_validation_code(task)
            elif task_type == "full_code_validation":
                response = self._full_code_validation(task)
            elif task_type == "check_ethical_compliance":
                response = self._check_ethical_compliance_llm(task)
            elif task_type == "compile_report":
                response = self._compile_enhanced_report(task)
            else:
                response = AgentResponse.from_error(
                    f"Unknown task type: {task_type}",
                    agent_id=self.agent_id,
                )

            execution_time = time.time() - start_time
            self.record_execution(task, response, execution_time)

            self._update_progress("complete", 1.0, f"Validation completed in {execution_time:.2f}s")

            return response

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"ValidatorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse.from_error(
                error_msg,
                agent_id=self.agent_id,
                task_type=task_type if task else None,
            )

    def _validate_hypothesis_enhanced(self, task: Dict[str, Any]) -> AgentResponse:
        """Enhanced hypothesis validation with LLM and optional code execution."""
        
        hypothesis_data = task.get("hypothesis")
        validation_types = task.get("validation_types", [
            "logical_consistency",
            "empirical_feasibility",
        ])
        perform_code_validation = task.get("perform_code_validation", False)
        validation_data = task.get("validation_data", None)

        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required for validation",
                agent_id=self.agent_id,
            )

        hypothesis_id = self._get_hypothesis_id(hypothesis_data)
        hypothesis_text = self._extract_hypothesis_text(hypothesis_data)

        all_validations = []
        validation_results = {}

        total_steps = len(validation_types) + (1 if perform_code_validation else 0)
        current_step = 0

        for val_type in validation_types:
            current_step += 1
            progress = 0.1 + (current_step / total_steps) * 0.7
            self._update_progress(
                "validating",
                progress,
                f"Performing {val_type} validation..."
            )

            if val_type == "logical_consistency":
                result = self._perform_logical_check_llm(hypothesis_text)
                all_validations.append(result)
                validation_results["logical_consistency"] = result
            elif val_type == "empirical_feasibility":
                result = self._perform_empirical_check_llm(hypothesis_text)
                all_validations.append(result)
                validation_results["empirical_feasibility"] = result
            elif val_type == "statistical_validity":
                result = self._perform_statistical_check_llm(hypothesis_text, validation_data)
                all_validations.append(result)
                validation_results["statistical_validity"] = result
            elif val_type == "ethical_compliance":
                result = self._perform_ethical_check_llm(hypothesis_text)
                all_validations.append(result)
                validation_results["ethical_compliance"] = result

        code_validation_result = None
        if perform_code_validation and self._code_interpreter:
            current_step += 1
            progress = 0.1 + (current_step / total_steps) * 0.7
            self._update_progress(
                "validating",
                progress,
                "Performing code validation..."
            )

            code_task = {
                "hypothesis": hypothesis_data,
                "validation_type": "statistical",
                "validation_data": validation_data,
            }
            code_response = self._full_code_validation(code_task)
            if code_response.success:
                code_validation_result = code_response.data
                validation_results["code_validation"] = code_validation_result

        overall_status = self._compute_overall_status(all_validations)
        overall_score = self._compute_overall_score(all_validations)

        summary_validation = HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id=hypothesis_id,
            validation_type="comprehensive",
            status=overall_status,
            score=overall_score,
            details={
                "individual_validations": [v.to_dict() for v in all_validations],
                "validation_count": len(all_validations),
                "code_validation": code_validation_result,
            },
        )

        self._validation_results.append(summary_validation)

        recommendations = self._generate_recommendations(
            validation_results,
            hypothesis_text,
        )

        response_data = {
            "hypothesis_id": hypothesis_id,
            "hypothesis_text": hypothesis_text,
            "overall_status": overall_status.value,
            "overall_score": overall_score,
            "validations": [v.to_dict() for v in all_validations],
            "code_validation": code_validation_result,
            "recommendations": recommendations,
            "summary": summary_validation.to_dict(),
        }

        return AgentResponse.from_data(
            data=response_data,
            agent_id=self.agent_id,
        )

    def _extract_hypothesis_text(self, hypothesis_data: Any) -> str:
        """Extract text from hypothesis data."""
        if isinstance(hypothesis_data, dict):
            return hypothesis_data.get(
                "description",
                hypothesis_data.get("title", "")
            )
        elif hasattr(hypothesis_data, "description"):
            return hypothesis_data.description
        elif hasattr(hypothesis_data, "title"):
            return hypothesis_data.title
        return str(hypothesis_data)

    def _get_hypothesis_id(self, hypothesis_data: Any) -> str:
        if isinstance(hypothesis_data, dict):
            return hypothesis_data.get("id", "unknown")
        elif hasattr(hypothesis_data, "id"):
            return hypothesis_data.id
        return "unknown"

    def _perform_logical_check_llm(self, hypothesis_text: str) -> HypothesisValidation:
        """Perform logical consistency check using LLM."""
        
        if not self._llm:
            return self._fallback_logical_check(hypothesis_text)

        system_prompt = """Analyze the logical consistency of this hypothesis.

## Analysis Dimensions:

1. **Structural Coherence**
   - Is the hypothesis a complete statement?
   - Does it have a clear if-then structure?
   - Are terms clearly defined?

2. **Internal Consistency**
   - Any internal contradictions?
   - Any circular reasoning?
   - Non sequiturs or logical leaps?

3. **Clarity & Precision**
   - Are vague terms identified?
   - Are ambiguous terms noted?
   - Is the prediction specific?

4. **Modal Structure**
   - Is the modality (necessary/possible/probable) clear?
   - Is the scope properly bounded?

## Output Format:
{
    "overall_assessment": "brief summary",
    "logical_score": 0.0-1.0,
    "is_consistent": true/false,
    "strengths": ["list of strengths"],
    "issues": [
        {
            "issue_type": "vague_terms|circular|contradiction|missing_clause",
            "description": "description of issue",
            "severity": 0.0-1.0,
            "suggestion": "how to fix"
        }
    ],
    "structure_analysis": {
        "has_if_then": true/false,
        "has_clear_prediction": true/false,
        "has_operational_terms": true/false,
        "sentence_count": number,
        "word_count": number
    },
    "score_justification": "why this score"
}"""

        user_prompt = f"""Analyze the logical consistency of this hypothesis:

{hypothesis_text}

Provide a thorough logical analysis with specific strengths and concrete issues. Be constructive in your criticism."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            self.logger.warning(f"LLM logical check failed: {response.errors}")
            return self._fallback_logical_check(hypothesis_text)

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except:
                return self._fallback_logical_check(hypothesis_text)

        logical_score = float(result_data.get("logical_score", 0.5))
        is_consistent = result_data.get("is_consistent", True)

        issues = result_data.get("issues", [])
        issue_count = len(issues)
        severe_issues = sum(1 for i in issues if i.get("severity", 0) >= 0.7)

        if not is_consistent or severe_issues > 0:
            status = ValidationStatus.PARTIAL if is_consistent else ValidationStatus.FAILED
        elif issue_count > 0:
            status = ValidationStatus.PARTIAL
        else:
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="logical_consistency",
            status=status,
            score=logical_score,
            details={
                "llm_analysis": result_data,
                "strengths": result_data.get("strengths", []),
                "issues": issues,
                "issue_count": issue_count,
                "severe_issues": severe_issues,
                "structure_analysis": result_data.get("structure_analysis", {}),
                "score_justification": result_data.get("score_justification", ""),
            },
        )

    def _fallback_logical_check(self, hypothesis_text: str) -> HypothesisValidation:
        """Fallback logical check when LLM is unavailable."""
        
        logical_issues = []
        strengths = []

        if not hypothesis_text or len(hypothesis_text.strip()) < 20:
            logical_issues.append({
                "issue_type": "vague_terms",
                "description": "Hypothesis description is too vague or incomplete",
                "severity": 0.8,
            })

        if "if" in hypothesis_text.lower() and "then" not in hypothesis_text.lower():
            logical_issues.append({
                "issue_type": "missing_clause",
                "description": "Conditional statement without clear consequence",
                "severity": 0.5,
            })

        contradiction_keywords = [
            "impossible", "contradicts", "cannot both", "mutually exclusive",
            "inconsistent", "paradox", "conflict",
        ]
        for keyword in contradiction_keywords:
            if keyword in hypothesis_text.lower():
                logical_issues.append({
                    "issue_type": "contradiction",
                    "description": f"Potential logical contradiction detected: '{keyword}'",
                    "severity": 0.7,
                })
                break

        if len(hypothesis_text) >= 50:
            strengths.append("Hypothesis has substantial content")
        
        if "if" in hypothesis_text.lower() and "then" in hypothesis_text.lower():
            strengths.append("Hypothesis has clear conditional structure")

        if logical_issues:
            max_severity = max(i.get("severity", 0) for i in logical_issues)
            score = 0.5 - (max_severity * 0.3)
            score = max(0.2, score)
            status = ValidationStatus.PARTIAL if max_severity < 0.7 else ValidationStatus.FAILED
        else:
            score = 0.8
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="logical_consistency",
            status=status,
            score=score,
            details={
                "logical_issues": logical_issues,
                "strengths": strengths,
                "issue_count": len(logical_issues),
                "method": "fallback_rule_based",
            },
        )

    def _perform_empirical_check_llm(self, hypothesis_text: str) -> HypothesisValidation:
        """Perform empirical feasibility check using LLM."""
        
        if not self._llm:
            return self._fallback_empirical_check(hypothesis_text)

        system_prompt = """Evaluate the EMPIRICAL FEASIBILITY of this hypothesis.

## Assessment Dimensions:

1. **Testability**
   - Can the hypothesis be tested empirically?
   - Are predictions falsifiable?
   - Is there a clear way to disconfirm the hypothesis?

2. **Variable Identification**
   - What are the independent variables?
   - What are the dependent variables?
   - Are control variables identifiable?
   - Are variables operationalizable?

3. **Data Requirements**
   - What data would be needed?
   - Is such data typically available?
   - What sample size would be needed?
   - Are there any data collection challenges?

4. **Methodological Feasibility**
   - What study design would be appropriate?
   - Are standard methods available?
   - What are the resource requirements?
   - What are the timeline considerations?

## Output Format:
{
    "overall_assessment": "brief summary",
    "feasibility_score": 0.0-1.0,
    "is_testable": true/false,
    "strengths": ["list of strengths for testing"],
    "challenges": [
        {
            "challenge_type": "variable|data|method|resource",
            "description": "description of challenge",
            "severity": 0.0-1.0,
            "mitigation": "how to address"
        }
    ],
    "variables_identified": {
        "independent_variables": ["list"],
        "dependent_variables": ["list"],
        "control_variables": ["list"],
        "operationalization_notes": "text"
    },
    "suggested_methods": [
        {
            "method_type": "experimental|observational|correlational|qualitative",
            "description": "description",
            "suitability_score": 0.0-1.0
        }
    ],
    "score_justification": "why this score"
}"""

        user_prompt = f"""Evaluate the empirical feasibility of this hypothesis:

{hypothesis_text}

Provide a detailed assessment of testability, variable identification, data requirements, and methodological feasibility. Be practical and specific about challenges and mitigations."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            self.logger.warning(f"LLM empirical check failed: {response.errors}")
            return self._fallback_empirical_check(hypothesis_text)

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except:
                return self._fallback_empirical_check(hypothesis_text)

        feasibility_score = float(result_data.get("feasibility_score", 0.5))
        is_testable = result_data.get("is_testable", True)

        challenges = result_data.get("challenges", [])
        challenge_count = len(challenges)
        severe_challenges = sum(1 for c in challenges if c.get("severity", 0) >= 0.7)

        if not is_testable:
            status = ValidationStatus.FAILED
        elif severe_challenges > 0:
            status = ValidationStatus.PARTIAL
        elif challenge_count > 0:
            status = ValidationStatus.PARTIAL
        else:
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="empirical_feasibility",
            status=status,
            score=feasibility_score,
            details={
                "llm_analysis": result_data,
                "is_testable": is_testable,
                "strengths": result_data.get("strengths", []),
                "challenges": challenges,
                "challenge_count": challenge_count,
                "severe_challenges": severe_challenges,
                "variables_identified": result_data.get("variables_identified", {}),
                "suggested_methods": result_data.get("suggested_methods", []),
                "score_justification": result_data.get("score_justification", ""),
            },
        )

    def _fallback_empirical_check(self, hypothesis_text: str) -> HypothesisValidation:
        """Fallback empirical check when LLM is unavailable."""
        
        feasibility_indicators = [
            "experiment" in hypothesis_text.lower(),
            "data" in hypothesis_text.lower(),
            "measure" in hypothesis_text.lower(),
            "test" in hypothesis_text.lower(),
            "observ" in hypothesis_text.lower(),
            "quantif" in hypothesis_text.lower(),
            "variable" in hypothesis_text.lower(),
            "compare" in hypothesis_text.lower(),
        ]

        testability_score = sum(feasibility_indicators) / len(feasibility_indicators)

        strengths = []
        challenges = []

        if "test" in hypothesis_text.lower():
            strengths.append("Hypothesis mentions testing")
        if "measure" in hypothesis_text.lower():
            strengths.append("Hypothesis mentions measurement")
        if "variable" in hypothesis_text.lower():
            strengths.append("Hypothesis mentions variables")

        if testability_score < 0.3:
            challenges.append({
                "challenge_type": "method",
                "description": "Few testability indicators found",
                "severity": 0.6,
            })

        if testability_score >= 0.5:
            score = 0.6 + testability_score * 0.3
            status = ValidationStatus.PASSED
        else:
            score = 0.3 + testability_score * 0.3
            status = ValidationStatus.PARTIAL

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="empirical_feasibility",
            status=status,
            score=score,
            details={
                "testability_score": testability_score,
                "strengths": strengths,
                "challenges": challenges,
                "method": "fallback_keyword_based",
            },
        )

    def _perform_statistical_check_llm(
        self,
        hypothesis_text: str,
        validation_data: Optional[Any] = None,
    ) -> HypothesisValidation:
        """Perform statistical validity check using LLM."""
        
        if not self._llm:
            return HypothesisValidation(
                id=Utils.generate_id("val"),
                hypothesis_id="unknown",
                validation_type="statistical_validity",
                status=ValidationStatus.PENDING,
                score=0.0,
                details={
                    "message": "Statistical validation requires LLM or code execution",
                    "status": "requires_implementation",
                },
            )

        system_prompt = """Design statistical validation approach for this hypothesis.

## Considerations:
1. What would count as evidence for/against the hypothesis?
2. What statistical tests are appropriate?
3. What sample size would be needed?
4. What effect size would be meaningful?
5. How to handle potential confounders?
6. What is the appropriate alpha level?
7. Should corrections for multiple comparisons be applied?

## Output Format:
{
    "overall_assessment": "brief summary",
    "statistical_feasibility_score": 0.0-1.0,
    "recommended_approaches": [
        {
            "test_type": "t_test|correlation|regression|anova|chi_square|mixed|other",
            "description": "detailed description",
            "assumptions": ["list of assumptions"],
            "suitability": 0.0-1.0,
            "sample_size_estimate": "minimum sample size needed"
        }
    ],
    "variables_for_analysis": {
        "primary_outcome": "description",
        "predictors": ["list"],
        "confounders": ["list"]
    },
    "considerations": {
        "effect_size_needed": "description",
        "alpha_level": "recommended alpha",
        "power_considerations": "text",
        "multiple_comparisons": "how to handle"
    },
    "code_needed": true/false,
    "data_requirements": ["list of data needs"]
}"""

        context = f"Hypothesis: {hypothesis_text}"
        if validation_data is not None:
            context += f"\n\nSample data available for validation."

        user_prompt = f"""Design statistical validation for this hypothesis:

{context}

Provide a comprehensive statistical plan including recommended tests, sample size considerations, and assumptions."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            return HypothesisValidation(
                id=Utils.generate_id("val"),
                hypothesis_id="unknown",
                validation_type="statistical_validity",
                status=ValidationStatus.PENDING,
                score=0.5,
                details={
                    "message": "LLM statistical planning failed",
                    "error": response.errors,
                },
            )

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except:
                pass

        stat_score = float(result_data.get("statistical_feasibility_score", 0.5))

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="statistical_validity",
            status=ValidationStatus.PASSED if stat_score >= 0.5 else ValidationStatus.PARTIAL,
            score=stat_score,
            details={
                "llm_analysis": result_data,
                "recommended_approaches": result_data.get("recommended_approaches", []),
                "variables_for_analysis": result_data.get("variables_for_analysis", {}),
                "considerations": result_data.get("considerations", {}),
                "code_needed": result_data.get("code_needed", True),
                "data_requirements": result_data.get("data_requirements", []),
            },
        )

    def _perform_ethical_check_llm(self, hypothesis_text: str) -> HypothesisValidation:
        """Perform ethical compliance check using LLM."""
        
        if not self._llm:
            return self._fallback_ethical_check(hypothesis_text)

        system_prompt = """Evaluate the ETHICAL COMPLIANCE of this hypothesis and related research.

## Ethical Dimensions to Consider:

1. **Human Subjects**
   - Does research involve human participants?
   - What are the risks to participants?
   - Is informed consent feasible?
   - Are vulnerable populations involved?
   - What privacy protections are needed?

2. **Animal Welfare**
   - Does research involve animals?
   - What species and numbers?
   - What are the suffering considerations?
   - Is there refinement possible?
   - Are alternatives available?

3. **Data Ethics**
   - What data sources are involved?
   - Data privacy and security concerns?
   - Data ownership and consent?
   - Potential for data misuse?

4. **Societal Impact**
   - Potential benefits of the research?
   - Potential harms or misuse?
   - Equity considerations?
   - Dual-use concerns?

5. **Institutional Requirements**
   - IRB review needed?
   - IACUC review needed?
   - Other regulatory requirements?

## Output Format:
{
    "overall_assessment": "brief summary",
    "ethical_concern_level": "none|minor|moderate|significant",
    "ethical_score": 0.0-1.0,
    "concerns_identified": [
        {
            "concern_category": "human_subjects|animal_welfare|data_ethics|societal|institutional",
            "description": "description of concern",
            "severity": 0.0-1.0,
            "recommendation": "how to address"
        }
    ],
    "requirements": {
        "irb_review_needed": true/false,
        "iacuc_review_needed": true/false,
        "data_privacy_measures": ["list"],
        "informed_consent_needed": true/false
    },
    "mitigation_strategies": ["list of strategies"],
    "score_justification": "why this score"
}"""

        user_prompt = f"""Evaluate ethical considerations for research related to this hypothesis:

{hypothesis_text}

Consider all ethical dimensions including human subjects, animal welfare, data privacy, societal impact, and institutional requirements. Be thorough but practical."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            self.logger.warning(f"LLM ethical check failed: {response.errors}")
            return self._fallback_ethical_check(hypothesis_text)

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except:
                return self._fallback_ethical_check(hypothesis_text)

        ethical_score = float(result_data.get("ethical_score", 0.9))
        concern_level = result_data.get("ethical_concern_level", "none")

        concerns = result_data.get("concerns_identified", [])
        concern_count = len(concerns)
        severe_concerns = sum(1 for c in concerns if c.get("severity", 0) >= 0.7)

        if severe_concerns > 0:
            status = ValidationStatus.PARTIAL
        elif concern_count > 0:
            status = ValidationStatus.PARTIAL
        else:
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="ethical_compliance",
            status=status,
            score=ethical_score,
            details={
                "llm_analysis": result_data,
                "ethical_concern_level": concern_level,
                "concerns": concerns,
                "concern_count": concern_count,
                "severe_concerns": severe_concerns,
                "requirements": result_data.get("requirements", {}),
                "mitigation_strategies": result_data.get("mitigation_strategies", []),
                "score_justification": result_data.get("score_justification", ""),
            },
        )

    def _fallback_ethical_check(self, hypothesis_text: str) -> HypothesisValidation:
        """Fallback ethical check when LLM is unavailable."""
        
        ethical_concerns = []
        
        sensitive_topics = [
            ("human", "human_subjects", 0.7),
            ("patient", "human_subjects", 0.7),
            ("animal", "animal_welfare", 0.6),
            ("genetic", "data_ethics", 0.5),
            ("embryo", "human_subjects", 0.9),
            ("stem cell", "human_subjects", 0.8),
            ("biological weapon", "societal", 1.0),
            ("chemical weapon", "societal", 1.0),
            ("private data", "data_ethics", 0.7),
            ("personal information", "data_ethics", 0.7),
            ("informed consent", "human_subjects", 0.5),
        ]

        for keyword, category, severity in sensitive_topics:
            if keyword in hypothesis_text.lower():
                ethical_concerns.append({
                    "concern_category": category,
                    "description": f"Potential ethical review needed: involves '{keyword}'",
                    "severity": severity,
                    "recommendation": "Requires formal ethical review before experimentation",
                })

        if ethical_concerns:
            max_severity = max(c.get("severity", 0) for c in ethical_concerns)
            score = 1.0 - (max_severity * 0.3)
            score = max(0.3, score)
            status = ValidationStatus.PARTIAL
        else:
            score = 0.9
            status = ValidationStatus.PASSED

        return HypothesisValidation(
            id=Utils.generate_id("val"),
            hypothesis_id="unknown",
            validation_type="ethical_compliance",
            status=status,
            score=score,
            details={
                "ethical_concerns": ethical_concerns,
                "concern_count": len(ethical_concerns),
                "recommendation": (
                    "Requires formal ethical review before experimentation"
                    if ethical_concerns
                    else "No immediate ethical concerns detected"
                ),
                "method": "fallback_keyword_based",
            },
        )

    def _check_logical_consistency_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Check logical consistency using LLM."""
        
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required",
                agent_id=self.agent_id,
            )

        hypothesis_text = self._extract_hypothesis_text(hypothesis_data)
        validation = self._perform_logical_check_llm(hypothesis_text)
        
        self._validation_results.append(validation)

        return AgentResponse.from_data(
            data={
                "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
                "validation": validation.to_dict(),
            },
            agent_id=self.agent_id,
        )

    def _validate_empirical_feasibility_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Validate empirical feasibility using LLM."""
        
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required",
                agent_id=self.agent_id,
            )

        hypothesis_text = self._extract_hypothesis_text(hypothesis_data)
        validation = self._perform_empirical_check_llm(hypothesis_text)
        
        self._validation_results.append(validation)

        return AgentResponse.from_data(
            data={
                "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
                "validation": validation.to_dict(),
            },
            agent_id=self.agent_id,
        )

    def _check_ethical_compliance_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Check ethical compliance using LLM."""
        
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required",
                agent_id=self.agent_id,
            )

        hypothesis_text = self._extract_hypothesis_text(hypothesis_data)
        validation = self._perform_ethical_check_llm(hypothesis_text)
        
        self._validation_results.append(validation)

        return AgentResponse.from_data(
            data={
                "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
                "validation": validation.to_dict(),
            },
            agent_id=self.agent_id,
        )

    def _generate_validation_code_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate validation code using LLM."""
        
        hypothesis_data = task.get("hypothesis")
        validation_type = task.get("validation_type", "general")
        context = task.get("context", {})

        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required for code generation",
                agent_id=self.agent_id,
            )

        hypothesis_text = self._extract_hypothesis_text(hypothesis_data)
        hypothesis_id = self._get_hypothesis_id(hypothesis_data)

        if not self._llm:
            code = self._generate_template_code(validation_type, hypothesis_text)
            return AgentResponse.from_data(
                data={
                    "hypothesis_id": hypothesis_id,
                    "code": code,
                    "note": "Generated using template (LLM not available)",
                    "validation_type": validation_type,
                },
                agent_id=self.agent_id,
            )

        system_prompt = """Generate Python code to validate a scientific hypothesis.

## Requirements for the code:

1. **Structure**:
   - Include necessary imports (numpy, pandas, scipy.stats, sklearn if needed)
   - Use type hints
   - Include docstrings and comments
   - Include example usage

2. **Functionality**:
   - Define a validate_hypothesis function
   - Accept hypothesis text and data (pd.DataFrame) as inputs
   - Perform appropriate statistical tests
   - Handle missing data
   - Provide clear output format

3. **Output**:
   - Return a dictionary with:
     - validated: boolean
     - p_value: float
     - test_statistic: float
     - confidence: float
     - summary: string
     - recommendations: list
     - metrics: dict with descriptive stats

4. **Safety**:
   - Only use allowed modules (numpy, pandas, scipy, sklearn, standard library)
   - No file operations
   - No network operations

## Validation Types:
- **general**: Basic statistical validation
- **statistical**: Detailed statistical analysis
- **logical**: Logical structure analysis
- **correlation**: Correlation-focused analysis
- **comparison**: Group comparison analysis

Return ONLY the Python code, no explanations outside the code."""

        user_prompt = f"""Generate validation code for:

Hypothesis: {hypothesis_text}
Validation Type: {validation_type}

Generate complete, executable Python code with docstrings, type hints, and example usage."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt)

        if not response.success:
            self.logger.warning(f"LLM code generation failed: {response.errors}")
            code = self._generate_template_code(validation_type, hypothesis_text)
            return AgentResponse.from_data(
                data={
                    "hypothesis_id": hypothesis_id,
                    "code": code,
                    "note": "Fallback to template (LLM generation failed)",
                    "validation_type": validation_type,
                },
                agent_id=self.agent_id,
            )

        generated_code = response.raw_output if response.raw_output else str(response.data)
        
        code_start = generated_code.find("```python")
        if code_start != -1:
            code_end = generated_code.find("```", code_start + 9)
            if code_end != -1:
                generated_code = generated_code[code_start + 9:code_end].strip()

        return AgentResponse.from_data(
            data={
                "hypothesis_id": hypothesis_id,
                "code": generated_code,
                "note": "Generated by LLM",
                "validation_type": validation_type,
            },
            agent_id=self.agent_id,
        )

    def _generate_template_code(
        self,
        validation_type: str,
        hypothesis_text: str,
    ) -> str:
        """Generate template validation code."""
        
        hypothesis_escaped = hypothesis_text.replace('"', '\\"').replace('\n', ' ')[:80]
        
        templates = {
            "general": f'''"""
Validation Code for Hypothesis
Generated: {Utils.timestamp()}
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class ValidationResult:
    validated: bool
    p_value: float
    test_statistic: float
    confidence: float
    summary: str
    recommendations: List[str]
    metrics: Dict[str, Any]


def validate_hypothesis(
    hypothesis: str,
    data: pd.DataFrame,
    alpha: float = 0.05
) -> ValidationResult:
    """
    Validate a scientific hypothesis using statistical methods.
    
    Args:
        hypothesis: The hypothesis statement to validate
        data: The dataset to use for validation
        alpha: Significance level
    
    Returns:
        ValidationResult with validation details
    """
    
    recommendations = []
    metrics = {}
    
    print(f"Validating hypothesis: {{hypothesis[:100]}}...")
    print(f"Dataset shape: {{data.shape}}")
    
    try:
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) >= 2:
            col1, col2 = numeric_cols[0], numeric_cols[1]
            
            data_clean = data[[col1, col2]].dropna()
            
            corr, p_value = stats.pearsonr(
                data_clean[col1].values,
                data_clean[col2].values
            )
            
            if p_value < alpha:
                validated = True
                confidence = 1 - alpha
                summary = f"Significant correlation found (r={{corr:.3f}}, p={{p_value:.4f}})"
            else:
                validated = False
                confidence = 0.5
                summary = f"No significant correlation found (r={{corr:.3f}}, p={{p_value:.4f}})"
            
            test_statistic = float(corr)
            
            metrics = {{
                "correlation": float(corr),
                "n_samples": len(data_clean),
                "columns_tested": [col1, col2],
                "descriptive_stats": data_clean.describe().to_dict(),
            }}
            
        else:
            validated = False
            p_value = 1.0
            test_statistic = 0.0
            confidence = 0.0
            summary = "Insufficient numeric columns for validation"
            recommendations.append("Add more numeric variables to the dataset")
        
        if not validated:
            recommendations.append("Consider revising the hypothesis or collecting more data")
            recommendations.append("Check if variables are properly operationalized")
        
        return ValidationResult(
            validated=validated,
            p_value=float(p_value),
            test_statistic=float(test_statistic),
            confidence=float(confidence),
            summary=summary,
            recommendations=recommendations,
            metrics=metrics,
        )
        
    except Exception as e:
        return ValidationResult(
            validated=False,
            p_value=1.0,
            test_statistic=0.0,
            confidence=0.0,
            summary=f"Validation error: {{str(e)}}",
            recommendations=["Check data format and ensure numeric columns exist"],
            metrics={{"error": str(e)}},
        )


if __name__ == "__main__":
    np.random.seed(42)
    n = 100
    x = np.random.normal(0, 1, n)
    y = 0.5 * x + np.random.normal(0, 0.5, n)
    
    sample_data = pd.DataFrame({{
        "predictor": x,
        "outcome": y,
        "control": np.random.normal(0, 1, n),
    }})
    
    result = validate_hypothesis(
        "{hypothesis_escaped}",
        sample_data
    )
    
    print("\\n=== Validation Results ===")
    print(f"Validated: {{result.validated}}")
    print(f"P-value: {{result.p_value:.4f}}")
    print(f"Confidence: {{result.confidence:.2f}}")
    print(f"Summary: {{result.summary}}")
    
    if result.recommendations:
        print("\\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {{rec}}")
''',
            "statistical": f'''"""
Statistical Validation Code
Generated: {Utils.timestamp()}
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class StatisticalTestResult:
    test_name: str
    statistic: float
    p_value: float
    df: Optional[float]
    ci: Optional[Tuple[float, float]]
    conclusion: str


@dataclass
class ValidationResult:
    validated: bool
    overall_score: float
    tests: List[StatisticalTestResult]
    summary: str
    recommendations: List[str]
    descriptive_stats: Dict[str, Any] = field(default_factory=dict)


def perform_t_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> StatisticalTestResult:
    """Perform independent samples t-test."""
    
    group1_clean = group1[~np.isnan(group1)]
    group2_clean = group2[~np.isnan(group2)]
    
    t_stat, p_value = stats.ttest_ind(
        group1_clean, group2_clean,
        alternative=alternative,
        equal_var=False,
        nan_policy="omit"
    )
    
    mean_diff = np.mean(group1_clean) - np.mean(group2_clean)
    
    if p_value < alpha:
        conclusion = f"Reject H0 (p={{p_value:.4f}} < {{alpha}})"
    else:
        conclusion = f"Fail to reject H0 (p={{p_value:.4f}} >= {{alpha}})"
    
    return StatisticalTestResult(
        test_name="Welch's t-test",
        statistic=float(t_stat),
        p_value=float(p_value),
        df=float(len(group1_clean) + len(group2_clean) - 2),
        ci=None,
        conclusion=conclusion,
    )


def perform_correlation(
    var1: np.ndarray,
    var2: np.ndarray,
    method: str = "pearson",
    alpha: float = 0.05
) -> StatisticalTestResult:
    """Perform correlation analysis."""
    
    mask = ~np.isnan(var1) & ~np.isnan(var2)
    var1_clean = var1[mask]
    var2_clean = var2[mask]
    
    if method == "pearson":
        corr, p_value = stats.pearsonr(var1_clean, var2_clean)
    elif method == "spearman":
        corr, p_value = stats.spearmanr(var1_clean, var2_clean)
    else:
        raise ValueError(f"Unknown method: {{method}}")
    
    if p_value < alpha:
        conclusion = f"Significant {{method}} correlation: r={{corr:.3f}}, p={{p_value:.4f}}"
    else:
        conclusion = f"No significant {{method}} correlation: r={{corr:.3f}}, p={{p_value:.4f}}"
    
    return StatisticalTestResult(
        test_name=f"{{method.title()}} correlation",
        statistic=float(corr),
        p_value=float(p_value),
        df=float(len(var1_clean) - 2),
        ci=None,
        conclusion=conclusion,
    )


def validate_hypothesis_statistically(
    hypothesis: str,
    data: pd.DataFrame,
    alpha: float = 0.05
) -> ValidationResult:
    """Comprehensive statistical validation."""
    
    tests = []
    recommendations = []
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    
    descriptive_stats = {{
        "shape": data.shape,
        "numeric_columns": numeric_cols,
        "missing_values": data.isnull().sum().to_dict(),
    }}
    
    if len(numeric_cols) >= 2:
        col1, col2 = numeric_cols[0], numeric_cols[1]
        
        corr_result = perform_correlation(
            data[col1].values,
            data[col2].values,
            alpha=alpha
        )
        tests.append(corr_result)
        
        if len(data) >= 20:
            midpoint = len(data) // 2
            group1 = data[col1].iloc[:midpoint].values
            group2 = data[col1].iloc[midpoint:].values
            
            t_result = perform_t_test(group1, group2, alpha=alpha)
            tests.append(t_result)
    
    passed_tests = sum(1 for t in tests if t.p_value < alpha)
    
    if len(tests) > 0:
        overall_score = passed_tests / len(tests)
        validated = passed_tests > 0
        summary = f"{{passed_tests}}/{{len(tests)}} tests showed statistical significance"
    else:
        overall_score = 0.0
        validated = False
        summary = "No statistical tests could be performed"
        recommendations.append("Add more numeric variables to enable statistical analysis")
    
    if not validated:
        recommendations.append("Consider revising the hypothesis or collecting more data")
        recommendations.append("Ensure variables are properly operationalized")
    
    return ValidationResult(
        validated=validated,
        overall_score=float(overall_score),
        tests=tests,
        summary=summary,
        recommendations=recommendations,
        descriptive_stats=descriptive_stats,
    )


if __name__ == "__main__":
    np.random.seed(42)
    n = 100
    x = np.random.normal(0, 1, n)
    y = 0.5 * x + np.random.normal(0, 0.5, n)
    
    sample_data = pd.DataFrame({{
        "predictor": x,
        "outcome": y,
        "control": np.random.normal(0, 1, n),
    }})
    
    result = validate_hypothesis_statistically(
        "{hypothesis_escaped}",
        sample_data
    )
    
    print("\\n=== Statistical Validation Results ===")
    print(f"Validated: {{result.validated}}")
    print(f"Overall Score: {{result.overall_score:.2f}}")
    print(f"Summary: {{result.summary}}")
    
    print("\\nIndividual Tests:")
    for i, test in enumerate(result.tests, 1):
        print(f"\\n  Test {{i}}: {{test.test_name}}")
        print(f"    Statistic: {{test.statistic:.4f}}")
        print(f"    P-value: {{test.p_value:.4f}}")
        print(f"    Conclusion: {{test.conclusion}}")
    
    if result.recommendations:
        print("\\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {{rec}}")
''',
        }
        
        return templates.get(validation_type, templates["general"])

    def _execute_validation_code(self, task: Dict[str, Any]) -> AgentResponse:
        """Execute validation code using code interpreter."""
        
        code = task.get("code", "")
        context = task.get("context", {})
        timeout = task.get("timeout", 30)

        if not code or not code.strip():
            return AgentResponse.from_error(
                "No code provided for execution",
                agent_id=self.agent_id,
            )

        if not self._code_interpreter:
            from ..validators import CodeInterpreter
            self._code_interpreter = CodeInterpreter(
                config=self.config,
                logger=self.logger,
                enable_sandbox=True,
                timeout=timeout,
            )

        self.logger.info(f"Executing validation code ({len(code)} chars)")
        
        result = self._code_interpreter.execute(code, context=context, timeout=timeout)

        response_data = {
            "status": result.status.value,
            "output": result.output,
            "error": result.error,
            "execution_time": result.execution_time,
            "parsed_variables": result.parsed_variables,
            "warnings": result.warnings,
            "code_preview": code[:500] if len(code) > 500 else code,
        }

        if result.status.value == "success":
            return AgentResponse.from_data(
                data=response_data,
                agent_id=self.agent_id,
            )
        elif result.status.value == "security_violation":
            return AgentResponse.from_error(
                f"Security violation: {result.error}",
                agent_id=self.agent_id,
                extra={"details": response_data},
            )
        else:
            return AgentResponse.from_error(
                f"Code execution failed: {result.error}",
                agent_id=self.agent_id,
                extra={"details": response_data},
            )

    def _full_code_validation(self, task: Dict[str, Any]) -> AgentResponse:
        """Full code validation: generate + execute."""
        
        hypothesis_data = task.get("hypothesis")
        validation_type = task.get("validation_type", "statistical")
        validation_data = task.get("validation_data", None)

        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required",
                agent_id=self.agent_id,
            )

        self._update_progress("generating", 0.3, "Generating validation code...")
        
        code_response = self._generate_validation_code_llm({
            "hypothesis": hypothesis_data,
            "validation_type": validation_type,
        })

        if not code_response.success:
            return AgentResponse.from_error(
                f"Failed to generate validation code: {code_response.errors}",
                agent_id=self.agent_id,
            )

        generated_code = code_response.data.get("code", "")
        if not generated_code:
            return AgentResponse.from_error(
                "No code was generated",
                agent_id=self.agent_id,
            )

        self._update_progress("executing", 0.6, "Executing validation code...")

        import pandas as pd
        import numpy as np

        if validation_data is None:
            np.random.seed(42)
            n = 100
            x = np.random.normal(0, 1, n)
            y = 0.5 * x + np.random.normal(0, 0.5, n)
            validation_data = pd.DataFrame({
                "predictor": x,
                "outcome": y,
                "control": np.random.normal(0, 1, n),
            })

        context = {"sample_data": validation_data}

        exec_response = self._execute_validation_code({
            "code": generated_code,
            "context": context,
        })

        self._update_progress("analyzing", 0.9, "Analyzing validation results...")

        result = {
            "hypothesis_id": self._get_hypothesis_id(hypothesis_data),
            "code_generated": generated_code,
            "code_note": code_response.data.get("note", ""),
            "execution_result": exec_response.data if exec_response.success else None,
            "execution_error": exec_response.errors if not exec_response.success else None,
            "validation_type": validation_type,
            "used_sample_data": validation_data is not None and "sample_data" in context,
        }

        if exec_response.success and exec_response.data:
            exec_data = exec_response.data
            parsed_vars = exec_data.get("parsed_variables", {})
            
            if "result" in parsed_vars:
                result["validation_result"] = parsed_vars["result"]
            elif "__builtins__" in parsed_vars:
                pass

        self._update_progress("complete", 1.0, "Code validation complete")

        return AgentResponse.from_data(
            data=result,
            agent_id=self.agent_id,
        )

    def _compute_overall_status(
        self,
        validations: List[HypothesisValidation],
    ) -> ValidationStatus:
        """Compute overall status from individual validations."""
        
        if not validations:
            return ValidationStatus.PENDING

        for val in validations:
            if val.status == ValidationStatus.FAILED:
                return ValidationStatus.FAILED

        for val in validations:
            if val.status == ValidationStatus.PARTIAL:
                return ValidationStatus.PARTIAL

        all_passed = all(val.status == ValidationStatus.PASSED for val in validations)
        if all_passed:
            return ValidationStatus.PASSED

        return ValidationStatus.PENDING

    def _compute_overall_score(
        self,
        validations: List[HypothesisValidation],
    ) -> float:
        """Compute overall score from individual validations."""
        
        if not validations:
            return 0.0

        weights = {
            "logical_consistency": 0.30,
            "empirical_feasibility": 0.30,
            "statistical_validity": 0.25,
            "ethical_compliance": 0.15,
        }

        weighted_sum = 0.0
        weight_sum = 0.0

        for val in validations:
            weight = weights.get(val.validation_type, 0.25)
            weighted_sum += val.score * weight
            weight_sum += weight

        if weight_sum == 0:
            return sum(v.score for v in validations) / len(validations)

        return weighted_sum / weight_sum

    def _generate_recommendations(
        self,
        validation_results: Dict[str, Any],
        hypothesis_text: str,
    ) -> List[str]:
        """Generate recommendations based on validation results."""
        
        recommendations = []

        logical = validation_results.get("logical_consistency")
        if logical:
            issues = logical.details.get("issues", [])
            for issue in issues:
                if issue.get("severity", 0) >= 0.6:
                    suggestions = issue.get("suggestion", "")
                    if suggestions:
                        recommendations.append(f"[Logical] {suggestions}")
                    else:
                        recommendations.append(f"[Logical] Address issue: {issue.get('description', '')}")

        empirical = validation_results.get("empirical_feasibility")
        if empirical:
            challenges = empirical.details.get("challenges", [])
            for challenge in challenges:
                if challenge.get("severity", 0) >= 0.6:
                    mitigation = challenge.get("mitigation", "")
                    if mitigation:
                        recommendations.append(f"[Testability] {mitigation}")
                    else:
                        recommendations.append(f"[Testability] Address: {challenge.get('description', '')}")

        ethical = validation_results.get("ethical_compliance")
        if ethical:
            concerns = ethical.details.get("concerns", [])
            if concerns:
                recommendations.append(
                    "[Ethics] This research requires formal ethical review before any data collection or experimentation"
                )

        code_val = validation_results.get("code_validation")
        if code_val:
            exec_error = code_val.get("execution_error")
            if exec_error:
                recommendations.append(
                    "[Code] Validation code execution failed - may need revision or different approach"
                )

        if not recommendations:
            recommendations.append(
                "All preliminary validations passed. Consider proceeding to pilot data collection and full experimental testing."
            )

        return recommendations

    def _compile_enhanced_report(self, task: Dict[str, Any]) -> AgentResponse:
        """Compile enhanced validation report."""
        
        hypothesis_data = task.get("hypothesis")
        validations = task.get("validations", self._validation_results)

        hypothesis_id = self._get_hypothesis_id(hypothesis_data)

        summary = {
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

        if summary["summary"]["failed_count"] > 0:
            summary["recommendations"].append(
                "Some validations failed. Review the specific failures and revise the hypothesis."
            )
        elif summary["summary"]["partial_count"] > 0:
            summary["recommendations"].append(
                "Some validations have partial results. Additional data or analysis may be needed."
            )
        elif summary["summary"]["passed_count"] == summary["summary"]["total_validations"]:
            summary["recommendations"].append(
                "All validations passed. Proceed to experimental testing for final confirmation."
            )

        overall_score = sum(v.score for v in validations) / max(len(validations), 1) if validations else 0.0
        summary["overall_score"] = overall_score

        return AgentResponse.from_data(
            data=summary,
            agent_id=self.agent_id,
        )

    @property
    def validation_results(self) -> List[HypothesisValidation]:
        return self._validation_results.copy()

    def get_code_interpreter(self):
        return self._code_interpreter

    def set_code_interpreter(self, interpreter):
        self._code_interpreter = interpreter
        self.logger.info("Code interpreter set for ValidatorAgent")

    def clear_results(self) -> None:
        self._validation_results = []
        self.logger.info("Validation results cleared")
