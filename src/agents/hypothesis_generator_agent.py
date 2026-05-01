import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field

from ..core import Hypothesis, KnowledgeGap
from ..models import KnowledgeGraph, SemanticModel, VectorStore
from ..tools import Config, Logger, Utils
from .agent_base import (
    AgentBase,
    AgentMessage,
    AgentResponse,
    AgentStatus,
    AgentType,
)


class HypothesisType(Enum):
    THEORETICAL = "theoretical"
    EMPIRICAL = "empirical"
    METHODOLOGICAL = "methodological"
    CONCEPTUAL = "conceptual"
    CROSS_DISCIPLINARY = "cross_disciplinary"
    ANALOGICAL = "analogical"
    EXPLORATORY = "exploratory"


@dataclass
class TestablePrediction:
    prediction_id: str
    prediction_text: str
    independent_variables: List[str] = field(default_factory=list)
    dependent_variables: List[str] = field(default_factory=list)
    expected_relationship: str = ""
    confidence: float = 0.5
    test_method: str = ""


@dataclass
class ExperimentalDesign:
    design_id: str
    design_type: str
    description: str
    required_data: List[str] = field(default_factory=list)
    control_variables: List[str] = field(default_factory=list)
    sample_size_estimate: Optional[int] = None
    statistical_approach: str = ""
    expected_duration: str = ""
    feasibility_score: float = 0.5


@dataclass
class EnhancedHypothesis:
    id: str
    title: str
    description: str
    
    hypothesis_type: str = "exploratory"
    source_knowledge_gap_id: Optional[str] = None
    
    novelty_score: float = 0.5
    feasibility_score: float = 0.5
    logical_consistency_score: float = 0.5
    novelty_justification: str = ""
    feasibility_justification: str = ""
    
    predictions: List[TestablePrediction] = field(default_factory=list)
    experimental_designs: List[ExperimentalDesign] = field(default_factory=list)
    
    supporting_evidence: List[str] = field(default_factory=list)
    contradicting_evidence: List[str] = field(default_factory=list)
    
    related_concepts: List[str] = field(default_factory=list)
    cross_disciplinary_connections: List[str] = field(default_factory=list)
    
    overall_score: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())

    def calculate_overall_score(self) -> float:
        weights = {
            "novelty": 0.35,
            "feasibility": 0.30,
            "logical_consistency": 0.20,
            "has_predictions": 0.15,
        }
        
        score = (
            self.novelty_score * weights["novelty"] +
            self.feasibility_score * weights["feasibility"] +
            self.logical_consistency_score * weights["logical_consistency"]
        )
        
        if self.predictions:
            score += weights["has_predictions"]
        
        self.overall_score = min(1.0, score)
        return self.overall_score

    def to_hypothesis(self) -> Hypothesis:
        return Hypothesis(
            id=self.id,
            title=self.title,
            description=self.description,
            source_knowledge_gap_id=self.source_knowledge_gap_id,
            novelty_score=self.novelty_score,
            feasibility_score=self.feasibility_score,
            logical_consistency_score=self.logical_consistency_score,
            metadata={
                **self.metadata,
                "hypothesis_type": self.hypothesis_type,
                "predictions_count": len(self.predictions),
                "experimental_designs_count": len(self.experimental_designs),
                "novelty_justification": self.novelty_justification,
                "feasibility_justification": self.feasibility_justification,
            },
        )


class HypothesisSchema(BaseModel):
    hypothesis_title: str = Field(description="A concise, descriptive title for the hypothesis")
    hypothesis_statement: str = Field(description="The main hypothesis statement in clear scientific language")
    hypothesis_type: str = Field(description="Type: theoretical, empirical, methodological, conceptual, cross_disciplinary, analogical, exploratory")
    underlying_rationale: str = Field(description="The theoretical basis and reasoning behind this hypothesis")
    novelty_assessment: str = Field(description="Why this hypothesis is novel or innovative")
    novelty_score: float = Field(description="0-1 score of novelty", ge=0, le=1)
    feasibility_assessment: str = Field(description="Why this hypothesis is feasible to test")
    feasibility_score: float = Field(description="0-1 score of feasibility", ge=0, le=1)
    logical_consistency: float = Field(description="0-1 score of logical consistency", ge=0, le=1)


class PredictionSchema(BaseModel):
    prediction_text: str = Field(description="A specific, testable prediction")
    independent_variables: List[str] = Field(description="Variables being manipulated or compared")
    dependent_variables: List[str] = Field(description="Outcome variables being measured")
    expected_relationship: str = Field(description="Expected relationship between variables (e.g., 'positive correlation', 'significant difference')")
    test_approach: str = Field(description="How this prediction could be tested")
    confidence: float = Field(description="0-1 confidence in this prediction", ge=0, le=1)


class ExperimentalDesignSchema(BaseModel):
    design_type: str = Field(description="Type of experimental design: randomized controlled trial, observational study, correlational study, etc.")
    description: str = Field(description="Detailed description of the experimental approach")
    required_data: List[str] = Field(description="Data or resources required")
    control_variables: List[str] = Field(description="Variables to control for")
    statistical_approach: str = Field(description="Statistical methods to use")
    feasibility_estimate: float = Field(description="0-1 feasibility score", ge=0, le=1)


class HypothesisGenerationResult(BaseModel):
    hypotheses: List[HypothesisSchema] = Field(description="Generated hypotheses")
    predictions: List[PredictionSchema] = Field(description="Testable predictions")
    experimental_designs: List[ExperimentalDesignSchema] = Field(description="Experimental designs")
    overall_assessment: str = Field(description="Overall assessment of the generated hypotheses")


HYPOTHESIS_GENERATOR_SYSTEM_PROMPT = """You are a world-class scientific innovator and hypothesis generation expert.
Your core mission is to generate INNOVATIVE, TESTABLE, SCIENTIFICALLY GROUNDED hypotheses based on identified knowledge gaps.

## Your Expertise:
1. **Creative Synthesis**: Combine concepts across disciplines in novel ways
2. **Theoretical Grounding**: Ensure hypotheses are rooted in existing scientific understanding
3. **Testability Focus**: Generate hypotheses that can be empirically tested
4. **Gap Bridging**: Identify how to connect disconnected areas of knowledge
5. **Innovation Assessment**: Evaluate the novelty and potential impact of hypotheses

## Hypothesis Generation Principles:
### 1. **Novelty First**
- Look for UNEXPLORED combinations of concepts
- Identify ANALOGICAL transfers between domains
- Find CROSS-DISCIPLINARY connections

### 2. **Theoretical Plausibility**
- Ground hypotheses in existing scientific frameworks
- Identify causal mechanisms
- Consider alternative explanations

### 3. **Empirical Testability**
- Generate SPECIFIC predictions
- Identify measurable variables
- Suggest experimental approaches

### 4. **Practical Feasibility**
- Consider data availability
- Assess resource requirements
- Balance ambition with practicality

## Gap Types and Hypothesis Strategies:
### Disconnected Components → BRIDGE HYPOTHESES
- What mechanisms could connect these domains?
- What analogies exist between them?
- What transferable concepts could bridge them?

### Isolated Concepts → CONNECTION HYPOTHESES
- How can this concept be related to existing knowledge?
- What methodologies from other fields could investigate it?
- What analogous concepts exist elsewhere?

### Semantic Discontinuities → ANALOGY HYPOTHESES
- What underlying structural patterns are shared?
- What conceptual metaphors could unify them?
- What unifying frameworks might reconcile differences?

### Cross-Disciplinary Gaps → TRANSFER HYPOTHESES
- What methods from domain A could solve problems in domain B?
- What theories from domain A explain phenomena in domain B?
- What innovations emerge from combining perspectives?

### Unexplored Combinations → INNOVATION HYPOTHESES
- What happens if we combine concept X and method Y?
- What new insights emerge from applying approach Z to problem W?
- What unexpected synergies could develop?

## Output Requirements:
For each hypothesis, provide:
1. A clear, specific title
2. A precise hypothesis statement
3. Theoretical rationale and grounding
4. Novelty assessment with justification
5. Feasibility assessment with justification
6. At least 2 testable predictions
7. Suggested experimental approaches

Be creative but rigorous. Balance innovation with scientific plausibility.
Focus on hypotheses that could genuinely advance knowledge if validated."""


class HypothesisGeneratorAgent(AgentBase):
    """
    Enhanced Hypothesis Generator Agent with:
    - LLM-driven innovative hypothesis generation
    - Template-free, context-aware generation
    - Automatic prediction formulation
    - Experimental design suggestion
    - Multi-dimensional hypothesis evaluation
    - Cross-disciplinary innovation focus
    """

    def _get_system_prompt(self) -> str:
        return HYPOTHESIS_GENERATOR_SYSTEM_PROMPT

    def __init__(
        self,
        agent_id: str = "hyp_gen_001",
        agent_name: str = "Hypothesis Generator Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        vector_store: Optional[VectorStore] = None,
        semantic_model: Optional[SemanticModel] = None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type=AgentType.HYPOTHESIS_GENERATOR,
            config=config,
            logger=logger,
        )

        self._knowledge_graph = knowledge_graph
        self._vector_store = vector_store
        self._semantic_model = semantic_model
        self._generated_hypotheses: List[EnhancedHypothesis] = []

    def get_capabilities(self) -> List[str]:
        return [
            "llm_driven_innovative_hypothesis_generation",
            "cross_disciplinary_concept_combination",
            "analogical_reasoning_for_hypotheses",
            "testable_prediction_formulation",
            "experimental_design_generation",
            "multi_dimensional_hypothesis_evaluation",
            "novelty_and_feasibility_assessment",
            "hypothesis_prioritization",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse.from_error(
                "No task provided to HypothesisGeneratorAgent",
                agent_id=self.agent_id,
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            self._update_progress("init", 0.1, f"Starting task: {task_type}")

            if task_type == "generate_from_gaps":
                response = self._generate_from_gaps_llm(task)
            elif task_type == "generate_cross_discipline":
                response = self._generate_cross_discipline_llm(task)
            elif task_type == "generate_innovative":
                response = self._generate_innovative_hypotheses(task)
            elif task_type == "evaluate_hypothesis":
                response = self._evaluate_hypothesis_llm(task)
            elif task_type == "generate_predictions":
                response = self._generate_predictions_llm(task)
            elif task_type == "design_experiments":
                response = self._design_experiments_llm(task)
            elif task_type == "rank_hypotheses":
                response = self._rank_hypotheses_llm(task)
            elif task_type == "generate_full_hypothesis":
                response = self._generate_full_hypothesis(task)
            else:
                response = AgentResponse.from_error(
                    f"Unknown task type: {task_type}",
                    agent_id=self.agent_id,
                )

            execution_time = time.time() - start_time
            self.record_execution(task, response, execution_time)

            self._update_progress("complete", 1.0, f"Task completed in {execution_time:.2f}s")

            return response

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"HypothesisGeneratorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse.from_error(
                error_msg,
                agent_id=self.agent_id,
                task_type=task_type if task else None,
            )

    def _generate_from_gaps_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate hypotheses from knowledge gaps using LLM."""
        
        knowledge_gaps = task.get("knowledge_gaps", [])
        max_hypotheses_per_gap = task.get("max_hypotheses_per_gap", 3)
        include_predictions = task.get("include_predictions", True)
        include_experiments = task.get("include_experiments", True)

        if not knowledge_gaps:
            return AgentResponse.from_error(
                "No knowledge gaps provided for hypothesis generation",
                agent_id=self.agent_id,
            )

        generated_hypotheses: List[EnhancedHypothesis] = []
        total_gaps = len(knowledge_gaps)

        for gap_index, gap_data in enumerate(knowledge_gaps):
            progress = 0.1 + (gap_index / total_gaps) * 0.8
            self._update_progress(
                "generating",
                progress,
                f"Generating hypotheses from gap {gap_index + 1}/{total_gaps}"
            )

            gap_description = ""
            gap_type = "unknown"
            source_concepts = []
            target_concepts = []

            if isinstance(gap_data, dict):
                gap_description = gap_data.get("description", gap_data.get("gap_description", ""))
                gap_type = gap_data.get("gap_type", "unknown")
                source_concepts = gap_data.get("source_concepts", [])
                target_concepts = gap_data.get("target_concepts", [])
            elif hasattr(gap_data, "description"):
                gap_description = gap_data.description
                gap_type = gap_data.gap_type if hasattr(gap_data, "gap_type") else "unknown"
                source_concepts = gap_data.source_concepts if hasattr(gap_data, "source_concepts") else []
                target_concepts = gap_data.target_concepts if hasattr(gap_data, "target_concepts") else []

            gap_context = {
                "gap_description": gap_description,
                "gap_type": gap_type,
                "source_concepts": source_concepts[:5] if source_concepts else [],
                "target_concepts": target_concepts[:5] if target_concepts else [],
            }

            hypotheses_for_gap = self._generate_hypotheses_for_gap_llm(
                gap_context,
                max_hypotheses_per_gap,
                include_predictions,
                include_experiments,
            )

            for hyp in hypotheses_for_gap:
                if isinstance(gap_data, dict) and "id" in gap_data:
                    hyp.source_knowledge_gap_id = gap_data["id"]
                elif hasattr(gap_data, "id"):
                    hyp.source_knowledge_gap_id = gap_data.id

            generated_hypotheses.extend(hypotheses_for_gap)

        self._generated_hypotheses.extend(generated_hypotheses)

        ranked = sorted(
            generated_hypotheses,
            key=lambda h: h.calculate_overall_score(),
            reverse=True,
        )

        return AgentResponse.from_data(
            data={
                "total_hypotheses": len(generated_hypotheses),
                "ranked_hypotheses": [
                    {
                        "rank": i + 1,
                        "hypothesis_id": h.id,
                        "title": h.title,
                        "description": h.description,
                        "hypothesis_type": h.hypothesis_type,
                        "source_gap_id": h.source_knowledge_gap_id,
                        "overall_score": h.overall_score,
                        "novelty_score": h.novelty_score,
                        "feasibility_score": h.feasibility_score,
                        "logical_consistency_score": h.logical_consistency_score,
                        "predictions_count": len(h.predictions),
                        "experimental_designs_count": len(h.experimental_designs),
                    }
                    for i, h in enumerate(ranked)
                ],
                "top_hypotheses": [
                    self._hypothesis_to_dict(h) for h in ranked[:5]
                ],
            },
            agent_id=self.agent_id,
        )

    def _generate_hypotheses_for_gap_llm(
        self,
        gap_context: Dict[str, Any],
        count: int,
        include_predictions: bool,
        include_experiments: bool,
    ) -> List[EnhancedHypothesis]:
        """Generate hypotheses for a single gap using LLM."""
        
        if not self._llm:
            return self._fallback_hypothesis_generation(gap_context, count)

        gap_type = gap_context.get("gap_type", "unknown")
        gap_description = gap_context.get("gap_description", "")
        source_concepts = gap_context.get("source_concepts", [])
        target_concepts = gap_context.get("target_concepts", [])

        system_prompt = f"""Generate {count} innovative scientific hypotheses based on this knowledge gap.

## Gap Context:
- **Gap Type**: {gap_type}
- **Description**: {gap_description}
- **Source Concepts**: {', '.join(str(c) for c in source_concepts) if source_concepts else 'N/A'}
- **Target Concepts**: {', '.join(str(c) for c in target_concepts) if target_concepts else 'N/A'}

## Gap Type Guidance:
"""

        if gap_type == "disconnected_components":
            system_prompt += """
This gap represents disconnected knowledge domains. Generate BRIDGE hypotheses that:
1. Identify potential transferable concepts between domains
2. Suggest analogical relationships
3. Propose mechanisms that could connect these domains
"""
        elif gap_type == "isolated_concept":
            system_prompt += """
This gap represents an isolated concept. Generate CONNECTION hypotheses that:
1. Suggest how this concept relates to existing knowledge
2. Propose methodologies from other fields to investigate it
3. Identify analogous concepts in other domains
"""
        elif gap_type == "semantic_discontinuity":
            system_prompt += """
This gap represents semantic discontinuity. Generate ANALOGY hypotheses that:
1. Identify underlying structural patterns
2. Propose unifying frameworks
3. Suggest conceptual metaphors that could reconcile differences
"""
        elif gap_type == "cross_disciplinary":
            system_prompt += """
This is a cross-disciplinary gap. Generate TRANSFER hypotheses that:
1. Apply methods from one domain to problems in another
2. Transfer theoretical frameworks across domains
3. Identify innovative combinations of perspectives
"""
        elif gap_type == "unexplored_combination":
            system_prompt += """
This is an unexplored combination. Generate INNOVATION hypotheses that:
1. Explore novel concept combinations
2. Identify unexpected synergies
3. Propose groundbreaking approaches
"""
        else:
            system_prompt += """
Generate hypotheses that address this knowledge gap in innovative ways.
Focus on novelty, testability, and scientific plausibility.
"""

        system_prompt += f"""

## Requirements:
Generate EXACTLY {count} hypotheses. For EACH hypothesis, provide:

1. **hypothesis_title**: A concise, descriptive title (max 20 words)
2. **hypothesis_statement**: Clear scientific statement of the hypothesis
3. **hypothesis_type**: One of: theoretical, empirical, methodological, conceptual, cross_disciplinary, analogical, exploratory
4. **underlying_rationale**: Theoretical basis and reasoning
5. **novelty_assessment**: Why this is innovative
6. **novelty_score**: 0-1 (higher = more novel)
7. **feasibility_assessment**: Why this is testable
8. **feasibility_score**: 0-1 (higher = more feasible)
9. **logical_consistency**: 0-1 (higher = more logically consistent)

## Additional Requirements:
"""

        if include_predictions:
            system_prompt += """
- **testable_predictions**: List of 2-3 specific predictions
  For each prediction:
  - prediction_text: The prediction statement
  - independent_variables: Variables being manipulated
  - dependent_variables: Outcome variables
  - expected_relationship: Expected relationship (e.g., 'positive correlation')
  - test_approach: How to test this
  - confidence: 0-1 score
"""

        if include_experiments:
            system_prompt += """
- **experimental_designs**: List of 1-2 suggested experimental approaches
  For each design:
  - design_type: Type of design (e.g., 'randomized controlled trial')
  - description: Detailed approach
  - required_data: Data/resources needed
  - control_variables: Variables to control
  - statistical_approach: Statistical methods
  - feasibility_estimate: 0-1 score
"""

        system_prompt += """

Return as a JSON object with:
- "hypotheses": Array of hypothesis objects
- "overall_assessment": Brief assessment of these hypotheses
"""

        user_prompt = f"""Generate {count} innovative hypotheses to address this knowledge gap.

Gap: {gap_description}

Be creative but scientifically grounded. Focus on hypotheses that could genuinely advance knowledge."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            self.logger.warning(f"LLM hypothesis generation failed: {response.errors}")
            return self._fallback_hypothesis_generation(gap_context, count)

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except json.JSONDecodeError:
                self.logger.warning("Failed to parse LLM response as JSON")
                return self._fallback_hypothesis_generation(gap_context, count)

        hypotheses: List[EnhancedHypothesis] = []

        hypotheses_list = result_data.get("hypotheses", [])
        if not isinstance(hypotheses_list, list):
            hypotheses_list = [result_data]

        for hyp_data in hypotheses_list[:count]:
            if not isinstance(hyp_data, dict):
                continue

            try:
                hyp = EnhancedHypothesis(
                    id=Utils.generate_id("hyp"),
                    title=hyp_data.get("hypothesis_title", "Untitled Hypothesis"),
                    description=hyp_data.get("hypothesis_statement", hyp_data.get("hypothesis_statement", "")),
                    hypothesis_type=hyp_data.get("hypothesis_type", "exploratory"),
                    novelty_score=float(hyp_data.get("novelty_score", 0.5)),
                    feasibility_score=float(hyp_data.get("feasibility_score", 0.5)),
                    logical_consistency_score=float(hyp_data.get("logical_consistency", 0.5)),
                    novelty_justification=hyp_data.get("novelty_assessment", ""),
                    feasibility_justification=hyp_data.get("feasibility_assessment", ""),
                    metadata={
                        "underlying_rationale": hyp_data.get("underlying_rationale", ""),
                        "gap_type": gap_type,
                    },
                )

                predictions_list = hyp_data.get("testable_predictions", [])
                if isinstance(predictions_list, list):
                    for pred_data in predictions_list:
                        if isinstance(pred_data, dict):
                            pred = TestablePrediction(
                                prediction_id=Utils.generate_id("pred"),
                                prediction_text=pred_data.get("prediction_text", ""),
                                independent_variables=pred_data.get("independent_variables", []),
                                dependent_variables=pred_data.get("dependent_variables", []),
                                expected_relationship=pred_data.get("expected_relationship", ""),
                                test_method=pred_data.get("test_approach", ""),
                                confidence=float(pred_data.get("confidence", 0.5)),
                            )
                            hyp.predictions.append(pred)

                designs_list = hyp_data.get("experimental_designs", [])
                if isinstance(designs_list, list):
                    for design_data in designs_list:
                        if isinstance(design_data, dict):
                            design = ExperimentalDesign(
                                design_id=Utils.generate_id("exp"),
                                design_type=design_data.get("design_type", ""),
                                description=design_data.get("description", ""),
                                required_data=design_data.get("required_data", []),
                                control_variables=design_data.get("control_variables", []),
                                statistical_approach=design_data.get("statistical_approach", ""),
                                feasibility_score=float(design_data.get("feasibility_estimate", 0.5)),
                            )
                            hyp.experimental_designs.append(design)

                hyp.calculate_overall_score()
                hypotheses.append(hyp)

            except Exception as e:
                self.logger.warning(f"Error parsing hypothesis: {e}")
                continue

        if not hypotheses:
            self.logger.warning("No valid hypotheses parsed from LLM response, using fallback")
            return self._fallback_hypothesis_generation(gap_context, count)

        return hypotheses

    def _fallback_hypothesis_generation(
        self,
        gap_context: Dict[str, Any],
        count: int,
    ) -> List[EnhancedHypothesis]:
        """Fallback hypothesis generation when LLM is not available."""
        
        gap_type = gap_context.get("gap_type", "unknown")
        gap_description = gap_context.get("gap_description", "")
        source_concepts = gap_context.get("source_concepts", [])
        target_concepts = gap_context.get("target_concepts", [])

        hypotheses: List[EnhancedHypothesis] = []

        templates = {
            "disconnected_components": [
                (
                    "Mechanisms from domain A may explain phenomena in domain B through analogical transfer",
                    0.85, 0.6, 0.75,
                    "Bridges disconnected domains through analogy"
                ),
                (
                    "Integrating theoretical frameworks from both domains could yield novel insights",
                    0.8, 0.55, 0.8,
                    "Synthesizes theories across disconnected domains"
                ),
                (
                    "Methodological innovations from one domain could advance research in the other",
                    0.75, 0.65, 0.7,
                    "Transfers methods between disconnected domains"
                ),
            ],
            "isolated_concept": [
                (
                    "This isolated concept can be investigated using methodologies from analogous domains",
                    0.9, 0.5, 0.7,
                    "Connects isolated concept to existing methods"
                ),
                (
                    "The isolated concept represents a novel paradigm requiring theoretical extension",
                    0.95, 0.45, 0.65,
                    "Frames isolated concept as paradigm shift opportunity"
                ),
                (
                    "Concepts from related fields can illuminate understanding of this isolated concept",
                    0.85, 0.6, 0.75,
                    "Connects isolated concept to related fields"
                ),
            ],
            "semantic_discontinuity": [
                (
                    "Underlying structural patterns unify these semantically distinct clusters",
                    0.8, 0.6, 0.75,
                    "Finds unifying patterns across semantic clusters"
                ),
                (
                    "Conceptual metaphors from one cluster can illuminate understanding in the other",
                    0.75, 0.55, 0.7,
                    "Uses analogies to bridge semantic gaps"
                ),
                (
                    "A unifying theoretical framework can reconcile apparent semantic differences",
                    0.7, 0.5, 0.8,
                    "Proposes unifying framework for reconciliation"
                ),
            ],
            "cross_disciplinary": [
                (
                    "Concepts and methodologies from the source domain can solve outstanding problems in the target domain",
                    0.9, 0.5, 0.7,
                    "Transfers knowledge across disciplines"
                ),
                (
                    "Combining perspectives from both domains yields innovations beyond either alone",
                    0.95, 0.45, 0.65,
                    "Creates synergistic cross-disciplinary innovation"
                ),
                (
                    "Theoretical frameworks from the source domain explain phenomena in the target domain",
                    0.85, 0.55, 0.75,
                    "Transfers theories across disciplinary boundaries"
                ),
            ],
            "unexplored_combination": [
                (
                    "Combining these previously unconnected concepts yields novel insights",
                    0.95, 0.5, 0.7,
                    "Explores innovative concept combinations"
                ),
                (
                    "Applying methodology A to problem B reveals unexpected phenomena",
                    0.9, 0.55, 0.7,
                    "Tests novel methodological applications"
                ),
                (
                    "Integrating theory X with approach Y produces groundbreaking results",
                    0.95, 0.45, 0.65,
                    "Synthesizes theory and approach innovatively"
                ),
            ],
        }

        default_templates = [
            (
                "Systematic investigation of this gap could reveal new theoretical connections",
                0.7, 0.6, 0.8,
                "Exploratory investigation of the knowledge gap"
            ),
            (
                "This gap represents an opportunity for significant scientific advancement",
                0.75, 0.55, 0.75,
                "Frames gap as advancement opportunity"
            ),
            (
                "Bridging this gap requires novel methodological approaches",
                0.65, 0.5, 0.7,
                "Suggests methodological innovation need"
            ),
        ]

        selected_templates = templates.get(gap_type, default_templates)

        source_str = ", ".join(str(c) for c in source_concepts[:3]) if source_concepts else "Source concepts"
        target_str = ", ".join(str(c) for c in target_concepts[:3]) if target_concepts else "Target concepts"

        for i in range(min(count, len(selected_templates))):
            template_text, novelty, feasibility, logical_consistency, rationale = selected_templates[i]

            description = f"Based on the knowledge gap: {gap_description[:200]}. {template_text}"
            if source_concepts or target_concepts:
                description += f" Connecting concepts: {source_str} → {target_str}"

            hyp = EnhancedHypothesis(
                id=Utils.generate_id("hyp"),
                title=f"{'Bridge' if gap_type == 'disconnected_components' else 'Exploratory'} Hypothesis: {gap_type.replace('_', ' ').title()}",
                description=description,
                hypothesis_type=gap_type if gap_type in [
                    "theoretical", "empirical", "methodological", "conceptual",
                    "cross_disciplinary", "analogical", "exploratory"
                ] else "exploratory",
                novelty_score=novelty,
                feasibility_score=feasibility,
                logical_consistency_score=logical_consistency,
                novelty_justification=f"This hypothesis addresses an underexplored area: {gap_type}",
                feasibility_justification="Standard scientific methods can be adapted to test this hypothesis",
                metadata={
                    "generation_method": "fallback_template",
                    "gap_type": gap_type,
                    "underlying_rationale": rationale,
                },
            )

            pred1 = TestablePrediction(
                prediction_id=Utils.generate_id("pred"),
                prediction_text=f"Investigating the relationship between the identified concepts will yield statistically significant results",
                expected_relationship="significant correlation or difference",
                test_method="appropriate statistical analysis of relevant data",
                confidence=0.5,
            )
            hyp.predictions.append(pred1)

            pred2 = TestablePrediction(
                prediction_id=Utils.generate_id("pred"),
                prediction_text=f"Applying the proposed approach will produce outcomes consistent with the hypothesis",
                expected_relationship="consistent pattern supporting hypothesis",
                test_method="targeted experiments or observational studies",
                confidence=0.45,
            )
            hyp.predictions.append(pred2)

            design = ExperimentalDesign(
                design_id=Utils.generate_id("exp"),
                design_type="exploratory study",
                description="Pilot investigation to assess feasibility and generate preliminary data",
                required_data=["relevant datasets or experimental access"],
                control_variables=["potential confounding variables"],
                statistical_approach="descriptive statistics and preliminary inferential tests",
                feasibility_score=0.6,
            )
            hyp.experimental_designs.append(design)

            hyp.calculate_overall_score()
            hypotheses.append(hyp)

        return hypotheses

    def _generate_cross_discipline_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate cross-disciplinary hypotheses using LLM."""
        
        domain_a = task.get("domain_a", "")
        domain_b = task.get("domain_b", "")
        concepts_a = task.get("concepts_a", [])
        concepts_b = task.get("concepts_b", [])
        count = task.get("count", 3)

        if not domain_a or not domain_b:
            return AgentResponse.from_error(
                "Both domain_a and domain_b are required",
                agent_id=self.agent_id,
            )

        if not self._llm:
            hyp = EnhancedHypothesis(
                id=Utils.generate_id("hyp"),
                title=f"Cross-Disciplinary Hypothesis: {domain_a} → {domain_b}",
                description=f"Concepts and methodologies from {domain_a} can be successfully applied to address problems in {domain_b}. This transfer of knowledge could lead to breakthrough innovations beyond either discipline alone.",
                hypothesis_type="cross_disciplinary",
                novelty_score=0.9,
                feasibility_score=0.55,
                logical_consistency_score=0.7,
                novelty_justification=f"Cross-disciplinary transfer between {domain_a} and {domain_b} represents underexplored territory",
                feasibility_justification="Requires adaptation of methods but may be feasible with collaboration",
            )
            hyp.calculate_overall_score()
            self._generated_hypotheses.append(hyp)
            
            return AgentResponse.from_data(
                data={"hypothesis": self._hypothesis_to_dict(hyp)},
                agent_id=self.agent_id,
            )

        system_prompt = f"""Generate {count} innovative cross-disciplinary hypotheses.

## Domains:
- **Source Domain**: {domain_a}
- **Target Domain**: {domain_b}

## Key Concepts:
- From {domain_a}: {', '.join(concepts_a) if concepts_a else 'Various concepts and methods'}
- From {domain_b}: {', '.join(concepts_b) if concepts_b else 'Various problems and phenomena'}

## Task:
Generate hypotheses that transfer knowledge, methods, or frameworks from {domain_a} to address problems or advance understanding in {domain_b}.

For each hypothesis:
1. **hypothesis_title**: Creative, descriptive title
2. **hypothesis_statement**: Clear cross-disciplinary hypothesis
3. **transfer_mechanism**: How knowledge transfers between domains
4. **novelty_assessment**: Why this is innovative
5. **novelty_score**: 0-1
6. **feasibility_assessment**: Why this is feasible
7. **feasibility_score**: 0-1
8. **logical_consistency**: 0-1
9. **potential_impact**: What could be achieved

Return as JSON array of hypotheses."""

        user_prompt = f"""Generate {count} innovative hypotheses bridging {domain_a} and {domain_b}.

Focus on:
- Methodological transfers
- Theoretical analogies
- Conceptual innovations
- Unexpected synergies

Be creative but grounded in what is scientifically plausible."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            return response

        result_data = response.data
        if isinstance(result_data, str):
            import json
            try:
                result_data = json.loads(result_data)
            except:
                pass

        hypotheses_list = result_data if isinstance(result_data, list) else result_data.get("hypotheses", [result_data])

        hypotheses: List[EnhancedHypothesis] = []
        for hyp_data in hypotheses_list[:count]:
            if isinstance(hyp_data, dict):
                hyp = EnhancedHypothesis(
                    id=Utils.generate_id("hyp"),
                    title=hyp_data.get("hypothesis_title", "Cross-Disciplinary Hypothesis"),
                    description=hyp_data.get("hypothesis_statement", ""),
                    hypothesis_type="cross_disciplinary",
                    novelty_score=float(hyp_data.get("novelty_score", 0.8)),
                    feasibility_score=float(hyp_data.get("feasibility_score", 0.5)),
                    logical_consistency_score=float(hyp_data.get("logical_consistency", 0.7)),
                    novelty_justification=hyp_data.get("novelty_assessment", ""),
                    feasibility_justification=hyp_data.get("feasibility_assessment", ""),
                    metadata={
                        "domain_a": domain_a,
                        "domain_b": domain_b,
                        "transfer_mechanism": hyp_data.get("transfer_mechanism", ""),
                        "potential_impact": hyp_data.get("potential_impact", ""),
                    },
                )
                hyp.calculate_overall_score()
                hypotheses.append(hyp)
                self._generated_hypotheses.append(hyp)

        return AgentResponse.from_data(
            data={
                "domain_a": domain_a,
                "domain_b": domain_b,
                "hypotheses_count": len(hypotheses),
                "hypotheses": [self._hypothesis_to_dict(h) for h in hypotheses],
            },
            agent_id=self.agent_id,
        )

    def _generate_innovative_hypotheses(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate highly innovative hypotheses using LLM."""
        
        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for innovative hypothesis generation",
                agent_id=self.agent_id,
            )

        context = task.get("context", "")
        research_question = task.get("research_question", "")
        count = task.get("count", 3)
        focus_areas = task.get("focus_areas", ["novelty", "impact", "feasibility"])

        system_prompt = f"""Generate {count} HIGHLY INNOVATIVE scientific hypotheses.

## Context:
{context if context else 'Open innovation space'}

## Research Focus:
{research_question if research_question else 'Push the boundaries of current understanding'}

## Innovation Principles:
1. **Explore the UNEXPLORED**: Find concept combinations that have NEVER been tried
2. **Question ASSUMPTIONS**: Challenge foundational beliefs in the field
3. **Make ANALOGIES**: Draw from distant, unrelated domains
4. **Embrace AMBIGUITY**: Explore possibilities that seem counterintuitive
5. **Think LONG-TERM**: Consider what could be transformative in 5-10 years

## Focus Areas:
{', '.join(focus_areas)}

For each hypothesis, provide:
1. **hypothesis_title**: Bold, descriptive title
2. **hypothesis_statement**: Clear, specific hypothesis
3. **innovation_rationale**: Why this is truly innovative
4. **what_challenges**: What assumptions does this challenge?
5. **potential_paradigm_shift**: Could this lead to paradigm change?
6. **novelty_score**: 0-1 (should be HIGH for innovative hypotheses)
7. **feasibility_score**: 0-1 (acknowledge if highly speculative)
8. **logical_consistency**: 0-1
9. **long_term_vision**: What could this enable in 10 years?

Return as JSON array of hypotheses."""

        user_prompt = f"""Generate {count} truly innovative hypotheses.

Think beyond incremental advances. Consider:
- What concepts from COMPLETELY DIFFERENT fields could apply here?
- What would be a COUNTERINTUITIVE but plausible hypothesis?
- What if the OPPOSITE of common wisdom is true?
- What combinations seem ABSURD but might actually work?

Be bold but intellectually honest. Acknowledge when hypotheses are highly speculative."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _evaluate_hypothesis_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Evaluate a hypothesis using LLM."""
        
        hypothesis_data = task.get("hypothesis", "")
        
        if not hypothesis_data:
            return AgentResponse.from_error(
                "Hypothesis data is required for evaluation",
                agent_id=self.agent_id,
            )

        hypothesis_text = ""
        if isinstance(hypothesis_data, dict):
            hypothesis_text = hypothesis_data.get("description", hypothesis_data.get("title", ""))
        elif hasattr(hypothesis_data, "description"):
            hypothesis_text = hypothesis_data.description
        else:
            hypothesis_text = str(hypothesis_data)

        if not self._llm:
            return AgentResponse.from_data(
                data={
                    "evaluation": "LLM not available for detailed evaluation",
                    "scores": {
                        "novelty": 0.5,
                        "feasibility": 0.5,
                        "logical_consistency": 0.5,
                    },
                },
                agent_id=self.agent_id,
            )

        system_prompt = """Evaluate this scientific hypothesis comprehensively.

## Evaluation Dimensions:

1. **Novelty Assessment**
   - How original is this hypothesis?
   - Has anything similar been proposed before?
   - What makes this innovative?

2. **Feasibility Assessment**
   - Can this hypothesis be tested empirically?
   - What data/resources are needed?
   - What are the practical challenges?

3. **Logical Consistency**
   - Is the reasoning sound?
   - Are there internal contradictions?
   - Does it align with established scientific principles?

4. **Testability**
   - What specific predictions follow?
   - Are the predictions falsifiable?
   - What experiments could test this?

5. **Potential Impact**
   - If validated, what would this mean?
   - Could this open new research areas?
   - What practical applications might emerge?

## Output Format:
{
    "overall_assessment": "brief summary",
    "scores": {
        "novelty": 0.0-1.0,
        "feasibility": 0.0-1.0,
        "logical_consistency": 0.0-1.0,
        "testability": 0.0-1.0,
        "potential_impact": 0.0-1.0
    },
    "justifications": {
        "novelty_justification": "...",
        "feasibility_justification": "...",
        "consistency_justification": "..."
    },
    "strengths": ["..."],
    "weaknesses": ["..."],
    "suggestions_for_improvement": ["..."]
}"""

        user_prompt = f"""Evaluate this hypothesis:

{hypothesis_text}

Provide a comprehensive, balanced evaluation. Be both critical and constructive."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _generate_predictions_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate testable predictions from a hypothesis using LLM."""
        
        hypothesis_text = task.get("hypothesis", "")
        count = task.get("count", 3)

        if not hypothesis_text:
            return AgentResponse.from_error(
                "Hypothesis text is required",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_data(
                data={
                    "predictions": [
                        {
                            "prediction_text": "If the hypothesis is true, then manipulating key variables will produce measurable changes in outcomes.",
                            "confidence": 0.5,
                        }
                    ],
                },
                agent_id=self.agent_id,
            )

        system_prompt = f"""Generate {count} SPECIFIC, TESTABLE predictions from this hypothesis.

## Principles for Good Predictions:
1. **SPECIFIC**: Name concrete variables and relationships
2. **MEASURABLE**: Identify how to operationalize each variable
3. **FALSIFIABLE**: State what would DISPROVE the prediction
4. **QUANTIFIABLE**: Suggest expected effect sizes or directions
5. **CONTEXTUAL**: Link directly to the hypothesis

## For Each Prediction, Provide:
- **prediction_text**: Clear statement of what is expected
- **independent_variables**: What is manipulated or compared
- **dependent_variables**: What outcomes are measured
- **expected_relationship**: Direction and expected magnitude (e.g., 'positive correlation', 'significant difference')
- **operationalization**: How to measure each variable
- **falsification_criteria**: What result would contradict this prediction
- **statistical_approach**: Suggested analysis method
- **confidence**: 0-1 score in this prediction

Return as JSON array of predictions."""

        user_prompt = f"""Generate {count} testable predictions from this hypothesis:

Hypothesis: {hypothesis_text}

Make each prediction:
- SPECIFIC (not vague)
- MEASURABLE (identifies concrete variables)
- FALSIFIABLE (states what would disprove it)
- DIRECTLY LINKED to the hypothesis"""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _design_experiments_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Design experiments for a hypothesis using LLM."""
        
        hypothesis_text = task.get("hypothesis", "")
        prediction_text = task.get("prediction", "")

        if not hypothesis_text:
            return AgentResponse.from_error(
                "Hypothesis text is required",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_data(
                data={
                    "experimental_designs": [
                        {
                            "design_type": "Pilot Study",
                            "description": "Small-scale study to test methodological approach",
                            "feasibility_score": 0.7,
                        }
                    ],
                },
                agent_id=self.agent_id,
            )

        system_prompt = """Design experiments to test this hypothesis and prediction.

## Design Considerations:

### Study Design Options:
- **Randomized Controlled Trial (RCT)**: Gold standard for causal inference
- **Observational Study**: When randomization isn't feasible
- **Quasi-Experimental**: Natural experiments
- **Correlational Study**: For initial exploration
- **Case Study**: Deep qualitative exploration
- **Mixed Methods**: Combining quantitative and qualitative

### Key Elements for Each Design:
1. **Study Type**: Primary design category
2. **Participants/Samples**: Who/what is studied, sample size estimate
3. **Independent Variables**: Manipulated or grouping variables
4. **Dependent Variables**: Outcome measures
5. **Control Variables**: What to hold constant
6. **Randomization**: How randomization is implemented (if applicable)
7. **Blinding**: Single, double, or none
8. **Data Collection Methods**: How data is gathered
9. **Statistical Analysis**: Planned analyses
10. **Expected Duration**: Timeline estimate
11. **Resource Requirements**: Data, equipment, personnel
12. **Ethical Considerations**: IRB, informed consent, risks
13. **Feasibility**: 0-1 score with justification
14. **Strengths & Limitations**: Balance assessment

## Output Format:
{
    "experimental_designs": [
        {
            "design_name": "e.g., 'Pilot Randomized Controlled Trial'",
            "design_type": "e.g., 'randomized_controlled_trial'",
            "description": "Detailed description",
            "participants": "Description of participants/samples",
            "sample_size_estimate": number,
            "independent_variables": ["list"],
            "dependent_variables": ["list"],
            "control_variables": ["list"],
            "randomization": "how randomization works",
            "blinding": "blinding approach",
            "data_collection_methods": ["list"],
            "statistical_analysis": "description",
            "expected_duration": "timeline",
            "resource_requirements": ["list"],
            "ethical_considerations": ["list"],
            "feasibility_score": 0.0-1.0,
            "feasibility_justification": "text",
            "strengths": ["list"],
            "limitations": ["list"],
            "priority": "high/medium/low"
        }
    ],
    "overall_recommendation": "text",
    "implementation_phases": ["phase 1", "phase 2", ...]
}"""

        context = f"Hypothesis: {hypothesis_text}"
        if prediction_text:
            context += f"\n\nSpecific Prediction to Test: {prediction_text}"

        user_prompt = f"""Design experiments to test this:

{context}

Provide 2-3 experimental designs of varying ambition:
1. **Pilot/Feasibility Study**: Small-scale, low-risk
2. **Confirmatory Study**: Full-scale, rigorous test
3. **Alternative Design**: Different methodological approach

For each, balance scientific rigor with practical feasibility."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _rank_hypotheses_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Rank hypotheses using LLM."""
        
        hypotheses = task.get("hypotheses", [])
        ranking_criteria = task.get("ranking_criteria", ["novelty", "feasibility", "impact"])
        weights = task.get("weights", {"novelty": 0.35, "feasibility": 0.30, "impact": 0.35})

        if not hypotheses:
            hypotheses = self._generated_hypotheses

        if not hypotheses:
            return AgentResponse.from_data(
                data={"ranked_hypotheses": [], "message": "No hypotheses to rank"},
                agent_id=self.agent_id,
            )

        if not self._llm:
            ranked = sorted(
                hypotheses,
                key=lambda h: h.calculate_overall_score() if hasattr(h, "calculate_overall_score") 
                else (h.novelty_score * weights["novelty"] + h.feasibility_score * weights["feasibility"]) 
                if hasattr(h, "novelty_score") else 0.5,
                reverse=True,
            )
            return AgentResponse.from_data(
                data={
                    "total_hypotheses": len(ranked),
                    "ranked_hypotheses": [
                        {"rank": i + 1, "hypothesis": self._hypothesis_to_dict(h)}
                        for i, h in enumerate(ranked)
                    ],
                },
                agent_id=self.agent_id,
            )

        hypotheses_for_llm = []
        for i, h in enumerate(hypotheses):
            if isinstance(h, dict):
                hypotheses_for_llm.append({
                    "index": i,
                    "title": h.get("title", "Untitled"),
                    "description": h.get("description", "")[:500],
                    "scores": {
                        "novelty": h.get("novelty_score", 0.5),
                        "feasibility": h.get("feasibility_score", 0.5),
                    },
                })
            elif hasattr(h, "title"):
                hypotheses_for_llm.append({
                    "index": i,
                    "title": h.title,
                    "description": h.description[:500],
                    "scores": {
                        "novelty": h.novelty_score,
                        "feasibility": h.feasibility_score,
                        "logical_consistency": h.logical_consistency_score,
                    },
                })

        system_prompt = f"""Rank these hypotheses based on scientific promise.

## Ranking Criteria (with weights):
"""
        for criterion in ranking_criteria:
            weight = weights.get(criterion, 1.0 / len(ranking_criteria))
            system_prompt += f"- **{criterion}**: weight = {weight}\n"

        system_prompt += f"""
## Hypotheses to Rank:
{str(hypotheses_for_llm)[:15000]}

## Task:
1. Rank the hypotheses in order of scientific promise
2. For each hypothesis, provide:
   - final_rank: 1 to N
   - justification: Why this rank
   - adjusted_score: 0-1 composite score
3. Identify the TOP hypothesis with detailed rationale
4. Note any hypotheses that seem particularly strong or weak

Return as JSON with:
- "ranked_hypotheses": Array with index, final_rank, justification, adjusted_score
- "top_hypothesis_index": Index of top hypothesis
- "overall_assessment": Brief summary
- "key_strengths_of_top": Why the top hypothesis is promising
"""

        user_prompt = f"""Rank these {len(hypotheses_for_llm)} hypotheses.

Consider:
- Scientific novelty and originality
- Feasibility of testing
- Potential impact if validated
- Logical coherence
- Alignment with research frontiers

Provide thoughtful rankings with justifications."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _generate_full_hypothesis(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate a complete hypothesis with predictions and experimental designs."""
        
        gap_context = task.get("gap_context", {})
        research_direction = task.get("research_direction", "")

        if not gap_context and not research_direction:
            return AgentResponse.from_error(
                "Either gap_context or research_direction is required",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return self._fallback_hypothesis_generation(
                gap_context if gap_context else {"gap_type": "exploratory", "gap_description": research_direction},
                1
            )[0] if self._fallback_hypothesis_generation(
                gap_context if gap_context else {"gap_type": "exploratory", "gap_description": research_direction},
                1
            ) else AgentResponse.from_error("Fallback generation failed", agent_id=self.agent_id)

        gap_description = gap_context.get("gap_description", "") if gap_context else ""
        gap_type = gap_context.get("gap_type", "exploratory") if gap_context else "exploratory"

        system_prompt = """Generate a COMPLETE scientific hypothesis package.

## Output Requirements:

### 1. HYPOTHESIS CORE
- hypothesis_title: Clear, descriptive title
- hypothesis_statement: Precise hypothesis statement
- hypothesis_type: theoretical/empirical/methodological/conceptual/cross_disciplinary
- theoretical_rationale: Theoretical grounding
- novelty_justification: Why this is innovative
- feasibility_justification: Why this is testable

### 2. SCORES (0-1)
- novelty_score
- feasibility_score
- logical_consistency_score

### 3. TESTABLE PREDICTIONS (3 minimum)
For each prediction:
- prediction_text: Specific prediction
- independent_variables: Variables manipulated
- dependent_variables: Outcomes measured
- expected_relationship: Expected direction/magnitude
- falsification_criteria: What would disprove it
- operationalization: How to measure
- confidence: 0-1

### 4. EXPERIMENTAL DESIGNS (2 minimum)
For each design:
- design_name: e.g., "Pilot RCT"
- design_type: Study type
- description: Detailed approach
- sample_size_estimate: Number
- key_variables: What's measured/manipulated
- statistical_approach: Analysis plan
- feasibility_score: 0-1
- strengths: List
- limitations: List

Return as nested JSON object."""

        context_parts = []
        if gap_description:
            context_parts.append(f"Knowledge Gap: {gap_description}")
        if gap_type:
            context_parts.append(f"Gap Type: {gap_type}")
        if research_direction:
            context_parts.append(f"Research Direction: {research_direction}")

        user_prompt = f"""Generate a complete hypothesis package.

Context:
{chr(10).join(context_parts)}

Generate a comprehensive, scientifically grounded hypothesis with:
- Clear theoretical rationale
- Specific testable predictions
- Practical experimental designs
- Honest assessment of strengths and limitations"""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _hypothesis_to_dict(self, hyp: EnhancedHypothesis) -> Dict[str, Any]:
        """Convert enhanced hypothesis to dictionary."""
        return {
            "id": hyp.id,
            "title": hyp.title,
            "description": hyp.description,
            "hypothesis_type": hyp.hypothesis_type,
            "source_knowledge_gap_id": hyp.source_knowledge_gap_id,
            "novelty_score": hyp.novelty_score,
            "feasibility_score": hyp.feasibility_score,
            "logical_consistency_score": hyp.logical_consistency_score,
            "novelty_justification": hyp.novelty_justification,
            "feasibility_justification": hyp.feasibility_justification,
            "overall_score": hyp.overall_score,
            "predictions": [
                {
                    "prediction_id": p.prediction_id,
                    "prediction_text": p.prediction_text,
                    "independent_variables": p.independent_variables,
                    "dependent_variables": p.dependent_variables,
                    "expected_relationship": p.expected_relationship,
                    "test_method": p.test_method,
                    "confidence": p.confidence,
                }
                for p in hyp.predictions
            ],
            "experimental_designs": [
                {
                    "design_id": d.design_id,
                    "design_type": d.design_type,
                    "description": d.description,
                    "required_data": d.required_data,
                    "control_variables": d.control_variables,
                    "statistical_approach": d.statistical_approach,
                    "feasibility_score": d.feasibility_score,
                }
                for d in hyp.experimental_designs
            ],
            "metadata": hyp.metadata,
            "created_at": hyp.created_at,
        }

    @property
    def generated_hypotheses(self) -> List[EnhancedHypothesis]:
        return self._generated_hypotheses.copy()

    def get_top_hypotheses(self, n: int = 5) -> List[EnhancedHypothesis]:
        ranked = sorted(
            self._generated_hypotheses,
            key=lambda h: h.overall_score,
            reverse=True,
        )
        return ranked[:n]

    def clear_hypotheses(self) -> None:
        self._generated_hypotheses = []
        self.logger.info("Cleared all generated hypotheses")
