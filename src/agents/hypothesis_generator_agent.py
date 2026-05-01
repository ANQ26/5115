import time
from typing import Any, Dict, List, Optional, Type, Union

from ..core import Hypothesis, KnowledgeGap
from ..models import KnowledgeGraph, SemanticModel, VectorStore
from ..tools import Config, Logger, Utils
from .agent_base import AgentBase, AgentMessage, AgentResponse, AgentStatus


class HypothesisGeneratorAgent(AgentBase):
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
            agent_type="hypothesis_generator",
            config=config,
            logger=logger,
        )

        self._knowledge_graph = knowledge_graph
        self._vector_store = vector_store
        self._semantic_model = semantic_model
        self._generated_hypotheses: List[Hypothesis] = []

    def get_capabilities(self) -> List[str]:
        return [
            "generate_hypotheses_from_knowledge_gaps",
            "create_cross_discipline_hypotheses",
            "formulate_testable_predictions",
            "design_experimental_approaches",
            "evaluate_hypothesis_novelty",
            "assess_hypothesis_feasibility",
            "rank_hypotheses_by_promise",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse(
                success=False,
                errors=["No task provided to HypothesisGeneratorAgent"],
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            if task_type == "generate_from_gaps":
                response = self._generate_from_gaps(task)
            elif task_type == "generate_cross_discipline":
                response = self._generate_cross_discipline(task)
            elif task_type == "evaluate_novelty":
                response = self._evaluate_novelty(task)
            elif task_type == "evaluate_feasibility":
                response = self._evaluate_feasibility(task)
            elif task_type == "formulate_predictions":
                response = self._formulate_predictions(task)
            elif task_type == "design_experiments":
                response = self._design_experiments(task)
            elif task_type == "rank_hypotheses":
                response = self._rank_hypotheses(task)
            elif task_type == "generate_with_llm":
                response = self._generate_with_llm(task)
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
            error_msg = f"HypothesisGeneratorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse(
                success=False,
                errors=[error_msg],
            )

    def _generate_from_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        knowledge_gaps = task.get("knowledge_gaps", [])
        max_hypotheses_per_gap = task.get(
            "max_hypotheses_per_gap",
            self.config.agent.hypothesis_generator.get("max_hypotheses_per_gap", 3),
        )

        if not knowledge_gaps:
            return AgentResponse(
                success=False,
                errors=["No knowledge gaps provided for hypothesis generation"],
            )

        generated_hypotheses = []

        for gap_data in knowledge_gaps:
            gap = self._parse_knowledge_gap(gap_data)
            if not gap:
                continue

            hypotheses = self._generate_hypotheses_for_gap(
                gap, max_hypotheses_per_gap
            )
            generated_hypotheses.extend(hypotheses)

        self._generated_hypotheses.extend(generated_hypotheses)

        return AgentResponse(
            success=True,
            data={
                "total_hypotheses": len(generated_hypotheses),
                "hypotheses": [h.to_dict() for h in generated_hypotheses],
            },
        )

    def _parse_knowledge_gap(self, gap_data: Any) -> Optional[KnowledgeGap]:
        if isinstance(gap_data, KnowledgeGap):
            return gap_data
        elif isinstance(gap_data, dict):
            return KnowledgeGap.from_dict(gap_data)
        return None

    def _generate_hypotheses_for_gap(
        self, gap: KnowledgeGap, count: int
    ) -> List[Hypothesis]:
        hypotheses = []

        for i in range(count):
            hypothesis = self._create_hypothesis_from_gap(gap, i)
            if hypothesis:
                hypotheses.append(hypothesis)

        return hypotheses

    def _create_hypothesis_from_gap(
        self, gap: KnowledgeGap, index: int
    ) -> Optional[Hypothesis]:
        gap_type = gap.gap_type

        if gap_type == "disconnected_components":
            return self._create_bridge_hypothesis(gap, index)
        elif gap_type == "critical_bridge":
            return self._create_validation_hypothesis(gap, index)
        elif gap_type == "isolated_concept":
            return self._create_connection_hypothesis(gap, index)
        elif gap_type == "semantic_discontinuity":
            return self._create_analogy_hypothesis(gap, index)
        else:
            return self._create_generic_hypothesis(gap, index)

    def _create_bridge_hypothesis(self, gap: KnowledgeGap, index: int) -> Hypothesis:
        source_concepts = gap.source_concepts[:3]
        target_concepts = gap.target_concepts[:3]

        hypothesis_templates = [
            "There exists a latent relationship between concepts from domain A and domain B that could explain phenomena observed in both fields.",
            "Mechanisms observed in domain A may be applicable to solving problems in domain B through analogical transfer.",
            "Integrating theories from domain A and domain B could lead to a more comprehensive understanding of the underlying principles.",
        ]

        template = hypothesis_templates[index % len(hypothesis_templates)]

        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Bridge Hypothesis: Connecting disconnected knowledge domains",
            description=(
                f"Based on the identified knowledge gap: {gap.description}. "
                f"{template} "
                f"Source concepts: {', '.join(map(str, source_concepts))}. "
                f"Target concepts: {', '.join(map(str, target_concepts))}."
            ),
            source_knowledge_gap_id=gap.id,
            novelty_score=0.85,
            feasibility_score=0.6,
            logical_consistency_score=0.75,
            metadata={
                "gap_type": gap_type,
                "generation_index": index,
            },
        )
        hypothesis.calculate_overall_score()

        return hypothesis

    def _create_validation_hypothesis(self, gap: KnowledgeGap, index: int) -> Hypothesis:
        hypothesis_templates = [
            "The critical connection between these concepts can be empirically validated through targeted experiments.",
            "Strengthening this bridge connection would lead to significant advances in both related fields.",
            "Alternative pathways exist that could serve as substitutes for this critical connection.",
        ]

        template = hypothesis_templates[index % len(hypothesis_templates)]

        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Validation Hypothesis: Testing critical connection",
            description=(
                f"Based on the identified critical bridge: {gap.description}. "
                f"{template}"
            ),
            source_knowledge_gap_id=gap.id,
            novelty_score=0.7,
            feasibility_score=0.8,
            logical_consistency_score=0.9,
            metadata={
                "gap_type": gap_type,
                "generation_index": index,
            },
        )
        hypothesis.calculate_overall_score()

        return hypothesis

    def _create_connection_hypothesis(self, gap: KnowledgeGap, index: int) -> Hypothesis:
        hypothesis_templates = [
            "This isolated concept could be connected to existing knowledge through transfer learning from analogous domains.",
            "The isolated concept represents a novel paradigm that requires re-framing existing theoretical frameworks.",
            "Methodologies from other disciplines could be adapted to investigate this isolated concept.",
        ]

        template = hypothesis_templates[index % len(hypothesis_templates)]

        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Connection Hypothesis: Bridging isolated concept",
            description=(
                f"Based on the identified isolated concept: {gap.description}. "
                f"{template}"
            ),
            source_knowledge_gap_id=gap.id,
            novelty_score=0.9,
            feasibility_score=0.5,
            logical_consistency_score=0.7,
            metadata={
                "gap_type": gap_type,
                "generation_index": index,
            },
        )
        hypothesis.calculate_overall_score()

        return hypothesis

    def _create_analogy_hypothesis(self, gap: KnowledgeGap, index: int) -> Hypothesis:
        hypothesis_templates = [
            "Despite semantic differences, these clusters share underlying structural patterns that could be exploited.",
            "Conceptual metaphors from one semantic cluster could illuminate understanding in the other cluster.",
            "A unifying framework could reconcile the apparent semantic discontinuities between these clusters.",
        ]

        template = hypothesis_templates[index % len(hypothesis_templates)]

        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Analogy Hypothesis: Reconciling semantic clusters",
            description=(
                f"Based on the identified semantic discontinuity: {gap.description}. "
                f"{template}"
            ),
            source_knowledge_gap_id=gap.id,
            novelty_score=0.8,
            feasibility_score=0.65,
            logical_consistency_score=0.8,
            metadata={
                "gap_type": gap_type,
                "generation_index": index,
            },
        )
        hypothesis.calculate_overall_score()

        return hypothesis

    def _create_generic_hypothesis(self, gap: KnowledgeGap, index: int) -> Hypothesis:
        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Exploratory Hypothesis from Knowledge Gap",
            description=(
                f"Based on the knowledge gap: {gap.description}. "
                f"Systematic investigation of this gap could reveal new theoretical connections "
                f"or practical applications that bridge the identified disconnect."
            ),
            source_knowledge_gap_id=gap.id,
            novelty_score=0.75,
            feasibility_score=0.7,
            logical_consistency_score=0.8,
            metadata={
                "gap_type": gap.gap_type,
                "generation_index": index,
            },
        )
        hypothesis.calculate_overall_score()

        return hypothesis

    def _generate_cross_discipline(self, task: Dict[str, Any]) -> AgentResponse:
        domain_a = task.get("domain_a", "")
        domain_b = task.get("domain_b", "")

        if not domain_a or not domain_b:
            return AgentResponse(
                success=False,
                errors=["Both domain_a and domain_b are required for cross-discipline hypothesis generation"],
            )

        hypothesis = Hypothesis(
            id=Utils.generate_id("hyp"),
            title=f"Cross-Discipline Hypothesis: {domain_a} x {domain_b}",
            description=(
                f"Concepts and methodologies from {domain_a} can be successfully applied "
                f"to address outstanding problems in {domain_b}. "
                f"This transfer of knowledge could lead to breakthrough innovations "
                f"that would not be possible within either discipline alone."
            ),
            novelty_score=0.92,
            feasibility_score=0.55,
            logical_consistency_score=0.7,
            metadata={
                "hypothesis_type": "cross_discipline",
                "domain_a": domain_a,
                "domain_b": domain_b,
            },
        )
        hypothesis.calculate_overall_score()

        self._generated_hypotheses.append(hypothesis)

        return AgentResponse(
            success=True,
            data={
                "hypothesis": hypothesis.to_dict(),
            },
        )

    def _evaluate_novelty(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")
        if not hypothesis_data:
            return AgentResponse(
                success=False,
                errors=["Hypothesis data is required for novelty evaluation"],
            )

        if self._vector_store:
            description = ""
            if isinstance(hypothesis_data, dict):
                description = hypothesis_data.get("description", "")
            elif hasattr(hypothesis_data, "description"):
                description = hypothesis_data.description

            if description:
                similar_docs = self._vector_store.search(description, top_k=5)
                max_similarity = max(
                    [doc.get("similarity", 0) for doc in similar_docs],
                    default=0,
                )
                novelty_score = 1.0 - max_similarity
            else:
                novelty_score = 0.5
        else:
            novelty_score = 0.7

        return AgentResponse(
            success=True,
            data={
                "novelty_score": novelty_score,
                "assessment": (
                    "Highly novel" if novelty_score > 0.8
                    else "Moderately novel" if novelty_score > 0.5
                    else "Low novelty"
                ),
            },
        )

    def _evaluate_feasibility(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")

        feasibility_factors = {
            "data_availability": task.get("data_availability", 0.5),
            "methodological_readiness": task.get("methodological_readiness", 0.5),
            "resource_availability": task.get("resource_availability", 0.5),
            "ethical_feasibility": task.get("ethical_feasibility", 0.8),
        }

        feasibility_score = sum(feasibility_factors.values()) / len(feasibility_factors)

        return AgentResponse(
            success=True,
            data={
                "feasibility_score": feasibility_score,
                "factor_scores": feasibility_factors,
                "assessment": (
                    "Highly feasible" if feasibility_score > 0.8
                    else "Moderately feasible" if feasibility_score > 0.5
                    else "Low feasibility"
                ),
            },
        )

    def _formulate_predictions(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")

        predictions = [
            "If the hypothesis is correct, then manipulating variable X should result in measurable change in outcome Y.",
            "Correlations observed in dataset A should also be detectable in independent dataset B.",
            "Interventions designed based on this hypothesis should produce statistically significant effects compared to control conditions.",
        ]

        if isinstance(hypothesis_data, dict):
            hypothesis_id = hypothesis_data.get("id")
        elif hasattr(hypothesis_data, "id"):
            hypothesis_id = hypothesis_data.id
        else:
            hypothesis_id = None

        return AgentResponse(
            success=True,
            data={
                "hypothesis_id": hypothesis_id,
                "predictions": predictions,
                "prediction_count": len(predictions),
            },
        )

    def _design_experiments(self, task: Dict[str, Any]) -> AgentResponse:
        hypothesis_data = task.get("hypothesis")

        experiments = [
            {
                "name": "Pilot Study",
                "description": "Small-scale experiment to test methodological approach and estimate effect sizes.",
                "expected_results": "Preliminary data indicating feasibility and potential effect directions.",
                "priority": "High",
            },
            {
                "name": "Confirmatory Experiment",
                "description": "Full-scale experiment with adequate statistical power to test the hypothesis.",
                "expected_results": "Statistically significant results confirming or disconfirming the hypothesis.",
                "priority": "High",
            },
            {
                "name": "Replication Study",
                "description": "Independent replication to verify the robustness of findings.",
                "expected_results": "Consistent results across different samples or conditions.",
                "priority": "Medium",
            },
        ]

        return AgentResponse(
            success=True,
            data={
                "experiments": experiments,
                "experiment_count": len(experiments),
            },
        )

    def _rank_hypotheses(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._generated_hypotheses:
            return AgentResponse(
                success=True,
                data={"ranked_hypotheses": [], "message": "No hypotheses to rank"},
            )

        weights = {
            "novelty": task.get("novelty_weight", 0.35),
            "feasibility": task.get("feasibility_weight", 0.30),
            "logical_consistency": task.get("logical_consistency_weight", 0.20),
            "overall": task.get("overall_weight", 0.15),
        }

        ranked = sorted(
            self._generated_hypotheses,
            key=lambda h: (
                h.novelty_score * weights["novelty"]
                + h.feasibility_score * weights["feasibility"]
                + h.logical_consistency_score * weights["logical_consistency"]
                + h.overall_score * weights["overall"]
            ),
            reverse=True,
        )

        return AgentResponse(
            success=True,
            data={
                "total_hypotheses": len(ranked),
                "ranking_weights": weights,
                "ranked_hypotheses": [
                    {
                        "rank": i + 1,
                        "hypothesis_id": h.id,
                        "title": h.title,
                        "overall_score": h.overall_score,
                        "novelty_score": h.novelty_score,
                        "feasibility_score": h.feasibility_score,
                        "logical_consistency_score": h.logical_consistency_score,
                    }
                    for i, h in enumerate(ranked)
                ],
            },
        )

    def _generate_with_llm(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._llm:
            return AgentResponse(
                success=False,
                errors=["LLM not available for hypothesis generation"],
            )

        context = task.get("context", "")
        research_question = task.get("research_question", "")

        system_template = """You are a creative scientific hypothesis generator. 
Your role is to generate innovative, testable scientific hypotheses based on the provided context and research questions.

For each hypothesis, provide:
1. A clear statement of the hypothesis
2. The underlying rationale or theoretical basis
3. Testable predictions that would follow if the hypothesis is true
4. Potential experimental approaches to test the hypothesis

Be creative but grounded in scientific plausibility. Focus on hypotheses that could lead to significant advances if validated."""

        human_template = """Context:
{context}

Research Question:
{research_question}

Generate innovative scientific hypotheses:"""

        prompt = self.create_prompt(system_template, human_template)

        response = self.invoke_llm(
            prompt,
            context=context,
            research_question=research_question,
        )

        return response

    @property
    def generated_hypotheses(self) -> List[Hypothesis]:
        return self._generated_hypotheses.copy()
