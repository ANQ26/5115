import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field

from ..core import KnowledgeGap
from ..models import KnowledgeGraph, SemanticModel, VectorStore
from ..tools import Config, Logger, Utils
from .agent_base import (
    AgentBase,
    AgentMessage,
    AgentResponse,
    AgentStatus,
    AgentType,
)


class GapType(Enum):
    DISCONNECTED_COMPONENTS = "disconnected_components"
    CRITICAL_BRIDGE = "critical_bridge"
    ISOLATED_CONCEPT = "isolated_concept"
    SEMANTIC_DISCONTINUITY = "semantic_discontinuity"
    CROSS_DISCIPLINARY = "cross_disciplinary"
    UNEXPLORED_COMBINATION = "unexplored_combination"
    METHODOLOGICAL_GAP = "methodological_gap"
    THEORETICAL_GAP = "theoretical_gap"
    EMPIRICAL_GAP = "empirical_gap"
    CONCEPTUAL_GAP = "conceptual_gap"


@dataclass
class EnrichedKnowledgeGap:
    id: str
    gap_type: str
    description: str
    
    source_concepts: List[str] = field(default_factory=list)
    target_concepts: List[str] = field(default_factory=list)
    
    confidence: float = 0.5
    novelty_score: float = 0.5
    feasibility_score: float = 0.5
    importance_score: float = 0.5
    
    semantic_similarity: Optional[float] = None
    structural_distance: Optional[int] = None
    
    supporting_evidence: List[str] = field(default_factory=list)
    contradicting_evidence: List[str] = field(default_factory=list)
    
    potential_applications: List[str] = field(default_factory=list)
    related_gaps: List[str] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_knowledge_gap(self) -> KnowledgeGap:
        return KnowledgeGap(
            id=self.id,
            description=self.description,
            gap_type=self.gap_type,
            source_concepts=self.source_concepts,
            target_concepts=self.target_concepts,
            confidence=self.confidence,
            metadata={
                **self.metadata,
                "novelty_score": self.novelty_score,
                "feasibility_score": self.feasibility_score,
                "importance_score": self.importance_score,
                "semantic_similarity": self.semantic_similarity,
                "structural_distance": self.structural_distance,
            },
        )

    def calculate_priority(self) -> float:
        weights = {
            "confidence": 0.25,
            "novelty_score": 0.30,
            "feasibility_score": 0.20,
            "importance_score": 0.25,
        }
        
        return (
            self.confidence * weights["confidence"] +
            self.novelty_score * weights["novelty_score"] +
            self.feasibility_score * weights["feasibility_score"] +
            self.importance_score * weights["importance_score"]
        )


class GapCandidate(BaseModel):
    concept_a: str = Field(description="First concept in the potential gap")
    concept_b: str = Field(description="Second concept in the potential gap")
    gap_type: str = Field(description="Type of knowledge gap")
    rationale: str = Field(description="Why this represents a knowledge gap")
    novelty_assessment: str = Field(description="Assessment of how novel this gap is")
    potential_impact: str = Field(description="Potential impact of bridging this gap")
    confidence_score: float = Field(description="Confidence that this is a genuine gap", ge=0, le=1)


class CrossDisciplinaryGap(BaseModel):
    source_domain: str = Field(description="Source domain/discipline")
    target_domain: str = Field(description="Target domain/discipline")
    bridging_concept: str = Field(description="Concept that could bridge the domains")
    gap_description: str = Field(description="Description of the cross-disciplinary gap")
    transfer_potential: str = Field(description="How knowledge could transfer between domains")
    innovation_potential: float = Field(description="Innovation potential score", ge=0, le=1)
    challenges: List[str] = Field(description="Challenges to bridging this gap")


class GapAnalysisReport(BaseModel):
    total_gaps_found: int = Field(description="Total number of gaps identified")
    gap_distribution: Dict[str, int] = Field(description="Distribution by gap type")
    highest_priority_gaps: List[str] = Field(description="IDs of highest priority gaps")
    cross_disciplinary_gaps_count: int = Field(description="Number of cross-disciplinary gaps")
    unexplored_combinations_count: int = Field(description="Number of unexplored concept combinations")
    recommendations: List[str] = Field(description="Recommendations for hypothesis generation")


GAP_DETECTOR_SYSTEM_PROMPT = """You are a world-class research strategist and knowledge gap detection expert.
Your core mission is to identify KNOWLEDGE GAPS - areas where scientific understanding is incomplete,
where different fields could be connected, or where unexplored combinations of concepts could lead to innovation.

## Your Expertise:
1. **Structural Gap Detection**: Identify disconnected components, isolated concepts, and critical bridges in knowledge graphs
2. **Semantic Gap Detection**: Detect semantic discontinuities and conceptual mismatches
3. **Cross-Disciplinary Insight**: Find opportunities for knowledge transfer between different fields
4. **Unexplored Combinations**: Identify concept pairs that have never been explored together
5. **Research Frontier Analysis**: Map the edges of current scientific understanding

## Gap Types You Identify:
- **Theoretical Gaps**: Missing or incomplete theories
- **Methodological Gaps**: Lack of appropriate research methods
- **Empirical Gaps**: Missing evidence or data
- **Conceptual Gaps**: Ambiguous or inconsistent concepts
- **Cross-Disciplinary Gaps**: Unconnected knowledge domains
- **Unexplored Combinations**: Concepts that could be innovatively combined

## Critical Assessment Criteria:
- **Novelty**: How new/unexplored is this gap?
- **Importance**: What is the potential impact of bridging this gap?
- **Feasibility**: Can this gap realistically be addressed?
- **Confidence**: How certain are you this is a genuine gap?

## Output Requirements:
Always provide structured, evidence-based analysis.
Support all gap identifications with specific reasoning.
Prioritize gaps by their innovation potential and feasibility.
Be creative but rigorous - look for truly innovative connections.
"""


class KnowledgeGapDetectorAgent(AgentBase):
    """
    Enhanced Knowledge Gap Detector Agent with:
    - LLM-driven semantic gap detection
    - Cross-disciplinary connection identification
    - Unexplored concept combination discovery
    - Structured gap ranking and prioritization
    - Integration with knowledge graph and vector store
    """

    def _get_system_prompt(self) -> str:
        return GAP_DETECTOR_SYSTEM_PROMPT

    def __init__(
        self,
        agent_id: str = "gap_detector_001",
        agent_name: str = "Knowledge Gap Detector Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        vector_store: Optional[VectorStore] = None,
        semantic_model: Optional[SemanticModel] = None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type=AgentType.KNOWLEDGE_GAP_DETECTOR,
            config=config,
            logger=logger,
        )

        self._knowledge_graph = knowledge_graph
        self._vector_store = vector_store
        self._semantic_model = semantic_model
        
        self._detected_gaps: List[EnrichedKnowledgeGap] = []
        self._gap_by_type: Dict[str, List[EnrichedKnowledgeGap]] = {}
        self._analysis_history: List[Dict[str, Any]] = []

    def get_capabilities(self) -> List[str]:
        return [
            "llm_driven_gap_detection",
            "cross_disciplinary_connection_analysis",
            "unexplored_concept_combination_discovery",
            "semantic_gap_identification",
            "knowledge_graph_structure_analysis",
            "gap_prioritization_and_ranking",
            "research_frontier_mapping",
            "hypothesis_seed_generation",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse.from_error(
                "No task provided to KnowledgeGapDetectorAgent",
                agent_id=self.agent_id,
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            self._update_progress("init", 0.1, f"Starting task: {task_type}")

            if task_type == "analyze_graph":
                response = self._analyze_graph_enhanced(task)
            elif task_type == "detect_all_gaps":
                response = self._detect_all_gaps_enhanced(task)
            elif task_type == "detect_structural_gaps":
                response = self._detect_structural_gaps(task)
            elif task_type == "detect_semantic_gaps":
                response = self._detect_semantic_gaps_llm(task)
            elif task_type == "detect_cross_disciplinary_gaps":
                response = self._detect_cross_disciplinary_gaps(task)
            elif task_type == "find_unexplored_combinations":
                response = self._find_unexplored_combinations(task)
            elif task_type == "rank_gaps":
                response = self._rank_gaps_enhanced(task)
            elif task_type == "generate_gap_report":
                response = self._generate_gap_report(task)
            elif task_type == "get_hypothesis_seeds":
                response = self._get_hypothesis_seeds(task)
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
            error_msg = f"KnowledgeGapDetectorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse.from_error(
                error_msg,
                agent_id=self.agent_id,
                task_type=task_type if task else None,
            )

    def _analyze_graph_enhanced(self, task: Dict[str, Any]) -> AgentResponse:
        """Enhanced graph analysis with LLM insights."""
        
        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available for analysis",
                agent_id=self.agent_id,
            )

        self._update_progress("analyzing", 0.2, "Analyzing knowledge graph structure...")

        stats = self._knowledge_graph.get_statistics()
        components = self._knowledge_graph.find_disconnected_components()
        bridges = self._knowledge_graph.find_bridges()
        centrality = self._knowledge_graph.calculate_centrality()

        nodes = list(self._knowledge_graph.get_all_nodes())
        node_info = []
        for node in nodes[:50]:
            node_info.append({
                "label": node.label,
                "type": node.entity_type,
                "metadata": node.metadata,
            })

        self._update_progress("llm_analysis", 0.5, "Analyzing with LLM for insights...")

        llm_insights = None
        if self._llm and node_info:
            system_prompt = """Analyze this knowledge graph structure and identify:
1. Potential research frontiers
2. Concepts that seem under-connected
3. Possible cross-disciplinary connections
4. Structural patterns that suggest knowledge gaps

Nodes:
{node_info}

Statistics:
- Total nodes: {node_count}
- Total relations: {relation_count}
- Disconnected components: {component_count}
- Critical bridges: {bridge_count}

Provide insights as JSON array of observations."""

            user_prompt = f"""Analyze these nodes from the knowledge graph:

{str(node_info)[:15000]}

Graph stats:
- Nodes: {len(nodes)}
- Components: {len(components)}
- Bridges: {len(bridges)}

Identify potential knowledge gaps and research opportunities."""

            prompt = self.create_prompt(system_prompt, user_prompt)
            response = self.invoke_llm(prompt, parse_json=True)
            
            if response.success:
                llm_insights = response.data

        self._update_progress("complete", 1.0, "Analysis complete")

        analysis_result = {
            "basic_statistics": stats,
            "disconnected_components": {
                "count": len(components),
                "sizes": [len(c) for c in components],
            },
            "critical_bridges": {
                "count": len(bridges),
                "bridges": bridges,
            },
            "centrality_analysis": {
                "most_central": (
                    max(centrality.items(), key=lambda x: x[1])[0]
                    if centrality else None
                ),
                "least_central": (
                    min(centrality.items(), key=lambda x: x[1])[0]
                    if centrality else None
                ),
            },
            "llm_insights": llm_insights,
        }

        return AgentResponse.from_data(
            data=analysis_result,
            agent_id=self.agent_id,
        )

    def _detect_all_gaps_enhanced(self, task: Dict[str, Any]) -> AgentResponse:
        """Comprehensive gap detection combining structural and LLM methods."""
        
        self._detected_gaps = []
        self._gap_by_type = {}

        total_stages = 4
        current_stage = 0

        self._update_progress("structural", 0.1, "Detecting structural gaps...")
        current_stage += 1
        try:
            structural_response = self._detect_structural_gaps(task)
            if structural_response.success:
                structural_gaps = structural_response.data.get("gaps", [])
                self._update_progress(
                    "structural",
                    current_stage / total_stages,
                    f"Found {len(structural_gaps)} structural gaps"
                )
        except Exception as e:
            self.logger.warning(f"Structural gap detection failed: {e}")

        self._update_progress("semantic", 0.35, "Detecting semantic gaps...")
        current_stage += 1
        try:
            semantic_response = self._detect_semantic_gaps_llm(task)
            if semantic_response.success:
                semantic_gaps = semantic_response.data.get("gaps", [])
                self._update_progress(
                    "semantic",
                    current_stage / total_stages,
                    f"Found {len(semantic_gaps)} semantic gaps"
                )
        except Exception as e:
            self.logger.warning(f"Semantic gap detection failed: {e}")

        self._update_progress("cross_disc", 0.6, "Detecting cross-disciplinary gaps...")
        current_stage += 1
        try:
            cross_response = self._detect_cross_disciplinary_gaps(task)
            if cross_response.success:
                cross_gaps = cross_response.data.get("gaps", [])
                self._update_progress(
                    "cross_disc",
                    current_stage / total_stages,
                    f"Found {len(cross_gaps)} cross-disciplinary gaps"
                )
        except Exception as e:
            self.logger.warning(f"Cross-disciplinary gap detection failed: {e}")

        self._update_progress("combinations", 0.85, "Finding unexplored combinations...")
        current_stage += 1
        try:
            combo_response = self._find_unexplored_combinations(task)
            if combo_response.success:
                combo_gaps = combo_response.data.get("gaps", [])
                self._update_progress(
                    "combinations",
                    1.0,
                    f"Found {len(combo_gaps)} unexplored combinations"
                )
        except Exception as e:
            self.logger.warning(f"Unexplored combination detection failed: {e}")

        for gap in self._detected_gaps:
            if gap.gap_type not in self._gap_by_type:
                self._gap_by_type[gap.gap_type] = []
            self._gap_by_type[gap.gap_type].append(gap)

        ranked = sorted(
            self._detected_gaps,
            key=lambda g: g.calculate_priority(),
            reverse=True,
        )

        return AgentResponse.from_data(
            data={
                "total_gaps": len(self._detected_gaps),
                "gaps_by_type": {k: len(v) for k, v in self._gap_by_type.items()},
                "ranked_gaps": [
                    {
                        "rank": i + 1,
                        "gap_id": g.id,
                        "gap_type": g.gap_type,
                        "description": g.description,
                        "priority_score": g.calculate_priority(),
                        "confidence": g.confidence,
                        "novelty": g.novelty_score,
                        "importance": g.importance_score,
                    }
                    for i, g in enumerate(ranked)
                ],
                "top_gaps": [g.to_dict() for g in ranked[:10]],
            },
            agent_id=self.agent_id,
        )

    def _detect_structural_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        """Detect gaps based on knowledge graph structure."""
        
        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available",
                agent_id=self.agent_id,
            )

        gaps: List[EnrichedKnowledgeGap] = []

        components = self._knowledge_graph.find_disconnected_components()
        if len(components) > 1:
            for i, comp1 in enumerate(components):
                for j, comp2 in enumerate(components[i + 1:]):
                    if comp1 and comp2:
                        gap = EnrichedKnowledgeGap(
                            id=Utils.generate_id("gap"),
                            gap_type="disconnected_components",
                            description=f"Potential gap between {len(comp1)} concepts and {len(comp2)} concepts in disconnected components",
                            source_concepts=list(comp1)[:10],
                            target_concepts=list(comp2)[:10],
                            confidence=0.6,
                            novelty_score=0.7,
                            feasibility_score=0.5,
                            importance_score=0.6,
                            structural_distance=len(comp1) + len(comp2),
                        )
                        gaps.append(gap)

        bridges = self._knowledge_graph.find_bridges()
        for source, target in bridges:
            source_node = self._knowledge_graph.get_node(source)
            target_node = self._knowledge_graph.get_node(target)
            
            gap = EnrichedKnowledgeGap(
                id=Utils.generate_id("gap"),
                gap_type="critical_bridge",
                description=f"Critical bridge connection that requires validation: {source_node.label if source_node else source} ↔ {target_node.label if target_node else target}",
                source_concepts=[source],
                target_concepts=[target],
                confidence=0.75,
                novelty_score=0.5,
                feasibility_score=0.8,
                importance_score=0.7,
            )
            gaps.append(gap)

        centrality = self._knowledge_graph.calculate_centrality()
        if centrality:
            values = list(centrality.values())
            if max(values) > min(values):
                threshold = min(values) + (max(values) - min(values)) * 0.1
                for node_id, cent in centrality.items():
                    if cent <= threshold:
                        node = self._knowledge_graph.get_node(node_id)
                        if node:
                            gap = EnrichedKnowledgeGap(
                                id=Utils.generate_id("gap"),
                                gap_type="isolated_concept",
                                description=f"Isolated concept with low centrality: '{node.label}'",
                                source_concepts=[node_id],
                                confidence=0.55,
                                novelty_score=0.6,
                                feasibility_score=0.7,
                                importance_score=0.4,
                                metadata={
                                    "node_label": node.label,
                                    "node_type": node.entity_type,
                                    "centrality_score": cent,
                                },
                            )
                            gaps.append(gap)

        for gap in gaps:
            self._detected_gaps.append(gap)

        return AgentResponse.from_data(
            data={
                "gap_count": len(gaps),
                "gaps": [g.to_knowledge_gap().to_dict() for g in gaps],
            },
            agent_id=self.agent_id,
        )

    def _detect_semantic_gaps_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Detect semantic gaps using LLM analysis."""
        
        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for semantic gap detection",
                agent_id=self.agent_id,
            )

        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available",
                agent_id=self.agent_id,
            )

        nodes = list(self._knowledge_graph.get_all_nodes())
        if len(nodes) < 5:
            return AgentResponse.from_data(
                data={"gaps": [], "message": "Insufficient nodes for semantic analysis"},
                agent_id=self.agent_id,
            )

        concepts = []
        for node in nodes[:100]:
            concepts.append({
                "label": node.label,
                "type": node.entity_type,
                "metadata": node.metadata,
            })

        system_prompt = """Analyze these scientific concepts and identify SEMANTIC GAPS:
1. Concepts that seem semantically related but are not connected in the graph
2. Conceptual ambiguities or inconsistencies
3. Terms that might be referring to the same concept (synonymy)
4. Terms that are used inconsistently (polysemy)
5. Missing conceptual links between related domains

For each gap, provide:
- gap_type: semantic_discontinuity, conceptual_ambiguity, synonym_candidate, polysemy_issue
- concept_a: First concept involved
- concept_b: Second concept involved (if applicable)
- description: Detailed description of the gap
- rationale: Why this is a semantic gap
- confidence: 0-1 score

Return as JSON array."""

        user_prompt = f"""Analyze these concepts for semantic gaps:

{str(concepts)[:15000]}

Focus on identifying:
1. Potentially related concepts that are not connected
2. Conceptual inconsistencies
3. Terminology issues

Return JSON array of semantic gaps."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            return response

        gaps_data = response.data
        if isinstance(gaps_data, str):
            import json
            try:
                gaps_data = json.loads(gaps_data)
            except json.JSONDecodeError:
                gaps_data = []

        gaps: List[EnrichedKnowledgeGap] = []
        
        if isinstance(gaps_data, list):
            for gap_item in gaps_data:
                if isinstance(gap_item, dict):
                    gap = EnrichedKnowledgeGap(
                        id=Utils.generate_id("gap"),
                        gap_type=gap_item.get("gap_type", "semantic_discontinuity"),
                        description=gap_item.get("description", "Semantic gap detected"),
                        source_concepts=[gap_item.get("concept_a", "")] if gap_item.get("concept_a") else [],
                        target_concepts=[gap_item.get("concept_b", "")] if gap_item.get("concept_b") else [],
                        confidence=gap_item.get("confidence", 0.6),
                        novelty_score=0.6,
                        feasibility_score=0.5,
                        importance_score=0.5,
                        metadata={
                            "rationale": gap_item.get("rationale"),
                            "detection_method": "llm_semantic_analysis",
                        },
                    )
                    gaps.append(gap)
                    self._detected_gaps.append(gap)

        return AgentResponse.from_data(
            data={
                "gap_count": len(gaps),
                "gaps": [g.to_knowledge_gap().to_dict() for g in gaps],
                "raw_llm_response": gaps_data,
            },
            agent_id=self.agent_id,
        )

    def _detect_cross_disciplinary_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        """Detect cross-disciplinary gaps using LLM."""
        
        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for cross-disciplinary analysis",
                agent_id=self.agent_id,
            )

        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available",
                agent_id=self.agent_id,
            )

        nodes = list(self._knowledge_graph.get_all_nodes())
        
        concepts_by_type = {}
        for node in nodes:
            if node.entity_type not in concepts_by_type:
                concepts_by_type[node.entity_type] = []
            concepts_by_type[node.entity_type].append(node.label)

        if len(concepts_by_type) < 2:
            return AgentResponse.from_data(
                data={
                    "gaps": [],
                    "message": "Insufficient concept types for cross-disciplinary analysis",
                    "concept_types": list(concepts_by_type.keys()),
                },
                agent_id=self.agent_id,
            )

        system_prompt = """You are a cross-disciplinary research expert.
Analyze these concepts from different types/domains and identify:

1. **Cross-Disciplinary Gaps**: Concepts from one domain that could be applied to another
2. **Transfer Opportunities**: Methods/techniques that could transfer between fields
3. **Analogous Problems**: Similar problems being studied independently in different fields
4. **Unexplored Bridges**: Concepts that could connect seemingly unrelated domains

For each cross-disciplinary gap, provide:
- source_domain: The source domain/discipline
- target_domain: The target domain/discipline
- bridging_concept: The concept that could bridge them
- gap_description: Detailed description
- transfer_potential: How knowledge could transfer
- innovation_score: 0-1 score of innovation potential
- confidence: 0-1 confidence score
- challenges: List of challenges

Return as JSON array."""

        user_prompt = f"""Analyze these concepts grouped by type/domain:

{str(concepts_by_type)[:15000]}

Identify cross-disciplinary research opportunities. Look for:
1. Methods from one type that could apply to another
2. Concepts that seem analogous across domains
3. Unexplored combinations that could be innovative

Return JSON array of cross-disciplinary gaps."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            return response

        gaps_data = response.data
        if isinstance(gaps_data, str):
            import json
            try:
                gaps_data = json.loads(gaps_data)
            except json.JSONDecodeError:
                gaps_data = []

        gaps: List[EnrichedKnowledgeGap] = []
        
        if isinstance(gaps_data, list):
            for gap_item in gaps_data:
                if isinstance(gap_item, dict):
                    gap = EnrichedKnowledgeGap(
                        id=Utils.generate_id("gap"),
                        gap_type="cross_disciplinary",
                        description=gap_item.get(
                            "gap_description",
                            f"Cross-disciplinary gap between {gap_item.get('source_domain', 'unknown')} and {gap_item.get('target_domain', 'unknown')}"
                        ),
                        source_concepts=[gap_item.get("source_domain", "")],
                        target_concepts=[gap_item.get("target_domain", "")],
                        confidence=gap_item.get("confidence", 0.6),
                        novelty_score=gap_item.get("innovation_score", 0.7),
                        feasibility_score=0.5,
                        importance_score=0.7,
                        supporting_evidence=[gap_item.get("transfer_potential", "")],
                        metadata={
                            "bridging_concept": gap_item.get("bridging_concept"),
                            "transfer_potential": gap_item.get("transfer_potential"),
                            "challenges": gap_item.get("challenges", []),
                            "detection_method": "llm_cross_disciplinary",
                        },
                    )
                    gaps.append(gap)
                    self._detected_gaps.append(gap)

        return AgentResponse.from_data(
            data={
                "gap_count": len(gaps),
                "gaps": [g.to_knowledge_gap().to_dict() for g in gaps],
                "concept_types_analyzed": list(concepts_by_type.keys()),
            },
            agent_id=self.agent_id,
        )

    def _find_unexplored_combinations(self, task: Dict[str, Any]) -> AgentResponse:
        """Find concept combinations that have not been explored together."""
        
        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for combination analysis",
                agent_id=self.agent_id,
            )

        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available",
                agent_id=self.agent_id,
            )

        nodes = list(self._knowledge_graph.get_all_nodes())
        if len(nodes) < 10:
            return AgentResponse.from_data(
                data={
                    "gaps": [],
                    "message": "Insufficient concepts for combination analysis",
                },
                agent_id=self.agent_id,
            )

        connected_pairs = set()
        for node in nodes[:50]:
            neighbors = self._knowledge_graph.get_neighbors(node.node_id)
            for neighbor_id in neighbors:
                neighbor = self._knowledge_graph.get_node(neighbor_id)
                if neighbor:
                    pair = tuple(sorted([node.label, neighbor.label]))
                    connected_pairs.add(pair)

        concepts = [n.label for n in nodes[:50]]

        system_prompt = """You are an innovation strategist.
Given a list of scientific concepts, identify:

1. **UNEXPLORED COMBINATIONS**: Pairs or groups of concepts that have NEVER been explored together
2. **HIGH POTENTIAL COMBINATIONS**: Combinations that could lead to breakthrough innovation
3. **ANALOGICAL TRANSFERS**: Concepts from one domain that could inspire innovation in another

For each promising combination, provide:
- concepts: List of concepts in the combination
- innovation_type: What kind of innovation this could enable
- rationale: Why this combination is promising
- novelty_assessment: How novel/unexplored this is
- feasibility: How feasible is this combination
- potential_impact: What could be the impact
- confidence: 0-1 score

Return as JSON array."""

        user_prompt = f"""Analyze these concepts for unexplored, high-potential combinations:

Concepts: {concepts}

Note: These concept pairs are ALREADY connected (NOT gaps):
{[list(p) for p in list(connected_pairs)[:30]]}

Focus on combinations that:
1. Are NOT already connected
2. Have high innovation potential
3. Are at least somewhat feasible

Return JSON array of promising unexplored combinations."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        if not response.success:
            return response

        gaps_data = response.data
        if isinstance(gaps_data, str):
            import json
            try:
                gaps_data = json.loads(gaps_data)
            except json.JSONDecodeError:
                gaps_data = []

        gaps: List[EnrichedKnowledgeGap] = []
        
        if isinstance(gaps_data, list):
            for gap_item in gaps_data:
                if isinstance(gap_item, dict):
                    concepts_involved = gap_item.get("concepts", [])
                    source_concepts = [concepts_involved[0]] if concepts_involved else []
                    target_concepts = concepts_involved[1:] if len(concepts_involved) > 1 else []
                    
                    gap = EnrichedKnowledgeGap(
                        id=Utils.generate_id("gap"),
                        gap_type="unexplored_combination",
                        description=gap_item.get(
                            "rationale",
                            f"Unexplored combination: {', '.join(concepts_involved) if concepts_involved else 'unknown'}"
                        ),
                        source_concepts=source_concepts,
                        target_concepts=target_concepts,
                        confidence=gap_item.get("confidence", 0.6),
                        novelty_score=0.9,
                        feasibility_score=gap_item.get("feasibility", 0.5) if isinstance(gap_item.get("feasibility"), (int, float)) else 0.5,
                        importance_score=0.8,
                        supporting_evidence=[gap_item.get("potential_impact", "")],
                        metadata={
                            "innovation_type": gap_item.get("innovation_type"),
                            "concepts_combined": concepts_involved,
                            "novelty_assessment": gap_item.get("novelty_assessment"),
                            "detection_method": "llm_combination_analysis",
                        },
                    )
                    gaps.append(gap)
                    self._detected_gaps.append(gap)

        return AgentResponse.from_data(
            data={
                "gap_count": len(gaps),
                "gaps": [g.to_knowledge_gap().to_dict() for g in gaps],
                "concepts_analyzed": len(concepts),
            },
            agent_id=self.agent_id,
        )

    def _rank_gaps_enhanced(self, task: Dict[str, Any]) -> AgentResponse:
        """Enhanced gap ranking with LLM-based assessment."""
        
        if not self._detected_gaps:
            return AgentResponse.from_data(
                data={"ranked_gaps": [], "message": "No gaps to rank"},
                agent_id=self.agent_id,
            )

        ranked = sorted(
            self._detected_gaps,
            key=lambda g: g.calculate_priority(),
            reverse=True,
        )

        if self._llm and len(ranked) > 0:
            top_gaps = ranked[:10]
            
            system_prompt = """Rank these knowledge gaps by their scientific potential.
Consider:
1. Innovation potential (novelty)
2. Feasibility of exploration
3. Potential scientific impact
4. Alignment with research frontiers

For each gap, provide:
- gap_id: The gap ID
- final_rank: Your ranking (1 = highest priority)
- justification: Why this rank
- adjusted_score: 0-1 score

Return as JSON array."""

            gaps_for_llm = [
                {
                    "gap_id": g.id,
                    "gap_type": g.gap_type,
                    "description": g.description,
                    "confidence": g.confidence,
                    "novelty": g.novelty_score,
                    "importance": g.importance_score,
                }
                for g in top_gaps
            ]

            user_prompt = f"""Rank these knowledge gaps:

{gaps_for_llm}

Provide final rankings with justifications as JSON array."""

            prompt = self.create_prompt(system_prompt, user_prompt)
            llm_response = self.invoke_llm(prompt, parse_json=True)
            
            if llm_response.success:
                self.logger.info("LLM gap ranking completed")

        return AgentResponse.from_data(
            data={
                "total_gaps": len(ranked),
                "ranked_gaps": [
                    {
                        "rank": i + 1,
                        "gap_id": g.id,
                        "gap_type": g.gap_type,
                        "description": g.description,
                        "priority_score": g.calculate_priority(),
                        "component_scores": {
                            "confidence": g.confidence,
                            "novelty": g.novelty_score,
                            "feasibility": g.feasibility_score,
                            "importance": g.importance_score,
                        },
                    }
                    for i, g in enumerate(ranked)
                ],
            },
            agent_id=self.agent_id,
        )

    def _generate_gap_report(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate a comprehensive gap analysis report."""
        
        if not self._detected_gaps:
            return AgentResponse.from_error(
                "No gaps detected. Run detect_all_gaps first.",
                agent_id=self.agent_id,
            )

        gap_type_counts = {}
        for gap in self._detected_gaps:
            gap_type_counts[gap.gap_type] = gap_type_counts.get(gap.gap_type, 0) + 1

        ranked = sorted(
            self._detected_gaps,
            key=lambda g: g.calculate_priority(),
            reverse=True,
        )

        cross_disc_count = sum(1 for g in self._detected_gaps if g.gap_type == "cross_disciplinary")
        combo_count = sum(1 for g in self._detected_gaps if g.gap_type == "unexplored_combination")

        recommendations = []
        if ranked:
            top_gap = ranked[0]
            recommendations.append(
                f"Top priority: Explore gap '{top_gap.description[:100]}...'"
            )
        
        if cross_disc_count > 0:
            recommendations.append(
                f"Investigate {cross_disc_count} cross-disciplinary opportunities"
            )
        
        if combo_count > 0:
            recommendations.append(
                f"Evaluate {combo_count} unexplored concept combinations"
            )

        report = {
            "total_gaps_found": len(self._detected_gaps),
            "gap_distribution": gap_type_counts,
            "cross_disciplinary_gaps_count": cross_disc_count,
            "unexplored_combinations_count": combo_count,
            "highest_priority_gaps": [g.id for g in ranked[:5]],
            "top_gaps_summary": [
                {
                    "rank": i + 1,
                    "id": g.id,
                    "type": g.gap_type,
                    "description": g.description[:150],
                    "priority_score": round(g.calculate_priority(), 3),
                }
                for i, g in enumerate(ranked[:10])
            ],
            "recommendations": recommendations,
            "analysis_timestamp": Utils.timestamp(),
        }

        return AgentResponse.from_data(
            data=report,
            agent_id=self.agent_id,
        )

    def _get_hypothesis_seeds(self, task: Dict[str, Any]) -> AgentResponse:
        """Get top gaps as seeds for hypothesis generation."""
        
        if not self._detected_gaps:
            return AgentResponse.from_error(
                "No gaps available for hypothesis seeds",
                agent_id=self.agent_id,
            )

        ranked = sorted(
            self._detected_gaps,
            key=lambda g: g.calculate_priority(),
            reverse=True,
        )

        max_seeds = task.get("max_seeds", 10)
        
        seeds = []
        for gap in ranked[:max_seeds]:
            seed = {
                "gap_id": gap.id,
                "gap_type": gap.gap_type,
                "description": gap.description,
                "source_concepts": gap.source_concepts,
                "target_concepts": gap.target_concepts,
                "priority_score": gap.calculate_priority(),
                "confidence": gap.confidence,
                "novelty_score": gap.novelty_score,
                "feasibility_score": gap.feasibility_score,
                "importance_score": gap.importance_score,
                "supporting_evidence": gap.supporting_evidence,
                "metadata": gap.metadata,
            }
            seeds.append(seed)

        return AgentResponse.from_data(
            data={
                "seed_count": len(seeds),
                "hypothesis_seeds": seeds,
            },
            agent_id=self.agent_id,
        )

    @property
    def detected_gaps(self) -> List[EnrichedKnowledgeGap]:
        return self._detected_gaps.copy()

    @property
    def knowledge_graph(self) -> Optional[KnowledgeGraph]:
        return self._knowledge_graph

    def get_gaps_by_type(self, gap_type: str) -> List[EnrichedKnowledgeGap]:
        return self._gap_by_type.get(gap_type, []).copy()

    def get_top_gaps(self, n: int = 10) -> List[EnrichedKnowledgeGap]:
        ranked = sorted(
            self._detected_gaps,
            key=lambda g: g.calculate_priority(),
            reverse=True,
        )
        return ranked[:n]

    def clear_gaps(self) -> None:
        self._detected_gaps = []
        self._gap_by_type = {}
        self.logger.info("Cleared all detected knowledge gaps")
