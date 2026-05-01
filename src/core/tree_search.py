import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from ..tools import Config, Logger, Utils


class NodeType(Enum):
    ROOT = "root"
    KNOWLEDGE_GAP = "knowledge_gap"
    HYPOTHESIS = "hypothesis"
    VALIDATION = "validation"
    CONCEPT = "concept"
    LITERATURE = "literature"
    INNOVATION_PATH = "innovation_path"


class SearchPhase(Enum):
    SELECTION = "selection"
    EXPANSION = "expansion"
    SIMULATION = "simulation"
    BACKPROPAGATION = "backpropagation"
    COMPLETED = "completed"


@dataclass
class TreeNode:
    id: str
    node_type: NodeType
    content: Any
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    depth: int = 0
    visit_count: int = 0
    total_score: float = 0.0
    average_score: float = 0.0
    prior_probability: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())
    _llm_evaluation: Optional[Dict[str, Any]] = None
    _validation_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "node_type": self.node_type.value,
            "content": self.content,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "depth": self.depth,
            "visit_count": self.visit_count,
            "total_score": self.total_score,
            "average_score": self.average_score,
            "prior_probability": self.prior_probability,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "llm_evaluation": self._llm_evaluation,
            "validation_results": self._validation_results,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeNode":
        node = cls(
            id=data.get("id", Utils.generate_id("node")),
            node_type=NodeType(data.get("node_type", "concept")),
            content=data.get("content"),
            parent_id=data.get("parent_id"),
            children_ids=data.get("children_ids", []),
            depth=data.get("depth", 0),
            visit_count=data.get("visit_count", 0),
            total_score=data.get("total_score", 0.0),
            average_score=data.get("average_score", 0.0),
            prior_probability=data.get("prior_probability", 1.0),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", Utils.timestamp()),
        )
        node._llm_evaluation = data.get("_llm_evaluation")
        node._validation_results = data.get("_validation_results", [])
        return node

    def update_score(self, score: float) -> None:
        self.visit_count += 1
        self.total_score += score
        self.average_score = self.total_score / self.visit_count

    def set_llm_evaluation(self, evaluation: Dict[str, Any]) -> None:
        self._llm_evaluation = evaluation

    def add_validation_result(self, result: Dict[str, Any]) -> None:
        self._validation_results.append(result)


@dataclass
class SearchMetrics:
    total_iterations: int = 0
    nodes_explored: int = 0
    nodes_expanded: int = 0
    nodes_simulated: int = 0
    average_branching_factor: float = 0.0
    max_depth_reached: int = 0
    best_score_evolution: List[float] = field(default_factory=list)
    execution_time_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class SearchProgress:
    phase: SearchPhase
    iteration: int
    total_iterations: int
    current_node_id: Optional[str]
    current_depth: int
    best_score_so_far: float
    nodes_explored: int
    elapsed_time: float


@dataclass
class SearchResult:
    best_path: List[TreeNode]
    best_score: float
    total_iterations: int
    explored_nodes: int
    execution_time: float
    metrics: SearchMetrics
    top_paths: List[List[TreeNode]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class InnovationNodeContent(BaseModel):
    gap_description: str = Field(description="Knowledge gap description")
    gap_type: str = Field(description="Type of knowledge gap")
    source_concepts: List[str] = Field(default_factory=list, description="Source concepts")
    target_concepts: List[str] = Field(default_factory=list, description="Target concepts")
    hypothesis_id: Optional[str] = Field(default=None, description="Related hypothesis ID")
    innovation_score: float = Field(default=0.5, description="Innovation score")


class AgentDrivenTreeSearch:
    """
    Enhanced Tree Search with:
    - LLM-driven node expansion
    - Multi-agent collaboration during search
    - Dynamic UCB scoring with knowledge context
    - Progressive widening based on LLM evaluations
    - Innovation-aware path selection
    - Comprehensive metrics and progress tracking
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        literature_agent=None,
        gap_detector_agent=None,
        hypothesis_agent=None,
        validator_agent=None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()

        self.literature_agent = literature_agent
        self.gap_detector_agent = gap_detector_agent
        self.hypothesis_agent = hypothesis_agent
        self.validator_agent = validator_agent

        self._nodes: Dict[str, TreeNode] = {}
        self._root: Optional[TreeNode] = None
        self._metrics = SearchMetrics()
        self._progress_callbacks: List[Callable] = []
        self._start_time: Optional[float] = None

        tree_search_config = getattr(self.config, "tree_search", None)
        if tree_search_config:
            self.max_depth = getattr(tree_search_config, "max_depth", 5)
            self.max_branches = getattr(tree_search_config, "max_branches", 4)
            self.exploration_weight = getattr(tree_search_config, "exploration_weight", 2.0)
            self.max_iterations = getattr(tree_search_config, "max_iterations", 100)
            self.progressive_widening = getattr(tree_search_config, "progressive_widening", True)
            self.use_llm_expansion = getattr(tree_search_config, "use_llm_expansion", True)
            self.use_llm_simulation = getattr(tree_search_config, "use_llm_simulation", True)
        else:
            self.max_depth = 5
            self.max_branches = 4
            self.exploration_weight = 2.0
            self.max_iterations = 100
            self.progressive_widening = True
            self.use_llm_expansion = True
            self.use_llm_simulation = True

        self._llm_expansion_cache: Dict[str, List[Tuple[NodeType, Any, float, Dict]]] = {}

    def initialize_root(
        self,
        content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        research_context: Optional[Dict[str, Any]] = None,
    ) -> TreeNode:
        self._root = TreeNode(
            id=Utils.generate_id("root"),
            node_type=NodeType.ROOT,
            content=content,
            metadata={
                **(metadata or {}),
                "research_context": research_context or {},
            },
        )
        self._nodes[self._root.id] = self._root
        self.logger.info(f"Initialized tree root: {self._root.id}")
        return self._root

    def create_node(
        self,
        node_type: NodeType,
        content: Any,
        parent: Optional[TreeNode] = None,
        metadata: Optional[Dict[str, Any]] = None,
        prior_probability: float = 1.0,
    ) -> TreeNode:
        parent_id = parent.id if parent else None
        depth = parent.depth + 1 if parent else 0

        node = TreeNode(
            id=Utils.generate_id("node"),
            node_type=node_type,
            content=content,
            parent_id=parent_id,
            depth=depth,
            metadata=metadata or {},
            prior_probability=prior_probability,
        )

        self._nodes[node.id] = node

        if parent:
            if parent.id not in self._nodes:
                self._nodes[parent.id] = parent
            parent.children_ids.append(node.id)

        self.logger.debug(f"Created node: {node.id} ({node_type.value}) at depth {depth}")
        return node

    def get_node(self, node_id: str) -> Optional[TreeNode]:
        return self._nodes.get(node_id)

    def get_parent(self, node: TreeNode) -> Optional[TreeNode]:
        if node.parent_id:
            return self._nodes.get(node.parent_id)
        return None

    def get_children(self, node: TreeNode) -> List[TreeNode]:
        return [
            self._nodes[child_id]
            for child_id in node.children_ids
            if child_id in self._nodes
        ]

    def get_root(self) -> Optional[TreeNode]:
        return self._root

    def add_progress_callback(self, callback: Callable[[SearchProgress], None]) -> None:
        self._progress_callbacks.append(callback)

    def _notify_progress(self, progress: SearchProgress) -> None:
        for callback in self._progress_callbacks:
            try:
                callback(progress)
            except Exception as e:
                self.logger.warning(f"Progress callback failed: {e}")

    def select(self, node: TreeNode) -> TreeNode:
        while self.get_children(node):
            children = self.get_children(node)
            if not children:
                break

            best_child = max(
                children,
                key=lambda child: self._pucb_score(child),
            )
            node = best_child

        return node

    def _pucb_score(self, node: TreeNode) -> float:
        parent = self.get_parent(node)
        parent_visits = parent.visit_count if parent else 1

        if node.visit_count == 0:
            return float("inf")

        exploitation = node.average_score

        llm_bonus = 0.0
        if node._llm_evaluation:
            innovation_score = node._llm_evaluation.get("innovation_score", 0.0)
            novelty_score = node._llm_evaluation.get("novelty_score", 0.0)
            llm_bonus = (innovation_score * 0.6 + novelty_score * 0.4) * 0.3

        exploration = self.exploration_weight * math.sqrt(
            math.log(parent_visits) / node.visit_count
        )

        prior = node.prior_probability

        validation_bonus = 0.0
        if node._validation_results:
            passed = sum(1 for r in node._validation_results if r.get("status") == "passed")
            total = len(node._validation_results)
            if total > 0:
                validation_bonus = (passed / total) * 0.2

        return exploitation + exploration + prior * 0.1 + llm_bonus + validation_bonus

    def _ucb_score(self, node: TreeNode) -> float:
        return self._pucb_score(node)

    def expand(
        self,
        node: TreeNode,
        expansion_fn: Optional[Callable] = None,
    ) -> List[TreeNode]:
        if len(node.children_ids) >= self.max_branches:
            self.logger.debug(f"Node {node.id} already at max branches, skipping expansion")
            return []

        if node.depth >= self.max_depth:
            self.logger.debug(f"Node {node.id} at max depth, skipping expansion")
            return []

        new_nodes = []

        if self.use_llm_expansion and self._can_use_llm_expansion(node):
            llm_expansions = self._llm_driven_expansion(node)

            for i, (node_type, content, prior_prob, metadata) in enumerate(llm_expansions):
                if len(node.children_ids) + len(new_nodes) >= self.max_branches:
                    break

                new_node = self.create_node(
                    node_type=node_type,
                    content=content,
                    parent=node,
                    metadata=metadata,
                    prior_probability=prior_prob,
                )
                new_nodes.append(new_node)
                self._metrics.nodes_expanded += 1

        if expansion_fn and not new_nodes:
            expansions = expansion_fn(node)
            for i, (node_type, content, prior_prob, metadata) in enumerate(expansions):
                if len(node.children_ids) + len(new_nodes) >= self.max_branches:
                    break

                new_node = self.create_node(
                    node_type=node_type,
                    content=content,
                    parent=node,
                    metadata=metadata,
                    prior_probability=prior_prob,
                )
                new_nodes.append(new_node)
                self._metrics.nodes_expanded += 1

        self.logger.debug(f"Expanded node {node.id} with {len(new_nodes)} children")
        return new_nodes

    def _can_use_llm_expansion(self, node: TreeNode) -> bool:
        if not self.hypothesis_agent and not self.gap_detector_agent:
            return False

        if node.node_type == NodeType.ROOT:
            return self.gap_detector_agent is not None
        elif node.node_type == NodeType.KNOWLEDGE_GAP:
            return self.hypothesis_agent is not None
        elif node.node_type == NodeType.HYPOTHESIS:
            return self.validator_agent is not None

        return False

    def _llm_driven_expansion(self, node: TreeNode) -> List[Tuple[NodeType, Any, float, Dict]]:
        cache_key = f"{node.id}_{node.depth}"
        if cache_key in self._llm_expansion_cache:
            return self._llm_expansion_cache[cache_key]

        expansions = []

        if node.node_type == NodeType.ROOT and self.gap_detector_agent:
            gap_expansions = self._expand_from_root_to_gaps(node)
            expansions.extend(gap_expansions)

        elif node.node_type == NodeType.KNOWLEDGE_GAP and self.hypothesis_agent:
            hypothesis_expansions = self._expand_from_gap_to_hypotheses(node)
            expansions.extend(hypothesis_expansions)

        elif node.node_type == NodeType.HYPOTHESIS and self.validator_agent:
            validation_expansions = self._expand_from_hypothesis_to_validation(node)
            expansions.extend(validation_expansions)

        elif node.node_type == NodeType.INNOVATION_PATH:
            path_expansions = self._expand_innovation_path(node)
            expansions.extend(path_expansions)

        self._llm_expansion_cache[cache_key] = expansions
        return expansions

    def _expand_from_root_to_gaps(self, node: TreeNode) -> List[Tuple]:
        expansions = []

        research_context = node.metadata.get("research_context", {})
        literature_results = research_context.get("literature_results", [])
        existing_gaps = research_context.get("knowledge_gaps", [])

        if existing_gaps:
            for gap in existing_gaps[:self.max_branches]:
                gap_description = ""
                gap_type = "unknown"
                prior_prob = 0.5

                if isinstance(gap, dict):
                    gap_description = gap.get("description", gap.get("gap_description", ""))
                    gap_type = gap.get("gap_type", "unknown")
                    confidence = gap.get("confidence", gap.get("priority_score", 0.5))
                    if isinstance(confidence, (int, float)):
                        prior_prob = float(confidence)
                elif hasattr(gap, "description"):
                    gap_description = gap.description
                    gap_type = gap.gap_type if hasattr(gap, "gap_type") else "unknown"
                    if hasattr(gap, "confidence") and isinstance(gap.confidence, (int, float)):
                        prior_prob = float(gap.confidence)

                content = InnovationNodeContent(
                    gap_description=gap_description,
                    gap_type=gap_type,
                    source_concepts=gap.get("source_concepts", []) if isinstance(gap, dict) else [],
                    target_concepts=gap.get("target_concepts", []) if isinstance(gap, dict) else [],
                    innovation_score=prior_prob,
                )

                expansions.append((
                    NodeType.KNOWLEDGE_GAP,
                    content,
                    min(1.0, prior_prob + 0.1),
                    {
                        "gap_type": gap_type,
                        "from_context": True,
                        "gap_id": gap.get("id") if isinstance(gap, dict) else None,
                    },
                ))

        elif literature_results and self.gap_detector_agent:
            try:
                from ..agents import KnowledgeGapDetectorAgent

                if isinstance(self.gap_detector_agent, KnowledgeGapDetectorAgent):
                    gap_task = {
                        "task_type": "detect_gaps",
                        "literature_results": literature_results,
                        "max_gaps": self.max_branches,
                    }
                    gap_response = self.gap_detector_agent.execute(gap_task)

                    if gap_response.success:
                        gaps = gap_response.data.get("gaps", [])
                        for gap in gaps[:self.max_branches]:
                            gap_description = gap.get("description", "")
                            gap_type = gap.get("gap_type", "unknown")
                            priority = gap.get("priority_score", 0.5)

                            content = InnovationNodeContent(
                                gap_description=gap_description,
                                gap_type=gap_type,
                                source_concepts=gap.get("source_concepts", []),
                                target_concepts=gap.get("target_concepts", []),
                                innovation_score=priority,
                            )

                            expansions.append((
                                NodeType.KNOWLEDGE_GAP,
                                content,
                                min(1.0, priority + 0.1),
                                {
                                    "gap_type": gap_type,
                                    "from_llm_detection": True,
                                },
                            ))
            except Exception as e:
                self.logger.warning(f"LLM gap detection failed: {e}")

        if not expansions:
            for i in range(min(2, self.max_branches)):
                content = InnovationNodeContent(
                    gap_description=f"Exploratory knowledge gap branch {i + 1}",
                    gap_type="exploratory",
                    innovation_score=0.4,
                )
                expansions.append((
                    NodeType.KNOWLEDGE_GAP,
                    content,
                    0.4,
                    {"gap_type": "exploratory", "index": i},
                ))

        return expansions

    def _expand_from_gap_to_hypotheses(self, node: TreeNode) -> List[Tuple]:
        expansions = []

        if not self.hypothesis_agent:
            return expansions

        content = node.content
        gap_dict = {}

        if isinstance(content, InnovationNodeContent):
            gap_dict = {
                "description": content.gap_description,
                "gap_type": content.gap_type,
                "source_concepts": content.source_concepts,
                "target_concepts": content.target_concepts,
            }
        elif isinstance(content, dict):
            gap_dict = content

        try:
            hyp_task = {
                "task_type": "generate_from_gaps",
                "knowledge_gaps": [gap_dict],
                "max_hypotheses_per_gap": min(3, self.max_branches),
                "include_predictions": True,
                "include_experiments": True,
            }
            hyp_response = self.hypothesis_agent.execute(hyp_task)

            if hyp_response.success:
                hypotheses = hyp_response.data.get("top_hypotheses", [])
                if not hypotheses:
                    hypotheses = hyp_response.data.get("ranked_hypotheses", [])

                for hyp in hypotheses[:self.max_branches]:
                    if isinstance(hyp, dict):
                        overall_score = hyp.get("overall_score", 0.5)
                        novelty = hyp.get("novelty_score", 0.5)
                        feasibility = hyp.get("feasibility_score", 0.5)

                        expansions.append((
                            NodeType.HYPOTHESIS,
                            hyp,
                            min(1.0, overall_score + 0.05),
                            {
                                "hypothesis_id": hyp.get("hypothesis_id"),
                                "novelty_score": novelty,
                                "feasibility_score": feasibility,
                                "predictions_count": hyp.get("predictions_count", 0),
                            },
                        ))
        except Exception as e:
            self.logger.warning(f"LLM hypothesis generation failed: {e}")

        if not expansions:
            for i in range(min(2, self.max_branches)):
                hyp_template = {
                    "hypothesis_id": Utils.generate_id("hyp"),
                    "title": f"Exploratory Hypothesis {i + 1}",
                    "description": f"Exploratory hypothesis based on knowledge gap at depth {node.depth}",
                    "overall_score": 0.5,
                    "novelty_score": 0.6,
                    "feasibility_score": 0.5,
                }
                expansions.append((
                    NodeType.HYPOTHESIS,
                    hyp_template,
                    0.5,
                    {"from_template": True, "index": i},
                ))

        return expansions

    def _expand_from_hypothesis_to_validation(self, node: TreeNode) -> List[Tuple]:
        expansions = []

        if not self.validator_agent:
            return expansions

        hypothesis_data = node.content

        try:
            val_task = {
                "task_type": "validate_hypothesis",
                "hypothesis": hypothesis_data,
                "validation_types": [
                    "logical_consistency",
                    "empirical_feasibility",
                ],
                "perform_code_validation": False,
            }
            val_response = self.validator_agent.execute(val_task)

            if val_response.success:
                overall_status = val_response.data.get("overall_status", "pending")
                overall_score = val_response.data.get("overall_score", 0.5)

                status_map = {
                    "passed": 0.9,
                    "partial": 0.6,
                    "failed": 0.3,
                    "pending": 0.5,
                }
                prior = status_map.get(overall_status, 0.5)

                validation_content = {
                    "hypothesis_id": val_response.data.get("hypothesis_id"),
                    "overall_status": overall_status,
                    "overall_score": overall_score,
                    "recommendations": val_response.data.get("recommendations", []),
                    "validations": val_response.data.get("validations", []),
                }

                expansions.append((
                    NodeType.VALIDATION,
                    validation_content,
                    prior,
                    {
                        "status": overall_status,
                        "score": overall_score,
                    },
                ))

        except Exception as e:
            self.logger.warning(f"LLM validation failed: {e}")

        if not expansions:
            validation_content = {
                "hypothesis_id": node.content.get("hypothesis_id") if isinstance(node.content, dict) else None,
                "overall_status": "pending",
                "overall_score": 0.5,
                "recommendations": ["Validation pending - requires execution"],
            }
            expansions.append((
                NodeType.VALIDATION,
                validation_content,
                0.5,
                {"status": "pending"},
            ))

        return expansions

    def _expand_innovation_path(self, node: TreeNode) -> List[Tuple]:
        expansions = []

        if node.depth >= self.max_depth - 1:
            return expansions

        content = node.content
        innovation_scores = []

        if isinstance(content, dict):
            innovation_scores.append(content.get("overall_score", 0.5))
            innovation_scores.append(content.get("innovation_score", 0.5))
        elif isinstance(content, InnovationNodeContent):
            innovation_scores.append(content.innovation_score)

        avg_innovation = sum(innovation_scores) / len(innovation_scores) if innovation_scores else 0.5

        if avg_innovation > 0.6:
            path_content = {
                "parent_node_id": node.id,
                "innovation_potential": avg_innovation,
                "path_suggestions": [
                    "Explore cross-disciplinary analogies",
                    "Consider untested methodological combinations",
                    "Investigate boundary conditions",
                ],
            }
            expansions.append((
                NodeType.INNOVATION_PATH,
                path_content,
                min(1.0, avg_innovation + 0.1),
                {"from_high_innovation": True},
            ))

        return expansions

    def simulate(
        self,
        node: TreeNode,
        simulation_fn: Optional[Callable] = None,
        max_depth: Optional[int] = None,
    ) -> float:
        max_sim_depth = max_depth or (self.max_depth - node.depth)

        if self.use_llm_simulation and self._can_use_llm_simulation(node):
            score = self._llm_driven_simulation(node)
            self._metrics.nodes_simulated += 1
            return score

        if simulation_fn:
            score = simulation_fn(node)
            self._metrics.nodes_simulated += 1
            return score

        base_score = self._heuristic_score(node)

        if max_sim_depth > 1 and self.get_children(node):
            children = self.get_children(node)
            if children:
                child_scores = [
                    self._heuristic_score(child)
                    for child in children[:3]
                ]
                if child_scores:
                    base_score = (base_score + max(child_scores)) / 2

        self._metrics.nodes_simulated += 1
        return base_score

    def _can_use_llm_simulation(self, node: TreeNode) -> bool:
        if self.hypothesis_agent or self.validator_agent:
            return node.node_type in [
                NodeType.KNOWLEDGE_GAP,
                NodeType.HYPOTHESIS,
                NodeType.VALIDATION,
            ]
        return False

    def _llm_driven_simulation(self, node: TreeNode) -> float:
        if node._llm_evaluation:
            cached_score = node._llm_evaluation.get("simulation_score")
            if cached_score is not None:
                return float(cached_score)

        base_score = self._heuristic_score(node)

        if node.node_type == NodeType.HYPOTHESIS:
            content = node.content
            if isinstance(content, dict):
                novelty = content.get("novelty_score", 0.5)
                feasibility = content.get("feasibility_score", 0.5)
                base_score = (novelty * 0.4 + feasibility * 0.3 + base_score * 0.3)

        if node.node_type == NodeType.VALIDATION:
            content = node.content
            if isinstance(content, dict):
                status = content.get("overall_status", "pending")
                score = content.get("overall_score", 0.5)

                status_bonus = {
                    "passed": 0.2,
                    "partial": 0.0,
                    "failed": -0.2,
                    "pending": 0.0,
                }.get(status, 0.0)

                base_score = min(1.0, max(0.0, score + status_bonus))

        if not node._llm_evaluation:
            node._llm_evaluation = {}
        node._llm_evaluation["simulation_score"] = base_score

        return base_score

    def _heuristic_score(self, node: TreeNode) -> float:
        if node.average_score > 0 and node.visit_count > 0:
            return node.average_score

        base_score = node.prior_probability

        depth_penalty = 1.0 - (node.depth / self.max_depth) * 0.2

        if node.node_type == NodeType.VALIDATION:
            content = node.content
            if isinstance(content, dict):
                status = content.get("overall_status", "pending")
                if status == "passed":
                    base_score = max(base_score, 0.8)
                elif status == "failed":
                    base_score = min(base_score, 0.3)

        if node._validation_results:
            passed = sum(1 for r in node._validation_results if r.get("status") == "passed")
            total = len(node._validation_results)
            if total > 0:
                validation_bonus = (passed / total) * 0.3
                base_score = min(1.0, base_score + validation_bonus)

        return min(1.0, base_score * depth_penalty)

    def backpropagate(self, node: TreeNode, score: float) -> None:
        current_node = node

        while current_node is not None:
            current_node.update_score(score)
            current_node = self.get_parent(current_node)

    def search(
        self,
        expansion_fn: Optional[Callable] = None,
        simulation_fn: Optional[Callable] = None,
        n_iterations: Optional[int] = None,
    ) -> SearchResult:
        self._start_time = time.time()
        self._metrics = SearchMetrics()

        if self._root is None:
            self.initialize_root()

        iterations = n_iterations or self.max_iterations
        best_score_over_time = []

        phase_timings = {
            "selection": 0.0,
            "expansion": 0.0,
            "simulation": 0.0,
            "backpropagation": 0.0,
        }

        for i in range(iterations):
            iter_start = time.time()

            self._notify_progress(SearchProgress(
                phase=SearchPhase.SELECTION,
                iteration=i + 1,
                total_iterations=iterations,
                current_node_id=self._root.id if self._root else None,
                current_depth=0,
                best_score_so_far=self._get_current_best_score(),
                nodes_explored=len(self._nodes),
                elapsed_time=time.time() - self._start_time,
            ))

            phase_start = time.time()
            selected_node = self.select(self._root)
            phase_timings["selection"] += time.time() - phase_start

            self._notify_progress(SearchProgress(
                phase=SearchPhase.EXPANSION,
                iteration=i + 1,
                total_iterations=iterations,
                current_node_id=selected_node.id,
                current_depth=selected_node.depth,
                best_score_so_far=self._get_current_best_score(),
                nodes_explored=len(self._nodes),
                elapsed_time=time.time() - self._start_time,
            ))

            phase_start = time.time()
            expanded_nodes = self.expand(selected_node, expansion_fn)
            phase_timings["expansion"] += time.time() - phase_start

            if expanded_nodes:
                selected_node = expanded_nodes[0]

            self._notify_progress(SearchProgress(
                phase=SearchPhase.SIMULATION,
                iteration=i + 1,
                total_iterations=iterations,
                current_node_id=selected_node.id,
                current_depth=selected_node.depth,
                best_score_so_far=self._get_current_best_score(),
                nodes_explored=len(self._nodes),
                elapsed_time=time.time() - self._start_time,
            ))

            phase_start = time.time()
            score = self.simulate(selected_node, simulation_fn)
            phase_timings["simulation"] += time.time() - phase_start

            self._notify_progress(SearchProgress(
                phase=SearchPhase.BACKPROPAGATION,
                iteration=i + 1,
                total_iterations=iterations,
                current_node_id=selected_node.id,
                current_depth=selected_node.depth,
                best_score_so_far=self._get_current_best_score(),
                nodes_explored=len(self._nodes),
                elapsed_time=time.time() - self._start_time,
            ))

            phase_start = time.time()
            self.backpropagate(selected_node, score)
            phase_timings["backpropagation"] += time.time() - phase_start

            if (i + 1) % 5 == 0:
                current_best = self._get_current_best_score()
                best_score_over_time.append(current_best)
                self.logger.info(f"Completed {i + 1}/{iterations} iterations, best score: {current_best:.4f}")

            self._metrics.total_iterations = i + 1
            self._metrics.nodes_explored = len(self._nodes)

        execution_time = time.time() - self._start_time

        self._metrics.max_depth_reached = max(n.depth for n in self._nodes.values()) if self._nodes else 0
        if self._root and len(self._nodes) > 1:
            avg_branches = sum(len(n.children_ids) for n in self._nodes.values() if n.children_ids)
            branch_count = sum(1 for n in self._nodes.values() if n.children_ids)
            self._metrics.average_branching_factor = avg_branches / max(branch_count, 1)
        self._metrics.best_score_evolution = best_score_over_time
        self._metrics.execution_time_breakdown = phase_timings

        best_path = self._get_best_path()
        best_score = best_path[-1].average_score if best_path else 0.0

        top_paths = self._get_top_paths(top_n=5)

        result = SearchResult(
            best_path=best_path,
            best_score=best_score,
            total_iterations=iterations,
            explored_nodes=len(self._nodes),
            execution_time=execution_time,
            metrics=self._metrics,
            top_paths=top_paths,
            metadata={
                "search_config": {
                    "max_depth": self.max_depth,
                    "max_branches": self.max_branches,
                    "exploration_weight": self.exploration_weight,
                    "use_llm_expansion": self.use_llm_expansion,
                    "use_llm_simulation": self.use_llm_simulation,
                },
            },
        )

        self._notify_progress(SearchProgress(
            phase=SearchPhase.COMPLETED,
            iteration=iterations,
            total_iterations=iterations,
            current_node_id=best_path[-1].id if best_path else None,
            current_depth=best_path[-1].depth if best_path else 0,
            best_score_so_far=best_score,
            nodes_explored=len(self._nodes),
            elapsed_time=execution_time,
        ))

        self.logger.info(
            f"Search completed. Best score: {best_score:.4f}, "
            f"Nodes explored: {len(self._nodes)}, "
            f"Time: {execution_time:.2f}s"
        )

        return result

    def _get_current_best_score(self) -> float:
        if not self._nodes:
            return 0.0

        best_score = 0.0
        for node in self._nodes.values():
            if node.visit_count > 0 and node.average_score > best_score:
                best_score = node.average_score

        return best_score

    def _get_best_path(self) -> List[TreeNode]:
        if self._root is None:
            return []

        path = [self._root]
        current_node = self._root

        while True:
            children = self.get_children(current_node)
            if not children:
                break

            best_child = max(
                children,
                key=lambda child: (
                    child.average_score if child.visit_count > 0 else -float("inf"),
                    child.visit_count,
                ),
            )

            if best_child.visit_count == 0:
                break

            path.append(best_child)
            current_node = best_child

        return path

    def _get_top_paths(self, top_n: int = 5) -> List[List[TreeNode]]:
        all_paths = self.get_all_paths()

        scored_paths = []
        for path in all_paths:
            if path:
                leaf = path[-1]
                score = leaf.average_score if leaf.visit_count > 0 else 0.0
                scored_paths.append((score, path))

        scored_paths.sort(key=lambda x: x[0], reverse=True)

        return [path for _, path in scored_paths[:top_n]]

    def get_all_paths(self) -> List[List[TreeNode]]:
        if self._root is None:
            return []

        paths = []

        def _dfs(node: TreeNode, path: List[TreeNode]):
            current_path = path + [node]
            children = self.get_children(node)

            if not children:
                paths.append(current_path)
            else:
                for child in children:
                    _dfs(child, current_path)

        _dfs(self._root, [])
        return paths

    def get_statistics(self) -> Dict[str, Any]:
        if not self._nodes:
            return {
                "total_nodes": 0,
                "max_depth": 0,
                "total_visits": 0,
                "root": None,
                "metrics": self._metrics.__dict__,
            }

        max_depth = max(node.depth for node in self._nodes.values())
        total_visits = sum(node.visit_count for node in self._nodes.values())

        node_type_counts = {}
        for node in self._nodes.values():
            nt = node.node_type.value
            node_type_counts[nt] = node_type_counts.get(nt, 0) + 1

        return {
            "total_nodes": len(self._nodes),
            "max_depth": max_depth,
            "total_visits": total_visits,
            "root_id": self._root.id if self._root else None,
            "node_type_distribution": node_type_counts,
            "config": {
                "max_depth": self.max_depth,
                "max_branches": self.max_branches,
                "exploration_weight": self.exploration_weight,
                "max_iterations": self.max_iterations,
                "progressive_widening": self.progressive_widening,
                "use_llm_expansion": self.use_llm_expansion,
                "use_llm_simulation": self.use_llm_simulation,
            },
            "metrics": self._metrics.__dict__,
        }

    def prune(self, min_score: float = 0.0, min_visits: int = 1) -> int:
        nodes_to_remove = []

        for node_id, node in self._nodes.items():
            if (
                node.average_score < min_score
                and node.visit_count < min_visits
                and node.node_type != NodeType.ROOT
            ):
                nodes_to_remove.append(node_id)

        removed = 0
        for node_id in nodes_to_remove:
            node = self._nodes[node_id]

            parent = self.get_parent(node)
            if parent and node_id in parent.children_ids:
                parent.children_ids.remove(node_id)

            for child_id in node.children_ids:
                if child_id in self._nodes:
                    del self._nodes[child_id]
                    removed += 1

            del self._nodes[node_id]
            removed += 1

        self.logger.info(f"Pruned {removed} nodes from search tree")
        return removed

    def save_tree(self, filepath: str) -> None:
        import json

        tree_data = {
            "root_id": self._root.id if self._root else None,
            "nodes": {
                node_id: node.to_dict()
                for node_id, node in self._nodes.items()
            },
            "config": {
                "max_depth": self.max_depth,
                "max_branches": self.max_branches,
                "exploration_weight": self.exploration_weight,
                "max_iterations": self.max_iterations,
            },
            "metrics": self._metrics.__dict__,
            "saved_at": Utils.timestamp(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(tree_data, f, indent=2, default=str)

        self.logger.info(f"Tree saved to: {filepath}")

    def load_tree(self, filepath: str) -> None:
        import json

        with open(filepath, "r", encoding="utf-8") as f:
            tree_data = json.load(f)

        self._nodes = {}
        for node_id, node_dict in tree_data.get("nodes", {}).items():
            node = TreeNode.from_dict(node_dict)
            self._nodes[node_id] = node

        root_id = tree_data.get("root_id")
        if root_id and root_id in self._nodes:
            self._root = self._nodes[root_id]

        config = tree_data.get("config", {})
        self.max_depth = config.get("max_depth", self.max_depth)
        self.max_branches = config.get("max_branches", self.max_branches)
        self.exploration_weight = config.get("exploration_weight", self.exploration_weight)
        self.max_iterations = config.get("max_iterations", self.max_iterations)

        metrics_data = tree_data.get("metrics", {})
        if metrics_data:
            for key, value in metrics_data.items():
                if hasattr(self._metrics, key):
                    setattr(self._metrics, key, value)

        self.logger.info(f"Tree loaded from: {filepath}")


class TreeSearch(AgentDrivenTreeSearch):
    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        super().__init__(
            config=config,
            logger=logger,
            literature_agent=None,
            gap_detector_agent=None,
            hypothesis_agent=None,
            validator_agent=None,
        )
