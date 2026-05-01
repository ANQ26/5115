from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from ..tools import Config, Logger, Utils
from ..models import KnowledgeGraph, SemanticModel, VectorStore
from ..processors import LiteratureProcessor, LiteratureStore
from .hypothesis import Hypothesis, KnowledgeGap
from .tree_search import TreeSearch, TreeNode, NodeType


class WorkflowState(Enum):
    INITIALIZED = "initialized"
    LOADING_LITERATURE = "loading_literature"
    BUILDING_KNOWLEDGE_GRAPH = "building_knowledge_graph"
    DETECTING_KNOWLEDGE_GAPS = "detecting_knowledge_gaps"
    GENERATING_HYPOTHESES = "generating_hypotheses"
    VALIDATING_HYPOTHESES = "validating_hypotheses"
    OPTIMIZING_HYPOTHESES = "optimizing_hypotheses"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class WorkflowResult:
    state: WorkflowState
    knowledge_gaps: List[KnowledgeGap] = field(default_factory=list)
    hypotheses: List[Hypothesis] = field(default_factory=list)
    validated_hypotheses: List[Hypothesis] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    execution_time: float = 0.0


class Controller:
    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()

        self._state = WorkflowState.INITIALIZED
        self._errors: List[str] = []

        self._literature_processor: Optional[LiteratureProcessor] = None
        self._literature_store: Optional[LiteratureStore] = None
        self._semantic_model: Optional[SemanticModel] = None
        self._vector_store: Optional[VectorStore] = None
        self._knowledge_graph: Optional[KnowledgeGraph] = None
        self._tree_search: Optional[TreeSearch] = None

        self._knowledge_gaps: List[KnowledgeGap] = []
        self._hypotheses: List[Hypothesis] = []

        self._initialize_components()

    def _initialize_components(self) -> None:
        try:
            self._literature_processor = LiteratureProcessor(
                config=self.config, logger=self.logger
            )

            data_path = Path(self.config.data_directory) / "literatures"
            self._literature_store = LiteratureStore(
                storage_path=data_path, logger=self.logger
            )

            self._semantic_model = SemanticModel(
                config=self.config, logger=self.logger
            )

            vector_path = Path(self.config.data_directory) / "vectors"
            self._vector_store = VectorStore(
                semantic_model=self._semantic_model,
                storage_path=vector_path,
                logger=self.logger,
            )

            kg_path = Path(self.config.data_directory) / "knowledge_graph"
            self._knowledge_graph = KnowledgeGraph(
                storage_path=kg_path, logger=self.logger
            )

            self._tree_search = TreeSearch(
                config=self.config, logger=self.logger
            )

            self.logger.info("All components initialized successfully")
        except Exception as e:
            error_msg = f"Failed to initialize components: {e}"
            self.logger.error(error_msg)
            self._errors.append(error_msg)
            self._state = WorkflowState.ERROR

    def load_literature(
        self,
        directory_path: Optional[Union[str, Path]] = None,
        file_paths: Optional[List[Union[str, Path]]] = None,
    ) -> int:
        if self._literature_processor is None or self._literature_store is None:
            raise RuntimeError("Literature processing components not initialized")

        self._state = WorkflowState.LOADING_LITERATURE
        self.logger.info("Starting literature loading process")

        total_processed = 0

        if directory_path:
            directory_path = Path(directory_path)
            if directory_path.exists():
                literatures = self._literature_processor.process_directory(directory_path)
                for lit in literatures:
                    self._literature_store.add(lit)
                    self._index_literature_vectors(lit)
                total_processed += len(literatures)

        if file_paths:
            for file_path in file_paths:
                file_path = Path(file_path)
                if file_path.exists():
                    if file_path.suffix.lower() == ".pdf":
                        lit = self._literature_processor.process_pdf(file_path)
                    else:
                        lit = self._literature_processor.process_text_file(file_path)
                    self._literature_store.add(lit)
                    self._index_literature_vectors(lit)
                    total_processed += 1

        self.logger.info(f"Loaded and indexed {total_processed} literature documents")
        return total_processed

    def _index_literature_vectors(self, literature: Dict[str, Any]) -> None:
        if self._vector_store is None:
            return

        text_chunks = literature.get("text_chunks", [])
        literature_id = literature.get("id")

        texts = []
        metadatas = []
        chunk_indices = []

        for chunk in text_chunks:
            if hasattr(chunk, "text"):
                texts.append(chunk.text)
                metadatas.append(getattr(chunk, "metadata", {}))
                chunk_indices.append(getattr(chunk, "chunk_index", None))
            elif isinstance(chunk, dict):
                texts.append(chunk.get("text", ""))
                metadatas.append(chunk.get("metadata", {}))
                chunk_indices.append(chunk.get("chunk_index"))

        if texts:
            self._vector_store.add_batch(
                texts=texts,
                metadatas=metadatas,
                literature_ids=[literature_id] * len(texts),
                chunk_indices=chunk_indices,
            )

    def build_knowledge_graph(self) -> int:
        if self._knowledge_graph is None or self._literature_store is None:
            raise RuntimeError("Knowledge graph components not initialized")

        self._state = WorkflowState.BUILDING_KNOWLEDGE_GRAPH
        self.logger.info("Building knowledge graph from literature")

        literatures = self._literature_store.get_all()

        total_nodes = 0
        total_relations = 0

        for lit in literatures:
            lit_id = lit.id

            keywords = getattr(lit.metadata, "keywords", [])
            for keyword in keywords:
                node = self._knowledge_graph.add_node(
                    label=keyword,
                    entity_type="concept",
                    literature_id=lit_id,
                )
                total_nodes += 1

            title = getattr(lit.metadata, "title", "")
            if title:
                title_node = self._knowledge_graph.add_node(
                    label=title[:100],
                    entity_type="paper_title",
                    description=getattr(lit.metadata, "abstract", None),
                    literature_id=lit_id,
                )
                total_nodes += 1

                for keyword in keywords:
                    keyword_node = self._knowledge_graph._find_node_by_label(keyword, "concept")
                    if keyword_node and title_node:
                        self._knowledge_graph.add_relation(
                            source_id=title_node.id,
                            target_id=keyword_node.id,
                            relation_type="mentions",
                            literature_id=lit_id,
                            confidence=0.8,
                        )
                        total_relations += 1

        self.logger.info(
            f"Knowledge graph built with {total_nodes} nodes and {total_relations} relations"
        )
        return total_nodes + total_relations

    def detect_knowledge_gaps(self) -> List[KnowledgeGap]:
        if self._knowledge_graph is None:
            raise RuntimeError("Knowledge graph not initialized")

        self._state = WorkflowState.DETECTING_KNOWLEDGE_GAPS
        self.logger.info("Detecting knowledge gaps in knowledge graph")

        self._knowledge_gaps = []

        components = self._knowledge_graph.find_disconnected_components()
        if len(components) > 1:
            for i, comp1 in enumerate(components):
                for j, comp2 in enumerate(components[i + 1 :]):
                    if comp1 and comp2:
                        node1 = next(iter(comp1))
                        node2 = next(iter(comp2))

                        gap = KnowledgeGap(
                            id=Utils.generate_id("gap"),
                            description=f"Potential gap between disconnected components in knowledge graph",
                            gap_type="disconnected_components",
                            source_concepts=list(comp1)[:5],
                            target_concepts=list(comp2)[:5],
                            confidence=0.6,
                        )
                        self._knowledge_gaps.append(gap)

        bridges = self._knowledge_graph.find_bridges()
        for source, target in bridges:
            gap = KnowledgeGap(
                id=Utils.generate_id("gap"),
                description=f"Critical bridge connection between {source} and {target}",
                gap_type="critical_bridge",
                source_concepts=[source],
                target_concepts=[target],
                confidence=0.7,
            )
            self._knowledge_gaps.append(gap)

        centrality = self._knowledge_graph.calculate_centrality()
        if centrality:
            min_centrality = min(centrality.values())
            max_centrality = max(centrality.values())

            if max_centrality > min_centrality:
                for node_id, cent in centrality.items():
                    normalized_cent = (cent - min_centrality) / (max_centrality - min_centrality)
                    if normalized_cent < 0.1:
                        node = self._knowledge_graph.get_node(node_id)
                        if node:
                            gap = KnowledgeGap(
                                id=Utils.generate_id("gap"),
                                description=f"Isolated concept: {node.label}",
                                gap_type="isolated_concept",
                                source_concepts=[node_id],
                                confidence=0.5,
                            )
                            self._knowledge_gaps.append(gap)

        self.logger.info(f"Detected {len(self._knowledge_gaps)} knowledge gaps")
        return self._knowledge_gaps

    def generate_hypotheses(self, max_hypotheses: int = 5) -> List[Hypothesis]:
        if self._tree_search is None:
            raise RuntimeError("Tree search not initialized")

        self._state = WorkflowState.GENERATING_HYPOTHESES
        self.logger.info(f"Generating up to {max_hypotheses} hypotheses using tree search")

        if not self._knowledge_gaps:
            self.logger.warning("No knowledge gaps found. Cannot generate hypotheses.")
            return []

        self._tree_search.initialize_root(
            content={
                "knowledge_gaps": [g.to_dict() for g in self._knowledge_gaps],
            },
            metadata={"phase": "hypothesis_generation"},
        )

        def expansion_fn(node: TreeNode) -> List[Any]:
            if node.node_type == NodeType.ROOT:
                expansions = []
                for gap in self._knowledge_gaps:
                    expansions.append(
                        (
                            NodeType.KNOWLEDGE_GAP,
                            {
                                "gap_id": gap.id,
                                "gap_description": gap.description,
                                "gap_type": gap.gap_type,
                            },
                            gap.confidence,
                            {"source_concepts": gap.source_concepts, "target_concepts": gap.target_concepts},
                        )
                    )
                return expansions

            elif node.node_type == NodeType.KNOWLEDGE_GAP:
                expansions = []
                for i in range(self.config.agent.hypothesis_generator.get("max_hypotheses_per_gap", 3)):
                    hypothesis_content = {
                        "title": f"Hypothesis based on {node.content.get('gap_type', 'knowledge gap')}",
                        "description": self._generate_hypothesis_description(node.content),
                        "source_gap_id": node.content.get("gap_id"),
                    }
                    expansions.append(
                        (
                            NodeType.HYPOTHESIS,
                            hypothesis_content,
                            0.8,
                            {"iteration": i},
                        )
                    )
                return expansions

            return []

        def simulation_fn(node: TreeNode) -> float:
            if node.node_type == NodeType.HYPOTHESIS:
                content = node.content
                if isinstance(content, dict):
                    description = content.get("description", "")
                    novelty_score = min(1.0, len(description) / 500)
                    feasibility_score = 0.7
                    return (novelty_score + feasibility_score) / 2
                return 0.5
            elif node.node_type == NodeType.KNOWLEDGE_GAP:
                content = node.content
                if isinstance(content, dict):
                    return content.get("gap_confidence", 0.5)
                return 0.5
            return 0.3

        search_result = self._tree_search.search(
            expansion_fn=expansion_fn,
            simulation_fn=simulation_fn,
        )

        self._hypotheses = []

        all_paths = self._tree_search.get_all_paths()
        for path in all_paths:
            for node in path:
                if node.node_type == NodeType.HYPOTHESIS:
                    content = node.content if isinstance(node.content, dict) else {}

                    hypothesis = Hypothesis(
                        id=Utils.generate_id("hyp"),
                        title=content.get("title", "Untitled Hypothesis"),
                        description=content.get("description", ""),
                        source_knowledge_gap_id=content.get("source_gap_id"),
                        novelty_score=node.average_score,
                        feasibility_score=0.7,
                        logical_consistency_score=0.8,
                    )
                    hypothesis.calculate_overall_score()

                    self._hypotheses.append(hypothesis)

        self._hypotheses.sort(key=lambda h: h.overall_score, reverse=True)
        self._hypotheses = self._hypotheses[:max_hypotheses]

        self.logger.info(f"Generated {len(self._hypotheses)} hypotheses")
        return self._hypotheses

    def _generate_hypothesis_description(self, gap_content: Dict[str, Any]) -> str:
        gap_type = gap_content.get("gap_type", "unknown")
        gap_description = gap_content.get("gap_description", "")

        if gap_type == "disconnected_components":
            return (
                f"Based on the observation that {gap_description}, "
                f"we hypothesize that there exists a previously unrecognized relationship "
                f"between these two domains that could explain observed phenomena in both fields."
            )
        elif gap_type == "critical_bridge":
            return (
                f"Given the critical dependency identified as {gap_description}, "
                f"we hypothesize that strengthening or validating this connection "
                f"could lead to new insights in related research areas."
            )
        elif gap_type == "isolated_concept":
            return (
                f"Considering the isolated concept: {gap_description}, "
                f"we hypothesize that this concept could be connected to other domains "
                f"through analogical reasoning or transfer learning."
            )
        else:
            return (
                f"Based on the identified knowledge gap: {gap_description}, "
                f"we hypothesize that a systematic exploration of this gap "
                f"could reveal new theoretical connections or practical applications."
            )

    def run_full_workflow(
        self,
        literature_directory: Optional[Union[str, Path]] = None,
        max_hypotheses: int = 5,
    ) -> WorkflowResult:
        import time

        start_time = time.time()

        try:
            if literature_directory:
                self.load_literature(directory_path=literature_directory)

            if self._literature_store and self._literature_store.get_all():
                self.build_knowledge_graph()

            if self._knowledge_graph:
                self.detect_knowledge_gaps()

            if self._knowledge_gaps:
                self.generate_hypotheses(max_hypotheses=max_hypotheses)

            self._state = WorkflowState.COMPLETED

            return WorkflowResult(
                state=self._state,
                knowledge_gaps=self._knowledge_gaps,
                hypotheses=self._hypotheses,
                validated_hypotheses=[h for h in self._hypotheses if h.status.value in ["validated", "optimized"]],
                statistics={
                    "literature_count": len(self._literature_store.get_all()) if self._literature_store else 0,
                    "knowledge_gap_count": len(self._knowledge_gaps),
                    "hypothesis_count": len(self._hypotheses),
                },
                errors=self._errors,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            error_msg = f"Workflow failed: {e}"
            self.logger.error(error_msg)
            self._errors.append(error_msg)
            self._state = WorkflowState.ERROR

            return WorkflowResult(
                state=self._state,
                knowledge_gaps=self._knowledge_gaps,
                hypotheses=self._hypotheses,
                statistics={},
                errors=self._errors,
                execution_time=time.time() - start_time,
            )

    @property
    def state(self) -> WorkflowState:
        return self._state

    @property
    def hypotheses(self) -> List[Hypothesis]:
        return self._hypotheses.copy()

    @property
    def knowledge_gaps(self) -> List[KnowledgeGap]:
        return self._knowledge_gaps.copy()

    @property
    def literature_store(self) -> Optional[LiteratureStore]:
        return self._literature_store

    @property
    def knowledge_graph(self) -> Optional[KnowledgeGraph]:
        return self._knowledge_graph

    @property
    def vector_store(self) -> Optional[VectorStore]:
        return self._vector_store
