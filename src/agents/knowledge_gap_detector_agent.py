import time
from typing import Any, Dict, List, Optional, Type, Union

from ..core import KnowledgeGap
from ..models import KnowledgeGraph, SemanticModel, VectorStore
from ..tools import Config, Logger, Utils
from .agent_base import AgentBase, AgentMessage, AgentResponse, AgentStatus


class KnowledgeGapDetectorAgent(AgentBase):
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
            agent_type="knowledge_gap_detector",
            config=config,
            logger=logger,
        )

        self._knowledge_graph = knowledge_graph
        self._vector_store = vector_store
        self._semantic_model = semantic_model
        self._detected_gaps: List[KnowledgeGap] = []

    def get_capabilities(self) -> List[str]:
        return [
            "analyze_knowledge_graph_structure",
            "detect_disconnected_components",
            "identify_critical_bridges",
            "find_isolated_concepts",
            "detect_cross_discipline_gaps",
            "analyze_semantic_discontinuities",
            "rank_knowledge_gaps_by_importance",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse(
                success=False,
                errors=["No task provided to KnowledgeGapDetectorAgent"],
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            if task_type == "analyze_graph":
                response = self._analyze_graph(task)
            elif task_type == "detect_all_gaps":
                response = self._detect_all_gaps(task)
            elif task_type == "detect_disconnected_components":
                response = self._detect_disconnected_components(task)
            elif task_type == "detect_critical_bridges":
                response = self._detect_critical_bridges(task)
            elif task_type == "detect_isolated_concepts":
                response = self._detect_isolated_concepts(task)
            elif task_type == "rank_gaps":
                response = self._rank_gaps(task)
            elif task_type == "analyze_semantic_gaps":
                response = self._analyze_semantic_gaps(task)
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
            error_msg = f"KnowledgeGapDetectorAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse(
                success=False,
                errors=[error_msg],
            )

    def _analyze_graph(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._knowledge_graph:
            return AgentResponse(
                success=False,
                errors=["Knowledge graph not available for analysis"],
            )

        stats = self._knowledge_graph.get_statistics()

        components = self._knowledge_graph.find_disconnected_components()
        bridges = self._knowledge_graph.find_bridges()
        centrality = self._knowledge_graph.calculate_centrality()

        analysis_result = {
            "basic_statistics": stats,
            "disconnected_components_count": len(components),
            "component_sizes": [len(c) for c in components],
            "critical_bridges_count": len(bridges),
            "bridges": bridges,
            "centrality_analysis": {
                "most_central": (
                    max(centrality.items(), key=lambda x: x[1])[0]
                    if centrality
                    else None
                ),
                "least_central": (
                    min(centrality.items(), key=lambda x: x[1])[0]
                    if centrality
                    else None
                ),
            },
        }

        return AgentResponse(
            success=True,
            data=analysis_result,
        )

    def _detect_all_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        self._detected_gaps = []

        if self._knowledge_graph:
            components = self._knowledge_graph.find_disconnected_components()
            if len(components) > 1:
                for i, comp1 in enumerate(components):
                    for j, comp2 in enumerate(components[i + 1 :]):
                        if comp1 and comp2:
                            gap = KnowledgeGap(
                                id=Utils.generate_id("gap"),
                                description=f"Potential gap between disconnected components: {len(comp1)} nodes and {len(comp2)} nodes",
                                gap_type="disconnected_components",
                                source_concepts=list(comp1)[:10],
                                target_concepts=list(comp2)[:10],
                                confidence=0.6,
                                metadata={
                                    "component1_size": len(comp1),
                                    "component2_size": len(comp2),
                                },
                            )
                            self._detected_gaps.append(gap)

            bridges = self._knowledge_graph.find_bridges()
            for source, target in bridges:
                source_node = self._knowledge_graph.get_node(source)
                target_node = self._knowledge_graph.get_node(target)

                gap = KnowledgeGap(
                    id=Utils.generate_id("gap"),
                    description=f"Critical bridge between '{source_node.label if source_node else source}' and '{target_node.label if target_node else target}'",
                    gap_type="critical_bridge",
                    source_concepts=[source],
                    target_concepts=[target],
                    confidence=0.75,
                    metadata={
                        "source_label": source_node.label if source_node else None,
                        "target_label": target_node.label if target_node else None,
                    },
                )
                self._detected_gaps.append(gap)

            centrality = self._knowledge_graph.calculate_centrality()
            if centrality:
                values = list(centrality.values())
                if max(values) > min(values):
                    threshold = min(values) + (max(values) - min(values)) * 0.1
                    for node_id, cent in centrality.items():
                        if cent <= threshold:
                            node = self._knowledge_graph.get_node(node_id)
                            if node:
                                gap = KnowledgeGap(
                                    id=Utils.generate_id("gap"),
                                    description=f"Isolated concept: '{node.label}' with low centrality",
                                    gap_type="isolated_concept",
                                    source_concepts=[node_id],
                                    confidence=0.55,
                                    metadata={
                                        "node_label": node.label,
                                        "node_type": node.entity_type,
                                        "centrality_score": cent,
                                    },
                                )
                                self._detected_gaps.append(gap)

        return AgentResponse(
            success=True,
            data={
                "gap_count": len(self._detected_gaps),
                "gaps": [g.to_dict() for g in self._detected_gaps],
            },
        )

    def _detect_disconnected_components(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._knowledge_graph:
            return AgentResponse(
                success=False,
                errors=["Knowledge graph not available"],
            )

        components = self._knowledge_graph.find_disconnected_components()

        gaps = []
        if len(components) > 1:
            for i, comp1 in enumerate(components):
                for j, comp2 in enumerate(components[i + 1 :]):
                    if comp1 and comp2:
                        gap = KnowledgeGap(
                            id=Utils.generate_id("gap"),
                            description=f"Gap between components of size {len(comp1)} and {len(comp2)}",
                            gap_type="disconnected_components",
                            source_concepts=list(comp1)[:10],
                            target_concepts=list(comp2)[:10],
                            confidence=0.6,
                        )
                        gaps.append(gap)
                        self._detected_gaps.append(gap)

        return AgentResponse(
            success=True,
            data={
                "total_components": len(components),
                "component_sizes": [len(c) for c in components],
                "gaps_found": len(gaps),
                "gaps": [g.to_dict() for g in gaps],
            },
        )

    def _detect_critical_bridges(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._knowledge_graph:
            return AgentResponse(
                success=False,
                errors=["Knowledge graph not available"],
            )

        bridges = self._knowledge_graph.find_bridges()

        gaps = []
        for source, target in bridges:
            source_node = self._knowledge_graph.get_node(source)
            target_node = self._knowledge_graph.get_node(target)

            gap = KnowledgeGap(
                id=Utils.generate_id("gap"),
                description=f"Critical bridge connection requiring validation",
                gap_type="critical_bridge",
                source_concepts=[source],
                target_concepts=[target],
                confidence=0.75,
                metadata={
                    "source_label": source_node.label if source_node else None,
                    "target_label": target_node.label if target_node else None,
                },
            )
            gaps.append(gap)
            self._detected_gaps.append(gap)

        return AgentResponse(
            success=True,
            data={
                "bridge_count": len(bridges),
                "bridges": bridges,
                "gaps": [g.to_dict() for g in gaps],
            },
        )

    def _detect_isolated_concepts(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._knowledge_graph:
            return AgentResponse(
                success=False,
                errors=["Knowledge graph not available"],
            )

        centrality = self._knowledge_graph.calculate_centrality()
        if not centrality:
            return AgentResponse(
                success=True,
                data={"isolated_concepts": [], "gaps": []},
            )

        values = list(centrality.values())
        threshold = min(values) + (max(values) - min(values)) * 0.1

        gaps = []
        isolated_concepts = []

        for node_id, cent in centrality.items():
            if cent <= threshold:
                node = self._knowledge_graph.get_node(node_id)
                if node:
                    isolated_concepts.append(
                        {
                            "node_id": node_id,
                            "label": node.label,
                            "entity_type": node.entity_type,
                            "centrality_score": cent,
                        }
                    )

                    gap = KnowledgeGap(
                        id=Utils.generate_id("gap"),
                        description=f"Isolated concept: {node.label}",
                        gap_type="isolated_concept",
                        source_concepts=[node_id],
                        confidence=0.55,
                    )
                    gaps.append(gap)
                    self._detected_gaps.append(gap)

        return AgentResponse(
            success=True,
            data={
                "isolated_count": len(isolated_concepts),
                "isolated_concepts": isolated_concepts,
                "gaps": [g.to_dict() for g in gaps],
            },
        )

    def _rank_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._detected_gaps:
            return AgentResponse(
                success=True,
                data={"ranked_gaps": [], "message": "No gaps to rank"},
            )

        confidence_weights = {
            "critical_bridge": 1.5,
            "disconnected_components": 1.2,
            "isolated_concept": 1.0,
        }

        ranked = sorted(
            self._detected_gaps,
            key=lambda g: (
                g.confidence * confidence_weights.get(g.gap_type, 1.0),
                len(g.source_concepts) + len(g.target_concepts),
            ),
            reverse=True,
        )

        return AgentResponse(
            success=True,
            data={
                "total_gaps": len(ranked),
                "ranked_gaps": [
                    {
                        "rank": i + 1,
                        "gap_id": g.id,
                        "gap_type": g.gap_type,
                        "description": g.description,
                        "confidence": g.confidence,
                        "weighted_score": g.confidence * confidence_weights.get(g.gap_type, 1.0),
                    }
                    for i, g in enumerate(ranked)
                ],
            },
        )

    def _analyze_semantic_gaps(self, task: Dict[str, Any]) -> AgentResponse:
        if not self._semantic_model or not self._vector_store:
            return AgentResponse(
                success=False,
                errors=["Semantic model or vector store not available for semantic gap analysis"],
            )

        query = task.get("query", "")
        if not query:
            return AgentResponse(
                success=False,
                errors=["Query is required for semantic gap analysis"],
            )

        search_results = self._vector_store.search(query, top_k=20)

        if not search_results:
            return AgentResponse(
                success=True,
                data={"semantic_gaps": [], "message": "No relevant documents found"},
            )

        texts = [r.get("text", "") for r in search_results]
        clusters = self._semantic_model.cluster_by_semantics(texts, n_clusters=3)

        semantic_gaps = []
        if len(clusters) > 1:
            cluster_keys = list(clusters.keys())
            for i, key1 in enumerate(cluster_keys):
                for j, key2 in enumerate(cluster_keys[i + 1 :]):
                    cluster1 = clusters[key1]
                    cluster2 = clusters[key2]

                    if cluster1 and cluster2:
                        gap = KnowledgeGap(
                            id=Utils.generate_id("gap"),
                            description=f"Semantic gap between cluster {key1} ({len(cluster1)} texts) and cluster {key2} ({len(cluster2)} texts)",
                            gap_type="semantic_discontinuity",
                            source_concepts=[c.get("text", "")[:50] for c in cluster1[:3]],
                            target_concepts=[c.get("text", "")[:50] for c in cluster2[:3]],
                            confidence=0.65,
                            metadata={
                                "cluster1_size": len(cluster1),
                                "cluster2_size": len(cluster2),
                            },
                        )
                        semantic_gaps.append(gap)

        return AgentResponse(
            success=True,
            data={
                "query": query,
                "search_results_count": len(search_results),
                "clusters_found": len(clusters),
                "semantic_gaps": [g.to_dict() for g in semantic_gaps],
            },
        )

    @property
    def detected_gaps(self) -> List[KnowledgeGap]:
        return self._detected_gaps.copy()

    @property
    def knowledge_graph(self) -> Optional[KnowledgeGraph]:
        return self._knowledge_graph
