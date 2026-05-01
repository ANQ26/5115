import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ..tools import Logger, Utils
from .knowledge_graph import KnowledgeGraph, KnowledgeNode, KnowledgeRelation
from .semantic_model import SemanticModel
from .vector_store import VectorStore, VectorEntry


class IntegrationType(Enum):
    SEMANTIC_ONLY = "semantic_only"
    GRAPH_ONLY = "graph_only"
    HYBRID = "hybrid"
    CROSS_DOMAIN = "cross_domain"


class NodeEmbeddingStrategy(Enum):
    LABEL_ONLY = "label_only"
    LABEL_WITH_DESCRIPTION = "label_with_description"
    NEIGHBOR_AWARE = "neighbor_aware"
    PATH_BASED = "path_based"


@dataclass
class SemanticNode:
    node_id: str
    label: str
    entity_type: str
    embedding: List[float]
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    literature_ids: List[str] = field(default_factory=list)
    centrality_score: float = 0.0
    community_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "entity_type": self.entity_type,
            "embedding": self.embedding,
            "description": self.description,
            "metadata": self.metadata,
            "literature_ids": self.literature_ids,
            "centrality_score": self.centrality_score,
            "community_id": self.community_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticNode":
        return cls(
            node_id=data.get("node_id", ""),
            label=data.get("label", ""),
            entity_type=data.get("entity_type", "unknown"),
            embedding=data.get("embedding", []),
            description=data.get("description"),
            metadata=data.get("metadata", {}),
            literature_ids=data.get("literature_ids", []),
            centrality_score=data.get("centrality_score", 0.0),
            community_id=data.get("community_id"),
        )


@dataclass
class SemanticRelation:
    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    semantic_strength: float
    confidence: float = 1.0
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "semantic_strength": self.semantic_strength,
            "confidence": self.confidence,
            "description": self.description,
            "metadata": self.metadata,
        }


@dataclass
class HybridSearchResult:
    result_id: str
    content: str
    semantic_similarity: float
    graph_relevance: float
    combined_score: float
    source_type: str
    node_id: Optional[str] = None
    vector_entry_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "content": self.content,
            "semantic_similarity": self.semantic_similarity,
            "graph_relevance": self.graph_relevance,
            "combined_score": self.combined_score,
            "source_type": self.source_type,
            "node_id": self.node_id,
            "vector_entry_id": self.vector_entry_id,
            "metadata": self.metadata,
        }


@dataclass
class CrossDomainConnection:
    connection_id: str
    source_domain: str
    target_domain: str
    bridge_concepts: List[str]
    semantic_similarity: float
    path_length: int
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "connection_id": self.connection_id,
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "bridge_concepts": self.bridge_concepts,
            "semantic_similarity": self.semantic_similarity,
            "path_length": self.path_length,
            "evidence": self.evidence,
        }


class SemanticIntegrator:
    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        vector_store: VectorStore,
        semantic_model: Optional[SemanticModel] = None,
        logger: Optional[Logger] = None,
        storage_path: Optional[Union[str, Path]] = None,
    ):
        self.knowledge_graph = knowledge_graph
        self.vector_store = vector_store
        self.semantic_model = semantic_model or SemanticModel()
        self.logger = logger or Logger()
        self.storage_path = Path(storage_path) if storage_path else None

        self._semantic_nodes: Dict[str, SemanticNode] = {}
        self._semantic_relations: Dict[str, SemanticRelation] = {}
        self._node_id_to_vector_id: Dict[str, str] = {}
        self._vector_id_to_node_id: Dict[str, str] = {}
        self._community_assignments: Dict[str, int] = {}

        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self._load_from_storage()

    def build_semantic_index(
        self,
        strategy: NodeEmbeddingStrategy = NodeEmbeddingStrategy.LABEL_WITH_DESCRIPTION,
        include_neighbors: bool = True,
    ) -> int:
        self.logger.info(f"Building semantic index with strategy: {strategy.value}")

        self._semantic_nodes.clear()
        self._node_id_to_vector_id.clear()
        self._vector_id_to_node_id.clear()

        centrality = self.knowledge_graph.calculate_centrality()

        all_nodes = list(self.knowledge_graph._nodes.values())
        total_nodes = len(all_nodes)

        for i, node in enumerate(all_nodes):
            semantic_node = self._create_semantic_node(
                node, strategy, include_neighbors, centrality
            )
            if semantic_node:
                self._semantic_nodes[node.id] = semantic_node

                vector_entry = self.vector_store.add(
                    text=self._get_embedding_text(node, strategy),
                    embedding=semantic_node.embedding,
                    metadata={
                        "node_id": node.id,
                        "entity_type": node.entity_type,
                        "label": node.label,
                        "centrality_score": semantic_node.centrality_score,
                    },
                )
                self._node_id_to_vector_id[node.id] = vector_entry.id
                self._vector_id_to_node_id[vector_entry.id] = node.id

            if (i + 1) % 100 == 0:
                self.logger.info(f"Processed {i + 1}/{total_nodes} nodes")

        self._build_semantic_relations()
        self._detect_communities()

        self.logger.info(
            f"Built semantic index with {len(self._semantic_nodes)} nodes "
            f"and {len(self._semantic_relations)} semantic relations"
        )

        if self.storage_path:
            self._save_to_storage()

        return len(self._semantic_nodes)

    def _create_semantic_node(
        self,
        node: KnowledgeNode,
        strategy: NodeEmbeddingStrategy,
        include_neighbors: bool,
        centrality: Dict[str, float],
    ) -> Optional[SemanticNode]:
        try:
            embedding_text = self._get_embedding_text(node, strategy)

            if include_neighbors and strategy == NodeEmbeddingStrategy.NEIGHBOR_AWARE:
                neighbors = self.knowledge_graph.get_neighbors(node.id, depth=1)
                neighbor_texts = " ".join(
                    [n.label for n in neighbors[:5]]
                )
                embedding_text = f"{embedding_text} Related concepts: {neighbor_texts}"

            embedding = self.semantic_model.embed_text(embedding_text)

            return SemanticNode(
                node_id=node.id,
                label=node.label,
                entity_type=node.entity_type,
                embedding=embedding,
                description=node.description,
                metadata=node.metadata.copy(),
                literature_ids=node.literature_ids.copy(),
                centrality_score=centrality.get(node.id, 0.0),
            )
        except Exception as e:
            self.logger.warning(f"Failed to create semantic node for {node.label}: {e}")
            return None

    def _get_embedding_text(
        self, node: KnowledgeNode, strategy: NodeEmbeddingStrategy
    ) -> str:
        if strategy == NodeEmbeddingStrategy.LABEL_ONLY:
            return node.label
        elif strategy == NodeEmbeddingStrategy.LABEL_WITH_DESCRIPTION:
            text = node.label
            if node.description:
                text = f"{text}. {node.description}"
            return text
        elif strategy in [NodeEmbeddingStrategy.NEIGHBOR_AWARE, NodeEmbeddingStrategy.PATH_BASED]:
            text = f"{node.label} ({node.entity_type})"
            if node.description:
                text = f"{text}: {node.description}"
            return text
        return node.label

    def _build_semantic_relations(self) -> None:
        self.logger.info("Building semantic relations...")

        all_relations = list(self.knowledge_graph._relations.values())
        for relation in all_relations:
            source_node = self._semantic_nodes.get(relation.source_id)
            target_node = self._semantic_nodes.get(relation.target_id)

            if source_node and target_node:
                semantic_similarity = Utils.cosine_similarity(
                    source_node.embedding, target_node.embedding
                )

                semantic_relation = SemanticRelation(
                    relation_id=relation.id,
                    source_id=relation.source_id,
                    target_id=relation.target_id,
                    relation_type=relation.relation_type,
                    semantic_strength=semantic_similarity,
                    confidence=relation.confidence,
                    description=relation.description,
                    metadata=relation.metadata.copy(),
                )
                self._semantic_relations[relation.id] = semantic_relation

        self.logger.info(f"Built {len(self._semantic_relations)} semantic relations")

    def _detect_communities(self, min_community_size: int = 3) -> int:
        self.logger.info("Detecting communities in knowledge graph...")

        try:
            import community as community_louvain

            graph = self.knowledge_graph._graph.to_undirected()
            if len(graph.nodes()) == 0:
                return 0

            partition = community_louvain.best_partition(graph)
            self._community_assignments = dict(partition)

            for node_id, community_id in self._community_assignments.items():
                if node_id in self._semantic_nodes:
                    self._semantic_nodes[node_id].community_id = community_id

            community_sizes = {}
            for comm_id in self._community_assignments.values():
                community_sizes[comm_id] = community_sizes.get(comm_id, 0) + 1

            valid_communities = [
                cid for cid, size in community_sizes.items()
                if size >= min_community_size
            ]

            self.logger.info(
                f"Detected {len(valid_communities)} communities "
                f"with min size {min_community_size}"
            )
            return len(valid_communities)

        except ImportError:
            self.logger.warning(
                "python-louvain not installed. Using simple community detection."
            )
            return self._simple_community_detection()

    def _simple_community_detection(self) -> int:
        nodes = list(self._semantic_nodes.values())
        if not nodes:
            return 0

        try:
            from sklearn.cluster import KMeans

            embeddings = np.array([n.embedding for n in nodes])
            n_clusters = min(max(2, len(nodes) // 10), 20)

            if len(nodes) < n_clusters:
                n_clusters = max(1, len(nodes) // 2)

            if n_clusters < 2:
                for node in nodes:
                    node.community_id = 0
                    self._community_assignments[node.node_id] = 0
                return 1

            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)

            for i, node in enumerate(nodes):
                comm_id = int(labels[i])
                node.community_id = comm_id
                self._community_assignments[node.node_id] = comm_id

            self.logger.info(f"Detected {n_clusters} semantic communities")
            return n_clusters

        except ImportError:
            for i, node in enumerate(nodes):
                node.community_id = 0
                self._community_assignments[node.node_id] = 0
            return 1

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        integration_type: IntegrationType = IntegrationType.HYBRID,
        semantic_weight: float = 0.6,
        graph_weight: float = 0.4,
        filter_entity_types: Optional[List[str]] = None,
    ) -> List[HybridSearchResult]:
        if not self._semantic_nodes:
            self.logger.warning("Semantic index not built. Building now...")
            self.build_semantic_index()

        query_embedding = self.semantic_model.embed_text(query)

        semantic_results = []
        if integration_type in [IntegrationType.SEMANTIC_ONLY, IntegrationType.HYBRID]:
            vector_results = self.vector_store.search(query, top_k=top_k * 2)
            for result in vector_results:
                node_id = self._vector_id_to_node_id.get(result["entry_id"])
                if node_id:
                    semantic_node = self._semantic_nodes.get(node_id)
                    if semantic_node:
                        if filter_entity_types and semantic_node.entity_type not in filter_entity_types:
                            continue

                        semantic_results.append({
                            "node_id": node_id,
                            "semantic_score": result["similarity"],
                            "content": result["text"],
                            "vector_entry_id": result["entry_id"],
                            "metadata": result["metadata"],
                        })

        graph_results = []
        if integration_type in [IntegrationType.GRAPH_ONLY, IntegrationType.HYBRID]:
            graph_results = self._graph_based_search(
                query_embedding, top_k * 2, filter_entity_types
            )

        all_results = {}

        for sr in semantic_results:
            node_id = sr["node_id"]
            if node_id not in all_results:
                all_results[node_id] = {
                    "node_id": node_id,
                    "semantic_score": sr["semantic_score"],
                    "graph_score": 0.0,
                    "content": sr["content"],
                    "vector_entry_id": sr["vector_entry_id"],
                    "metadata": sr["metadata"],
                }
            else:
                all_results[node_id]["semantic_score"] = max(
                    all_results[node_id]["semantic_score"], sr["semantic_score"]
                )

        for gr in graph_results:
            node_id = gr["node_id"]
            if node_id not in all_results:
                semantic_node = self._semantic_nodes.get(node_id)
                all_results[node_id] = {
                    "node_id": node_id,
                    "semantic_score": Utils.cosine_similarity(
                        query_embedding, semantic_node.embedding
                    ) if semantic_node else 0.0,
                    "graph_score": gr["graph_score"],
                    "content": gr["content"],
                    "vector_entry_id": None,
                    "metadata": gr.get("metadata", {}),
                }
            else:
                all_results[node_id]["graph_score"] = max(
                    all_results[node_id]["graph_score"], gr["graph_score"]
                )

        hybrid_results = []
        for node_id, result_data in all_results.items():
            if integration_type == IntegrationType.SEMANTIC_ONLY:
                combined_score = result_data["semantic_score"]
            elif integration_type == IntegrationType.GRAPH_ONLY:
                combined_score = result_data["graph_score"]
            else:
                combined_score = (
                    semantic_weight * result_data["semantic_score"]
                    + graph_weight * result_data["graph_score"]
                )

            semantic_node = self._semantic_nodes.get(node_id)
            hybrid_results.append(
                HybridSearchResult(
                    result_id=Utils.generate_id("hsr"),
                    content=result_data["content"],
                    semantic_similarity=result_data["semantic_score"],
                    graph_relevance=result_data["graph_score"],
                    combined_score=combined_score,
                    source_type="hybrid",
                    node_id=node_id,
                    vector_entry_id=result_data["vector_entry_id"],
                    metadata={
                        **result_data["metadata"],
                        "entity_type": semantic_node.entity_type if semantic_node else None,
                        "centrality_score": semantic_node.centrality_score if semantic_node else 0.0,
                        "community_id": semantic_node.community_id if semantic_node else None,
                    },
                )
            )

        hybrid_results.sort(key=lambda x: x.combined_score, reverse=True)
        return hybrid_results[:top_k]

    def _graph_based_search(
        self,
        query_embedding: List[float],
        top_k: int,
        filter_entity_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        results = []

        for node_id, semantic_node in self._semantic_nodes.items():
            if filter_entity_types and semantic_node.entity_type not in filter_entity_types:
                continue

            semantic_similarity = Utils.cosine_similarity(
                query_embedding, semantic_node.embedding
            )

            centrality_bonus = semantic_node.centrality_score * 0.2
            community_bonus = 0.0

            graph_score = semantic_similarity * 0.6 + centrality_bonus + community_bonus

            results.append({
                "node_id": node_id,
                "graph_score": graph_score,
                "content": semantic_node.label,
                "metadata": {
                    "entity_type": semantic_node.entity_type,
                    "centrality": semantic_node.centrality_score,
                },
            })

        results.sort(key=lambda x: x["graph_score"], reverse=True)
        return results[:top_k]

    def find_cross_domain_connections(
        self,
        source_concepts: List[str],
        target_domain: Optional[str] = None,
        max_path_length: int = 3,
        top_k: int = 5,
    ) -> List[CrossDomainConnection]:
        self.logger.info(
            f"Finding cross-domain connections from {source_concepts} "
            f"to {target_domain or 'any domain'}"
        )

        if not self._semantic_nodes:
            self.build_semantic_index()

        source_node_ids = []
        for concept in source_concepts:
            search_results = self.hybrid_search(
                concept, top_k=5, integration_type=IntegrationType.SEMANTIC_ONLY
            )
            for result in search_results:
                if result.node_id and result.combined_score > 0.7:
                    source_node_ids.append(result.node_id)

        if not source_node_ids:
            self.logger.warning("No source concepts found in knowledge graph")
            return []

        connections = []

        for source_id in source_node_ids:
            source_node = self._semantic_nodes.get(source_id)
            if not source_node:
                continue

            paths = self._find_semantic_paths(
                source_id, max_path_length, target_domain
            )

            for path in paths:
                if len(path) < 2:
                    continue

                target_id = path[-1]
                target_node = self._semantic_nodes.get(target_id)
                if not target_node:
                    continue

                bridge_concepts = []
                for node_id in path[1:-1]:
                    bridge_node = self._semantic_nodes.get(node_id)
                    if bridge_node:
                        bridge_concepts.append(bridge_node.label)

                path_similarity = self._calculate_path_semantic_coherence(path)

                evidence = []
                for i in range(len(path) - 1):
                    node_i = self._semantic_nodes.get(path[i])
                    node_j = self._semantic_nodes.get(path[i + 1])
                    if node_i and node_j:
                        rel_similarity = Utils.cosine_similarity(
                            node_i.embedding, node_j.embedding
                        )
                        evidence.append({
                            "from": node_i.label,
                            "to": node_j.label,
                            "semantic_similarity": rel_similarity,
                        })

                connection = CrossDomainConnection(
                    connection_id=Utils.generate_id("cdc"),
                    source_domain=source_node.entity_type,
                    target_domain=target_node.entity_type,
                    bridge_concepts=bridge_concepts,
                    semantic_similarity=path_similarity,
                    path_length=len(path) - 1,
                    evidence=evidence,
                )
                connections.append(connection)

        connections.sort(key=lambda x: x.semantic_similarity, reverse=True)

        unique_connections = []
        seen_pairs = set()
        for conn in connections:
            pair = (conn.source_domain, conn.target_domain, tuple(sorted(conn.bridge_concepts)))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_connections.append(conn)
                if len(unique_connections) >= top_k:
                    break

        self.logger.info(f"Found {len(unique_connections)} cross-domain connections")
        return unique_connections

    def _find_semantic_paths(
        self,
        start_id: str,
        max_depth: int,
        target_domain: Optional[str],
    ) -> List[List[str]]:
        paths = []
        visited = set()

        def dfs(current_id: str, path: List[str], depth: int):
            if depth > max_depth:
                return

            if current_id in visited:
                return
            visited.add(current_id)

            new_path = path + [current_id]

            current_node = self._semantic_nodes.get(current_id)
            if current_node and len(new_path) > 1:
                if target_domain is None or current_node.entity_type == target_domain:
                    paths.append(new_path)

            neighbors = self.knowledge_graph.get_neighbors(current_id, depth=1)
            for neighbor in neighbors:
                dfs(neighbor.id, new_path, depth + 1)

            visited.remove(current_id)

        dfs(start_id, [], 0)
        return paths

    def _calculate_path_semantic_coherence(self, path: List[str]) -> float:
        if len(path) < 2:
            return 0.0

        similarities = []
        for i in range(len(path) - 1):
            node_i = self._semantic_nodes.get(path[i])
            node_j = self._semantic_nodes.get(path[i + 1])

            if node_i and node_j:
                similarity = Utils.cosine_similarity(
                    node_i.embedding, node_j.embedding
                )
                similarities.append(similarity)

        if not similarities:
            return 0.0

        avg_similarity = sum(similarities) / len(similarities)
        length_penalty = 1.0 / (1.0 + 0.1 * (len(path) - 2))

        return avg_similarity * length_penalty

    def get_semantic_node(self, node_id: str) -> Optional[SemanticNode]:
        return self._semantic_nodes.get(node_id)

    def get_community_nodes(self, community_id: int) -> List[SemanticNode]:
        return [
            node for node in self._semantic_nodes.values()
            if node.community_id == community_id
        ]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "semantic_nodes": len(self._semantic_nodes),
            "semantic_relations": len(self._semantic_relations),
            "communities": len(set(self._community_assignments.values())) if self._community_assignments else 0,
            "vector_entries_indexed": len(self._node_id_to_vector_id),
        }

    def _save_to_storage(self) -> None:
        if not self.storage_path:
            return

        try:
            nodes_data = {
                nid: node.to_dict()
                for nid, node in self._semantic_nodes.items()
            }
            Utils.save_json(nodes_data, self.storage_path / "semantic_nodes.json")

            relations_data = {
                rid: rel.to_dict()
                for rid, rel in self._semantic_relations.items()
            }
            Utils.save_json(relations_data, self.storage_path / "semantic_relations.json")

            mappings = {
                "node_to_vector": self._node_id_to_vector_id,
                "vector_to_node": self._vector_id_to_node_id,
                "communities": self._community_assignments,
            }
            Utils.save_json(mappings, self.storage_path / "mappings.json")

            self.logger.info("Saved semantic integration data to storage")
        except Exception as e:
            self.logger.error(f"Failed to save semantic integration data: {e}")

    def _load_from_storage(self) -> None:
        if not self.storage_path:
            return

        nodes_path = self.storage_path / "semantic_nodes.json"
        if nodes_path.exists():
            try:
                data = Utils.load_json(nodes_path)
                self._semantic_nodes = {
                    nid: SemanticNode.from_dict(node_data)
                    for nid, node_data in data.items()
                }
                self.logger.info(f"Loaded {len(self._semantic_nodes)} semantic nodes")
            except Exception as e:
                self.logger.error(f"Failed to load semantic nodes: {e}")

        relations_path = self.storage_path / "semantic_relations.json"
        if relations_path.exists():
            try:
                data = Utils.load_json(relations_path)
                self._semantic_relations = {
                    rid: SemanticRelation(**rel_data)
                    for rid, rel_data in data.items()
                }
            except Exception as e:
                self.logger.error(f"Failed to load semantic relations: {e}")

        mappings_path = self.storage_path / "mappings.json"
        if mappings_path.exists():
            try:
                data = Utils.load_json(mappings_path)
                self._node_id_to_vector_id = data.get("node_to_vector", {})
                self._vector_id_to_node_id = data.get("vector_to_node", {})
                self._community_assignments = data.get("communities", {})
            except Exception as e:
                self.logger.error(f"Failed to load mappings: {e}")
