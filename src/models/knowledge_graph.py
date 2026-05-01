import networkx as nx
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ..tools import Logger, Utils


@dataclass
class KnowledgeNode:
    id: str
    label: str
    entity_type: str
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    literature_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "entity_type": self.entity_type,
            "description": self.description,
            "metadata": self.metadata,
            "literature_ids": self.literature_ids,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeNode":
        return cls(
            id=data.get("id", Utils.generate_id("node")),
            label=data.get("label", ""),
            entity_type=data.get("entity_type", "unknown"),
            description=data.get("description"),
            metadata=data.get("metadata", {}),
            literature_ids=data.get("literature_ids", []),
        )


@dataclass
class KnowledgeRelation:
    id: str
    source_id: str
    target_id: str
    relation_type: str
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    literature_ids: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "description": self.description,
            "metadata": self.metadata,
            "literature_ids": self.literature_ids,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeRelation":
        return cls(
            id=data.get("id", Utils.generate_id("rel")),
            source_id=data.get("source_id", ""),
            target_id=data.get("target_id", ""),
            relation_type=data.get("relation_type", "related_to"),
            description=data.get("description"),
            metadata=data.get("metadata", {}),
            literature_ids=data.get("literature_ids", []),
            confidence=data.get("confidence", 1.0),
        )


class KnowledgeGraph:
    def __init__(
        self,
        storage_path: Optional[Union[str, Path]] = None,
        logger: Optional[Logger] = None,
    ):
        self.logger = logger or Logger()
        self.storage_path = Path(storage_path) if storage_path else None
        self._graph: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, KnowledgeNode] = {}
        self._relations: Dict[str, KnowledgeRelation] = {}

        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self._load_from_storage()

    def add_node(
        self,
        label: str,
        entity_type: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        literature_id: Optional[str] = None,
    ) -> KnowledgeNode:
        existing_node = self._find_node_by_label(label, entity_type)
        if existing_node:
            if literature_id and literature_id not in existing_node.literature_ids:
                existing_node.literature_ids.append(literature_id)
            self._update_graph_node(existing_node)
            return existing_node

        node = KnowledgeNode(
            id=Utils.generate_id("node"),
            label=label,
            entity_type=entity_type,
            description=description,
            metadata=metadata or {},
            literature_ids=[literature_id] if literature_id else [],
        )

        self._nodes[node.id] = node
        self._graph.add_node(node.id, **node.to_dict())

        if self.storage_path:
            self._save_node_to_storage(node)

        self.logger.debug(f"Added knowledge node: {node.label} ({node.entity_type})")
        return node

    def _find_node_by_label(self, label: str, entity_type: Optional[str] = None) -> Optional[KnowledgeNode]:
        for node in self._nodes.values():
            if node.label.lower() == label.lower():
                if entity_type is None or node.entity_type == entity_type:
                    return node
        return None

    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        return self._nodes.get(node_id)

    def get_nodes_by_type(self, entity_type: str) -> List[KnowledgeNode]:
        return [
            node for node in self._nodes.values()
            if node.entity_type == entity_type
        ]

    def get_nodes_by_literature(self, literature_id: str) -> List[KnowledgeNode]:
        return [
            node for node in self._nodes.values()
            if literature_id in node.literature_ids
        ]

    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        literature_id: Optional[str] = None,
        confidence: float = 1.0,
    ) -> Optional[KnowledgeRelation]:
        if source_id not in self._nodes or target_id not in self._nodes:
            self.logger.warning(
                f"Cannot create relation: source or target node not found"
            )
            return None

        existing_relation = self._find_relation(
            source_id, target_id, relation_type
        )
        if existing_relation:
            if literature_id and literature_id not in existing_relation.literature_ids:
                existing_relation.literature_ids.append(literature_id)
            existing_relation.confidence = max(existing_relation.confidence, confidence)
            self._update_graph_relation(existing_relation)
            return existing_relation

        relation = KnowledgeRelation(
            id=Utils.generate_id("rel"),
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            description=description,
            metadata=metadata or {},
            literature_ids=[literature_id] if literature_id else [],
            confidence=confidence,
        )

        self._relations[relation.id] = relation
        self._graph.add_edge(
            relation.source_id,
            relation.target_id,
            **relation.to_dict(),
        )

        if self.storage_path:
            self._save_relation_to_storage(relation)

        self.logger.debug(
            f"Added knowledge relation: {self._nodes[source_id].label} "
            f"-> [{relation_type}] -> {self._nodes[target_id].label}"
        )
        return relation

    def _find_relation(
        self, source_id: str, target_id: str, relation_type: str
    ) -> Optional[KnowledgeRelation]:
        for relation in self._relations.values():
            if (
                relation.source_id == source_id
                and relation.target_id == target_id
                and relation.relation_type == relation_type
            ):
                return relation
        return None

    def get_relation(self, relation_id: str) -> Optional[KnowledgeRelation]:
        return self._relations.get(relation_id)

    def get_relations_from(self, source_id: str) -> List[KnowledgeRelation]:
        return [
            rel for rel in self._relations.values()
            if rel.source_id == source_id
        ]

    def get_relations_to(self, target_id: str) -> List[KnowledgeRelation]:
        return [
            rel for rel in self._relations.values()
            if rel.target_id == target_id
        ]

    def get_relations_by_type(self, relation_type: str) -> List[KnowledgeRelation]:
        return [
            rel for rel in self._relations.values()
            if rel.relation_type == relation_type
        ]

    def find_shortest_path(
        self, source_id: str, target_id: str
    ) -> Optional[List[KnowledgeNode]]:
        try:
            path_ids = nx.shortest_path(self._graph, source_id, target_id)
            return [self._nodes[nid] for nid in path_ids]
        except nx.NetworkXNoPath:
            return None
        except nx.NodeNotFound:
            return None

    def find_all_paths(
        self, source_id: str, target_id: str, cutoff: int = 3
    ) -> List[List[KnowledgeNode]]:
        try:
            paths = list(nx.all_simple_paths(self._graph, source_id, target_id, cutoff=cutoff))
            return [
                [self._nodes[nid] for nid in path]
                for path in paths
            ]
        except nx.NodeNotFound:
            return []

    def get_neighbors(self, node_id: str, depth: int = 1) -> List[KnowledgeNode]:
        neighbors = set()

        def _get_neighbors_recursive(nid: str, current_depth: int):
            if current_depth > depth:
                return

            for neighbor_id in self._graph.neighbors(nid):
                neighbors.add(neighbor_id)
                _get_neighbors_recursive(neighbor_id, current_depth + 1)

            for predecessor_id in self._graph.predecessors(nid):
                neighbors.add(predecessor_id)
                _get_neighbors_recursive(predecessor_id, current_depth + 1)

        _get_neighbors_recursive(node_id, 1)
        return [self._nodes[nid] for nid in neighbors if nid in self._nodes]

    def find_disconnected_components(self) -> List[Set[str]]:
        return list(nx.weakly_connected_components(self._graph))

    def find_bridges(self) -> List[Tuple[str, str]]:
        undirected_graph = self._graph.to_undirected()
        return list(nx.bridges(undirected_graph))

    def calculate_centrality(self) -> Dict[str, float]:
        return nx.degree_centrality(self._graph)

    def search_nodes(
        self,
        keyword: str,
        entity_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        keyword_lower = keyword.lower()
        results = []

        for node in self._nodes.values():
            if entity_types and node.entity_type not in entity_types:
                continue

            if (
                keyword_lower in node.label.lower()
                or (node.description and keyword_lower in node.description.lower())
            ):
                results.append({
                    "node_id": node.id,
                    "label": node.label,
                    "entity_type": node.entity_type,
                    "description": node.description,
                    "literature_count": len(node.literature_ids),
                })

        return results

    def get_statistics(self) -> Dict[str, Any]:
        if not self._nodes:
            return {
                "total_nodes": 0,
                "total_relations": 0,
                "entity_types": {},
                "relation_types": {},
                "density": 0.0,
            }

        entity_types = {}
        for node in self._nodes.values():
            entity_types[node.entity_type] = entity_types.get(node.entity_type, 0) + 1

        relation_types = {}
        for relation in self._relations.values():
            relation_types[relation.relation_type] = relation_types.get(
                relation.relation_type, 0
            ) + 1

        return {
            "total_nodes": len(self._nodes),
            "total_relations": len(self._relations),
            "entity_types": entity_types,
            "relation_types": relation_types,
            "density": nx.density(self._graph),
            "connected_components": len(list(nx.weakly_connected_components(self._graph))),
        }

    def _update_graph_node(self, node: KnowledgeNode) -> None:
        if node.id in self._graph.nodes:
            self._graph.nodes[node.id].update(node.to_dict())

    def _update_graph_relation(self, relation: KnowledgeRelation) -> None:
        if self._graph.has_edge(relation.source_id, relation.target_id):
            self._graph[relation.source_id][relation.target_id].update(
                relation.to_dict()
            )

    def _save_node_to_storage(self, node: KnowledgeNode) -> None:
        if not self.storage_path:
            return

        nodes_dir = self.storage_path / "nodes"
        nodes_dir.mkdir(exist_ok=True)
        file_path = nodes_dir / f"{node.id}.json"
        Utils.save_json(node.to_dict(), file_path)

    def _save_relation_to_storage(self, relation: KnowledgeRelation) -> None:
        if not self.storage_path:
            return

        relations_dir = self.storage_path / "relations"
        relations_dir.mkdir(exist_ok=True)
        file_path = relations_dir / f"{relation.id}.json"
        Utils.save_json(relation.to_dict(), file_path)

    def _load_from_storage(self) -> None:
        if not self.storage_path:
            return

        nodes_dir = self.storage_path / "nodes"
        if nodes_dir.exists():
            for file_path in nodes_dir.glob("*.json"):
                try:
                    data = Utils.load_json(file_path)
                    node = KnowledgeNode.from_dict(data)
                    self._nodes[node.id] = node
                    self._graph.add_node(node.id, **node.to_dict())
                except Exception as e:
                    self.logger.error(f"Failed to load node {file_path}: {e}")

        relations_dir = self.storage_path / "relations"
        if relations_dir.exists():
            for file_path in relations_dir.glob("*.json"):
                try:
                    data = Utils.load_json(file_path)
                    relation = KnowledgeRelation.from_dict(data)
                    if (
                        relation.source_id in self._nodes
                        and relation.target_id in self._nodes
                    ):
                        self._relations[relation.id] = relation
                        self._graph.add_edge(
                            relation.source_id,
                            relation.target_id,
                            **relation.to_dict(),
                        )
                except Exception as e:
                    self.logger.error(f"Failed to load relation {file_path}: {e}")

        self.logger.info(
            f"Loaded {len(self._nodes)} nodes and {len(self._relations)} relations from storage"
        )
