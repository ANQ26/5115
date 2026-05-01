import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ..tools import Config, Logger, Utils


class NodeType(Enum):
    ROOT = "root"
    KNOWLEDGE_GAP = "knowledge_gap"
    HYPOTHESIS = "hypothesis"
    VALIDATION = "validation"
    CONCEPT = "concept"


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
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeNode":
        return cls(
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


@dataclass
class SearchResult:
    best_path: List[TreeNode]
    best_score: float
    total_iterations: int
    explored_nodes: int
    execution_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class TreeSearch:
    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()

        self._nodes: Dict[str, TreeNode] = {}
        self._root: Optional[TreeNode] = None

        self.max_depth = self.config.tree_search.max_depth
        self.max_branches = self.config.tree_search.max_branches
        self.exploration_weight = self.config.tree_search.exploration_weight
        self.max_iterations = self.config.tree_search.max_iterations

    def initialize_root(self, content: Any = None, metadata: Optional[Dict[str, Any]] = None) -> TreeNode:
        self._root = TreeNode(
            id=Utils.generate_id("root"),
            node_type=NodeType.ROOT,
            content=content,
            metadata=metadata or {},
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

    def select(self, node: TreeNode) -> TreeNode:
        while self.get_children(node):
            children = self.get_children(node)
            if not children:
                break

            best_child = max(
                children,
                key=lambda child: self._ucb_score(child),
            )
            node = best_child

        return node

    def _ucb_score(self, node: TreeNode) -> float:
        parent = self.get_parent(node)
        parent_visits = parent.visit_count if parent else 1

        if node.visit_count == 0:
            return float("inf")

        exploitation = node.average_score
        exploration = self.exploration_weight * math.sqrt(
            math.log(parent_visits) / node.visit_count
        )
        prior = node.prior_probability

        return exploitation + exploration + prior * 0.1

    def expand(
        self,
        node: TreeNode,
        expansion_fn: Callable[[TreeNode], List[Tuple[NodeType, Any, float, Dict[str, Any]]]],
    ) -> List[TreeNode]:
        if len(node.children_ids) >= self.max_branches:
            self.logger.debug(f"Node {node.id} already at max branches, skipping expansion")
            return []

        if node.depth >= self.max_depth:
            self.logger.debug(f"Node {node.id} at max depth, skipping expansion")
            return []

        expansions = expansion_fn(node)
        new_nodes = []

        for i, (node_type, content, prior_prob, metadata) in enumerate(expansions):
            if len(node.children_ids) + i >= self.max_branches:
                break

            new_node = self.create_node(
                node_type=node_type,
                content=content,
                parent=node,
                metadata=metadata,
                prior_probability=prior_prob,
            )
            new_nodes.append(new_node)

        self.logger.debug(f"Expanded node {node.id} with {len(new_nodes)} children")
        return new_nodes

    def simulate(
        self,
        node: TreeNode,
        simulation_fn: Callable[[TreeNode], float],
        max_depth: Optional[int] = None,
    ) -> float:
        current_depth = 0
        max_sim_depth = max_depth or (self.max_depth - node.depth)
        total_score = 0.0
        steps = 0

        temp_node = node

        while current_depth < max_sim_depth:
            score = simulation_fn(temp_node)
            total_score += score
            steps += 1

            children = self.get_children(temp_node)
            if not children:
                break

            temp_node = children[0]
            current_depth += 1

        return total_score / max(steps, 1)

    def backpropagate(self, node: TreeNode, score: float) -> None:
        current_node = node

        while current_node is not None:
            current_node.visit_count += 1
            current_node.total_score += score
            current_node.average_score = (
                current_node.total_score / current_node.visit_count
            )
            current_node = self.get_parent(current_node)

    def search(
        self,
        expansion_fn: Callable[[TreeNode], List[Tuple[NodeType, Any, float, Dict[str, Any]]]],
        simulation_fn: Callable[[TreeNode], float],
        n_iterations: Optional[int] = None,
    ) -> SearchResult:
        import time

        start_time = time.time()

        if self._root is None:
            self.initialize_root()

        iterations = n_iterations or self.max_iterations

        for i in range(iterations):
            selected_node = self.select(self._root)

            self.expand(selected_node, expansion_fn)

            if self.get_children(selected_node):
                selected_node = self.get_children(selected_node)[0]

            score = self.simulate(selected_node, simulation_fn)

            self.backpropagate(selected_node, score)

            if (i + 1) % 10 == 0:
                self.logger.info(f"Completed {i + 1}/{iterations} iterations")

        best_path = self._get_best_path()
        best_score = best_path[-1].average_score if best_path else 0.0

        result = SearchResult(
            best_path=best_path,
            best_score=best_score,
            total_iterations=iterations,
            explored_nodes=len(self._nodes),
            execution_time=time.time() - start_time,
        )

        self.logger.info(
            f"Search completed. Best score: {best_score:.4f}, "
            f"Nodes explored: {len(self._nodes)}"
        )

        return result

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
                key=lambda child: child.average_score if child.visit_count > 0 else -float("inf"),
            )

            if best_child.visit_count == 0:
                break

            path.append(best_child)
            current_node = best_child

        return path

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
            }

        max_depth = max(node.depth for node in self._nodes.values())
        total_visits = sum(node.visit_count for node in self._nodes.values())

        return {
            "total_nodes": len(self._nodes),
            "max_depth": max_depth,
            "total_visits": total_visits,
            "root_id": self._root.id if self._root else None,
            "config": {
                "max_depth": self.max_depth,
                "max_branches": self.max_branches,
                "exploration_weight": self.exploration_weight,
                "max_iterations": self.max_iterations,
            },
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
