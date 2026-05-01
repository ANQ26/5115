"""
Multi-Agent Hypothesis Generator - Complete Workflow Example

This example demonstrates the complete integration of all enhanced components:
1. Semantic Integration: Vector store + Knowledge Graph integration
2. Progress Tracking: Real-time progress monitoring
3. Exception Handling: Robust error handling with recovery
4. Result Management: Multi-format result export
5. Multi-Agent Collaboration: LLM-driven hypothesis generation
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.tools import (
    Config,
    Logger,
    Utils,
    ProgressTracker,
    ProgressBar,
    ProgressStage,
    TaskStatus,
    ResultManager,
    HypothesisResult,
    KnowledgeGapResult,
    ResultFormat,
    ErrorHandler,
    ErrorCategory,
    with_error_handling,
)
from src.models import (
    KnowledgeGraph,
    VectorStore,
    SemanticModel,
    SemanticIntegrator,
    IntegrationType,
    NodeEmbeddingStrategy,
    HybridSearchResult,
)


class EnhancedHypothesisGenerator:
    """Enhanced hypothesis generator with full component integration."""

    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()

        self.progress_tracker = ProgressTracker()
        self.error_handler = ErrorHandler()

        self.output_dir = Path(self.config.output_directory)
        self.result_manager = ResultManager(
            output_directory=self.output_dir / "results",
            logger=self.logger,
        )

        self._initialize_components()

    def _initialize_components(self) -> None:
        """Initialize all core components."""
        self.logger.info("Initializing EnhancedHypothesisGenerator components...")

        self.knowledge_graph = KnowledgeGraph(
            storage_path=self.output_dir / "knowledge_graph",
            logger=self.logger,
        )

        self.semantic_model = SemanticModel(
            config=self.config,
            logger=self.logger,
        )

        self.vector_store = VectorStore(
            semantic_model=self.semantic_model,
            storage_path=self.output_dir / "vectors",
            logger=self.logger,
        )

        self.semantic_integrator = SemanticIntegrator(
            knowledge_graph=self.knowledge_graph,
            vector_store=self.vector_store,
            semantic_model=self.semantic_model,
            logger=self.logger,
            storage_path=self.output_dir / "semantic_index",
        )

        self.logger.info("All components initialized successfully")

    def setup_progress_callbacks(self) -> None:
        """Setup progress tracking callbacks."""

        def on_progress_update(update):
            self.logger.info(
                f"[Progress] {update.stage.value}: {update.current}/{update.total} "
                f"({update.percentage:.1f}%) - {update.message}"
            )

        self.progress_tracker.add_callback(on_progress_update)
        self.logger.info("Progress callbacks configured")

    def load_sample_knowledge_base(self) -> int:
        """Load sample knowledge base for demonstration."""
        task_id = self.progress_tracker.start_task(
            task_name="Load Knowledge Base",
            total=100,
            stage=ProgressStage.LITERATURE_LOADING,
        )

        sample_concepts = [
            ("Neural Networks", "concept", "Computational models inspired by biological neural networks"),
            ("Deep Learning", "concept", "Subset of machine learning based on deep neural networks"),
            ("Computer Vision", "field", "Field of AI focused on image understanding"),
            ("Natural Language Processing", "field", "Field of AI focused on language understanding"),
            ("Transfer Learning", "method", "Knowledge transfer between tasks"),
            ("Attention Mechanism", "technique", "Mechanism for focusing on relevant information"),
            ("Transformers", "architecture", "Neural network architecture using attention"),
            ("Convolutional Neural Networks", "architecture", "CNNs for spatial data"),
            ("Recurrent Neural Networks", "architecture", "RNNs for sequential data"),
            ("Large Language Models", "model", "Large-scale language models"),
            ("Knowledge Graphs", "representation", "Structured knowledge representation"),
            ("Reinforcement Learning", "paradigm", "Learning through trial and error"),
            ("Generative AI", "field", "AI for content generation"),
            ("Semantic Search", "technique", "Search based on meaning"),
            ("Embeddings", "representation", "Vector representations of meaning"),
        ]

        node_ids = {}
        total = len(sample_concepts)

        for i, (label, entity_type, description) in enumerate(sample_concepts):
            node = self.knowledge_graph.add_node(
                label=label,
                entity_type=entity_type,
                description=description,
            )
            node_ids[label] = node.id

            self.progress_tracker.update_task(
                task_id=task_id,
                current=i + 1,
                total=total,
                message=f"Added concept: {label}",
            )

        sample_relations = [
            ("Neural Networks", "Deep Learning", "includes"),
            ("Deep Learning", "Transformers", "includes"),
            ("Transformers", "Attention Mechanism", "uses"),
            ("Transformers", "Large Language Models", "enables"),
            ("Convolutional Neural Networks", "Computer Vision", "used_in"),
            ("Recurrent Neural Networks", "Natural Language Processing", "used_in"),
            ("Transformers", "Natural Language Processing", "used_in"),
            ("Transfer Learning", "Deep Learning", "technique_in"),
            ("Transfer Learning", "Computer Vision", "applied_in"),
            ("Transfer Learning", "Natural Language Processing", "applied_in"),
            ("Large Language Models", "Generative AI", "enables"),
            ("Semantic Search", "Embeddings", "uses"),
            ("Knowledge Graphs", "Semantic Search", "enhances"),
        ]

        for source, target, rel_type in sample_relations:
            if source in node_ids and target in node_ids:
                self.knowledge_graph.add_relation(
                    source_id=node_ids[source],
                    target_id=node_ids[target],
                    relation_type=rel_type,
                )

        self.progress_tracker.complete_task(
            task_id=task_id,
            message=f"Loaded {len(node_ids)} concepts and {len(sample_relations)} relations",
        )

        return len(node_ids)

    def build_semantic_index(self) -> int:
        """Build semantic index integrating knowledge graph."""
        task_id = self.progress_tracker.start_task(
            task_name="Build Semantic Index",
            total=100,
            stage=ProgressStage.SEMANTIC_INDEXING,
        )

        self.logger.info("Building semantic index...")

        self.progress_tracker.update_task(
            task_id=task_id,
            current=30,
            message="Creating node embeddings...",
        )

        node_count = self.semantic_integrator.build_semantic_index(
            strategy=NodeEmbeddingStrategy.LABEL_WITH_DESCRIPTION,
        )

        self.progress_tracker.update_task(
            task_id=task_id,
            current=70,
            message="Calculating community detection...",
        )

        stats = self.semantic_integrator.get_statistics()

        self.progress_tracker.complete_task(
            task_id=task_id,
            message=f"Built index with {node_count} semantic nodes",
            metadata=stats,
        )

        return node_count

    def perform_hybrid_search(self, query: str, top_k: int = 5) -> List[HybridSearchResult]:
        """Perform hybrid search combining semantic and graph-based search."""
        self.logger.info(f"Performing hybrid search for: {query}")

        results = self.semantic_integrator.hybrid_search(
            query=query,
            top_k=top_k,
            integration_type=IntegrationType.HYBRID,
            semantic_weight=0.6,
            graph_weight=0.4,
        )

        return results

    def find_cross_domain_connections(
        self,
        source_concepts: List[str],
        target_domain: Optional[str] = None,
    ) -> List[Dict]:
        """Find potential cross-domain connections."""
        task_id = self.progress_tracker.start_task(
            task_name="Cross-Domain Connection Discovery",
            total=100,
            stage=ProgressStage.GAP_DETECTION,
        )

        self.progress_tracker.update_task(
            task_id=task_id,
            current=20,
            message=f"Searching for connections from {source_concepts}",
        )

        connections = self.semantic_integrator.find_cross_domain_connections(
            source_concepts=source_concepts,
            target_domain=target_domain,
            max_path_length=3,
            top_k=5,
        )

        self.progress_tracker.update_task(
            task_id=task_id,
            current=80,
            message=f"Found {len(connections)} potential connections",
        )

        connection_dicts = [c.to_dict() for c in connections]

        self.progress_tracker.complete_task(
            task_id=task_id,
            metadata={"connections_count": len(connections)},
        )

        return connection_dicts

    @with_error_handling(
        category=ErrorCategory.HYPOTHESIS_GENERATION,
        default_return=[],
        max_retries=2,
    )
    def generate_sample_hypotheses(self, connections: List[Dict]) -> List[HypothesisResult]:
        """Generate sample hypotheses from connections."""
        task_id = self.progress_tracker.start_task(
            task_name="Generate Hypotheses",
            total=len(connections) if connections else 1,
            stage=ProgressStage.HYPOTHESIS_GENERATION,
        )

        hypotheses = []

        if not connections:
            connections = [
                {
                    "bridge_concepts": ["Transfer Learning"],
                    "source_domain": "Computer Vision",
                    "target_domain": "Natural Language Processing",
                    "semantic_similarity": 0.75,
                }
            ]

        for i, conn in enumerate(connections):
            hypothesis = HypothesisResult(
                hypothesis_id=Utils.generate_id("hyp"),
                title=f"Cross-Domain Transfer: {conn.get('source_domain', 'Unknown')} -> {conn.get('target_domain', 'Unknown')}",
                description=(
                    f"We hypothesize that techniques developed in the field of "
                    f"{conn.get('source_domain', 'source')} can be effectively "
                    f"transferred to {conn.get('target_domain', 'target')} "
                    f"via bridge concepts: {', '.join(conn.get('bridge_concepts', []))}. "
                    f"This transfer could lead to improved performance and novel insights."
                ),
                hypothesis_type="cross_disciplinary",
                novelty_score=0.85,
                feasibility_score=0.70,
                logical_consistency_score=0.90,
                overall_score=0.82,
                status="generated",
                cross_domain_connections=[conn],
                predictions=[
                    {
                        "statement": (
                            "Performance on target domain tasks will improve by at least 10% "
                            "compared to baseline methods."
                        ),
                        "testable": True,
                        "confidence": 0.75,
                    },
                    {
                        "statement": (
                            "Intermediate representations learned from source domain "
                            "will transfer effectively to target domain."
                        ),
                        "testable": True,
                        "confidence": 0.80,
                    },
                ],
                experimental_designs=[
                    {
                        "name": "Comparative Study",
                        "methodology": (
                            "A/B testing comparing transfer learning approach vs. "
                            "traditional baseline on target domain benchmark tasks."
                        ),
                        "metrics": ["accuracy", "convergence_speed", "data_efficiency"],
                        "estimated_duration": "4-8 weeks",
                    },
                ],
                metadata={
                    "generation_method": "cross_domain_connection",
                    "path_length": conn.get("path_length", 2),
                },
            )

            hypothesis.overall_score = (
                hypothesis.novelty_score * 0.4
                + hypothesis.feasibility_score * 0.3
                + hypothesis.logical_consistency_score * 0.3
            )

            hypotheses.append(hypothesis)

            self.progress_tracker.increment_task(
                task_id=task_id,
                message=f"Generated hypothesis: {hypothesis.title[:50]}...",
            )

        self.progress_tracker.complete_task(
            task_id=task_id,
            message=f"Generated {len(hypotheses)} hypotheses",
        )

        return hypotheses

    @with_error_handling(
        category=ErrorCategory.VALIDATION,
        default_return=[],
        max_retries=2,
    )
    def validate_hypotheses(self, hypotheses: List[HypothesisResult]) -> List[HypothesisResult]:
        """Validate hypotheses using code interpreter simulation."""
        task_id = self.progress_tracker.start_task(
            task_name="Validate Hypotheses",
            total=len(hypotheses),
            stage=ProgressStage.VALIDATION,
        )

        from src.validators import CodeInterpreter

        interpreter = CodeInterpreter(
            enable_sandbox=True,
            timeout=30,
        )

        for i, hypothesis in enumerate(hypotheses):
            validation_code = """
import numpy as np
from scipy import stats

np.random.seed(42)

n_samples = 100

baseline_performance = np.random.normal(0.65, 0.08, n_samples)
transfer_performance = np.random.normal(0.72, 0.07, n_samples)

t_stat, p_value = stats.ttest_ind(transfer_performance, baseline_performance)

effect_size = (np.mean(transfer_performance) - np.mean(baseline_performance))

print("=== Validation Results ===")
print(f"Baseline Mean: {np.mean(baseline_performance):.4f}")
print(f"Transfer Mean: {np.mean(transfer_performance):.4f}")
print(f"T-Statistic: {t_stat:.4f}")
print(f"P-Value: {p_value:.6f}")
print(f"Effect Size: {effect_size:.4f}")
print(f"Statistically Significant: {p_value < 0.05}")

results = {
    'baseline_mean': float(np.mean(baseline_performance)),
    'transfer_mean': float(np.mean(transfer_performance)),
    'effect_size': float(effect_size),
    't_statistic': float(t_stat),
    'p_value': float(p_value),
    'significant': bool(p_value < 0.05),
}
"""

            result = interpreter.execute(validation_code)

            validation_result = {
                "validation_type": "statistical_simulation",
                "status": "passed" if result.status.value == "success" else "failed",
                "execution_time": result.execution_time,
                "output": result.output,
                "parsed_variables": result.parsed_variables,
                "error": result.error,
            }

            hypothesis.validation_results.append(validation_result)

            if result.parsed_variables and 'results' in result.parsed_variables:
                results_data = result.parsed_variables['results']
                if results_data.get('significant'):
                    hypothesis.feasibility_score = min(1.0, hypothesis.feasibility_score + 0.1)
                if results_data.get('effect_size', 0) > 0.05:
                    hypothesis.overall_score = min(1.0, hypothesis.overall_score + 0.05)

            self.progress_tracker.increment_task(
                task_id=task_id,
                message=f"Validated hypothesis {i + 1}/{len(hypotheses)}",
            )

        self.progress_tracker.complete_task(
            task_id=task_id,
            message=f"Validated {len(hypotheses)} hypotheses",
        )

        return hypotheses

    def save_results(
        self,
        hypotheses: List[HypothesisResult],
        knowledge_gaps: Optional[List[KnowledgeGapResult]] = None,
    ) -> Dict:
        """Save results in multiple formats."""
        task_id = self.progress_tracker.start_task(
            task_name="Save Results",
            total=100,
            stage=ProgressStage.RESULT_SAVING,
        )

        self.result_manager.start_run(
            configuration={
                "llm_model": self.config.llm.model_name,
                "embedding_model": self.config.embedding.model_name,
                "timestamp": datetime.now().isoformat(),
            },
        )

        self.progress_tracker.update_task(
            task_id=task_id,
            current=20,
            message="Adding hypotheses to result manager...",
        )

        for h in hypotheses:
            self.result_manager.add_hypothesis(h)

        if knowledge_gaps:
            for g in knowledge_gaps:
                self.result_manager.add_knowledge_gap(g)

        self.progress_tracker.update_task(
            task_id=task_id,
            current=50,
            message="Saving in multiple formats...",
        )

        saved_paths = self.result_manager.save_current_run(
            formats=[
                ResultFormat.JSON,
                ResultFormat.CSV,
                ResultFormat.MARKDOWN,
            ],
        )

        self.progress_tracker.update_task(
            task_id=task_id,
            current=90,
            message="Results saved successfully",
        )

        stats = {
            "saved_paths": {k: str(v) for k, v in saved_paths.items()},
            "hypotheses_count": len(hypotheses),
            "gaps_count": len(knowledge_gaps) if knowledge_gaps else 0,
        }

        self.progress_tracker.complete_task(
            task_id=task_id,
            metadata=stats,
        )

        return stats

    def run_complete_workflow(self) -> Dict:
        """Run the complete enhanced workflow."""
        print("\n" + "=" * 70)
        print("Starting Enhanced Hypothesis Generation Workflow")
        print("=" * 70)

        self.setup_progress_callbacks()

        self.result_manager.start_run(
            configuration={
                "workflow": "complete_enhanced",
                "start_time": datetime.now().isoformat(),
            },
        )

        try:
            print("\n[Step 1] Loading knowledge base...")
            concept_count = self.load_sample_knowledge_base()
            print(f"  Loaded {concept_count} concepts")

            print("\n[Step 2] Building semantic index...")
            semantic_count = self.build_semantic_index()
            print(f"  Indexed {semantic_count} semantic nodes")

            print("\n[Step 3] Demonstrating hybrid search...")
            search_queries = [
                "How do neural networks process language",
                "transfer learning between domains",
                "attention mechanisms in transformers",
            ]

            for query in search_queries:
                results = self.perform_hybrid_search(query, top_k=3)
                print(f"\n  Query: '{query}'")
                for r in results:
                    print(
                        f"    - {r.content} "
                        f"(semantic: {r.semantic_similarity:.3f}, "
                        f"graph: {r.graph_relevance:.3f}, "
                        f"combined: {r.combined_score:.3f})"
                    )

            print("\n[Step 4] Finding cross-domain connections...")
            connections = self.find_cross_domain_connections(
                source_concepts=["Computer Vision", "Convolutional Neural Networks"],
                target_domain="Natural Language Processing",
            )

            print(f"  Found {len(connections)} potential connections:")
            for conn in connections:
                print(
                    f"    - {conn.get('source_domain')} -> {conn.get('target_domain')} "
                    f"via {conn.get('bridge_concepts')} "
                    f"(similarity: {conn.get('semantic_similarity'):.3f})"
                )

            print("\n[Step 5] Generating hypotheses...")
            hypotheses = self.generate_sample_hypotheses(connections)

            print(f"  Generated {len(hypotheses)} hypotheses:")
            for h in hypotheses:
                print(
                    f"    - {h.title} "
                    f"(overall: {h.overall_score:.2f}, "
                    f"novelty: {h.novelty_score:.2f}, "
                    f"feasibility: {h.feasibility_score:.2f})"
                )

            print("\n[Step 6] Validating hypotheses...")
            validated_hypotheses = self.validate_hypotheses(hypotheses)

            print(f"  Validation complete. Updated scores:")
            for h in validated_hypotheses:
                vr = h.validation_results[-1] if h.validation_results else None
                status = vr.get("status", "unknown") if vr else "no_validation"
                print(
                    f"    - {h.title[:40]}... "
                    f"validation: {status}, "
                    f"updated overall: {h.overall_score:.2f}"
                )

            print("\n[Step 7] Saving results...")
            save_stats = self.save_results(validated_hypotheses)

            print(f"  Results saved to:")
            for fmt, path in save_stats["saved_paths"].items():
                print(f"    - {fmt}: {path}")

            error_stats = self.error_handler.get_error_statistics()
            print(f"\n[Error Summary] {error_stats.get('total_errors', 0)} errors recorded")

            progress_summary = self.progress_tracker.get_progress_summary()
            print(f"[Task Summary] {progress_summary.get('total_tasks', 0)} tasks executed")

            summary = {
                "status": "completed",
                "concepts_loaded": concept_count,
                "semantic_nodes": semantic_count,
                "connections_found": len(connections),
                "hypotheses_generated": len(hypotheses),
                "hypotheses_validated": len(validated_hypotheses),
                "saved_results": save_stats,
                "error_statistics": error_stats,
                "progress_summary": progress_summary,
            }

            self.result_manager.end_run(
                status="completed",
                statistics=summary,
            )

            print("\n" + "=" * 70)
            print("Workflow completed successfully!")
            print("=" * 70)

            return summary

        except Exception as e:
            self.logger.error(f"Workflow failed: {e}")
            self.error_handler.record_error(e)

            self.result_manager.end_run(
                status="failed",
                statistics={"error": str(e)},
            )

            raise


def example_semantic_integration_demo():
    """Demonstrate semantic integration capabilities."""
    print("\n" + "=" * 70)
    print("Semantic Integration Demo")
    print("=" * 70)

    config = Config()
    logger = Logger()

    kg = KnowledgeGraph(logger=logger)
    semantic_model = SemanticModel(config=config, logger=logger)
    vector_store = VectorStore(semantic_model=semantic_model, logger=logger)

    integrator = SemanticIntegrator(
        knowledge_graph=kg,
        vector_store=vector_store,
        semantic_model=semantic_model,
        logger=logger,
    )

    concepts = [
        ("Machine Learning", "field", "Field of AI that enables systems to learn from data"),
        ("Deep Learning", "field", "Subset of machine learning using neural networks"),
        ("Neural Networks", "architecture", "Computational models inspired by brain"),
        ("Backpropagation", "algorithm", "Algorithm for training neural networks"),
        ("Gradient Descent", "algorithm", "Optimization algorithm"),
    ]

    node_ids = {}
    for label, et, desc in concepts:
        node = kg.add_node(label=label, entity_type=et, description=desc)
        node_ids[label] = node.id

    relations = [
        ("Machine Learning", "Deep Learning", "includes"),
        ("Deep Learning", "Neural Networks", "uses"),
        ("Neural Networks", "Backpropagation", "trained_by"),
        ("Backpropagation", "Gradient Descent", "uses"),
    ]

    for s, t, rt in relations:
        if s in node_ids and t in node_ids:
            kg.add_relation(node_ids[s], node_ids[t], rt)

    print(f"\nBuilding semantic index...")
    count = integrator.build_semantic_index(
        strategy=NodeEmbeddingStrategy.LABEL_WITH_DESCRIPTION
    )
    print(f"Indexed {count} nodes")

    stats = integrator.get_statistics()
    print(f"\nSemantic Index Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\nHybrid Search Examples:")
    queries = [
        "neural network training algorithms",
        "optimization in machine learning",
    ]

    for query in queries:
        print(f"\n  Query: '{query}'")
        results = integrator.hybrid_search(
            query=query,
            top_k=3,
            integration_type=IntegrationType.HYBRID,
        )
        for r in results:
            print(
                f"    - {r.content} "
                f"(combined: {r.combined_score:.3f})"
            )

    return integrator.find_cross_domain_connections(
        source_concepts=["Machine Learning"],
        max_path_length=2,
    )


def example_progress_tracking_demo():
    """Demonstrate progress tracking capabilities."""
    print("\n" + "=" * 70)
    print("Progress Tracking Demo")
    print("=" * 70)

    tracker = ProgressTracker()

    my_callback_called = []

    def my_callback(update):
        my_callback_called.append(update)
        print(
            f"  [Callback] {update.stage.value}: "
            f"{update.current}/{update.total} ({update.percentage:.1f}%)"
        )

    tracker.add_callback(my_callback)

    print("\nStarting task...")
    task_id = tracker.start_task(
        task_name="Example Processing Task",
        total=100,
        stage=ProgressStage.LITERATURE_LOADING,
    )

    import time

    for i in range(0, 101, 20):
        time.sleep(0.1)
        tracker.update_task(
            task_id=task_id,
            current=i,
            message=f"Processing step {i}%",
        )

    tracker.complete_task(
        task_id=task_id,
        message="Task completed successfully",
        metadata={"items_processed": 42},
    )

    task = tracker.get_task(task_id)
    if task:
        print(f"\nTask Summary:")
        print(f"  Name: {task.name}")
        print(f"  Status: {task.status.value}")
        print(f"  Progress: {task.percentage:.1f}%")
        if task.elapsed_time:
            print(f"  Elapsed: {task.elapsed_time.total_seconds():.2f}s")
        print(f"  Updates: {len(task.updates)}")

    summary = tracker.get_progress_summary()
    print(f"\nProgress Summary:")
    print(f"  Total tasks: {summary['total_tasks']}")
    print(f"  Status counts: {summary['status_counts']}")

    print("\nProgressBar Demo:")
    with ProgressBar(total=50, description="Processing: ") as pb:
        for i in range(50):
            time.sleep(0.02)
            pb.increment()


def example_result_manager_demo():
    """Demonstrate result management capabilities."""
    print("\n" + "=" * 70)
    print("Result Manager Demo")
    print("=" * 70)

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        result_manager = ResultManager(output_directory=tmpdir)

        print("\nStarting a run...")
        run_id = result_manager.start_run(
            configuration={
                "model": "gpt-4",
                "experiment": "demo",
            },
        )
        print(f"  Run ID: {run_id}")

        print("\nAdding hypotheses...")
        for i in range(3):
            hypothesis = HypothesisResult(
                hypothesis_id=Utils.generate_id("hyp"),
                title=f"Demo Hypothesis {i + 1}",
                description=f"This is a test hypothesis number {i + 1}",
                hypothesis_type="conceptual",
                novelty_score=0.7 + i * 0.1,
                feasibility_score=0.8 - i * 0.05,
                overall_score=0.75,
            )
            result_manager.add_hypothesis(hypothesis)
            print(f"  Added: {hypothesis.title}")

        print("\nAdding knowledge gaps...")
        for i in range(2):
            gap = KnowledgeGapResult(
                gap_id=Utils.generate_id("gap"),
                description=f"Test knowledge gap {i + 1}",
                gap_type="disconnected_components",
                confidence=0.6 + i * 0.1,
            )
            result_manager.add_knowledge_gap(gap)
            print(f"  Added gap: {gap.description[:40]}...")

        print("\nSetting statistics...")
        result_manager.set_statistic("processing_time", 123.45)
        result_manager.set_statistic("literature_count", 10)

        print("\nSaving results in multiple formats...")
        saved_paths = result_manager.save_current_run(
            formats=[
                ResultFormat.JSON,
                ResultFormat.CSV,
                ResultFormat.MARKDOWN,
            ],
        )

        print(f"  Saved to:")
        for fmt, path in saved_paths.items():
            print(f"    - {fmt}: {path}")

        current_run = result_manager.get_current_run()
        if current_run:
            print(f"\nRun Summary:")
            print(f"  Status: {current_run.status.value}")
            print(f"  Hypotheses: {len(current_run.hypotheses)}")
            print(f"  Gaps: {len(current_run.knowledge_gaps)}")
            if current_run.execution_time_seconds:
                print(f"  Execution time: {current_run.execution_time_seconds:.2f}s")

        print("\nListing all runs...")
        runs = result_manager.list_runs()
        print(f"  Found {len(runs)} runs")

        return saved_paths


def example_exception_handling_demo():
    """Demonstrate exception handling capabilities."""
    print("\n" + "=" * 70)
    print("Exception Handling Demo")
    print("=" * 70)

    handler = ErrorHandler()

    print("\n1. Using decorator example...")

    @with_error_handling(
        category=ErrorCategory.LLM_CALL,
        default_return="default_value",
        max_retries=2,
    )
    def flaky_function(should_fail=True):
        if should_fail:
            raise ValueError("Simulated LLM API failure")
        return "success"

    result = flaky_function(should_fail=True)
    print(f"  Result after error: {result}")

    print("\n2. Recording errors...")
    try:
        raise ValueError("Test error for recording")
    except Exception as e:
        record = handler.record_error(
            e,
            category=ErrorCategory.VALIDATION,
        )
        print(f"  Recorded error: {record.message}")
        print(f"  Error ID: {record.error_id}")
        print(f"  Category: {record.category.value}")

    print("\n3. Error statistics...")
    stats = handler.get_error_statistics()
    print(f"  Total errors: {stats['total_errors']}")
    print(f"  By category: {stats['by_category']}")

    print("\n4. Recent errors...")
    recent = handler.get_recent_errors(limit=5)
    for err in recent:
        print(f"  - {err.exception_type}: {err.message[:50]}...")

    return stats


def main():
    """Run all enhanced examples."""
    print("\n" + "#" * 70)
    print("# Enhanced Multi-Agent Hypothesis Generator - Complete Demo")
    print("#" * 70)

    print("\n" + "-" * 70)
    print("Component 1: Semantic Integration (Vector + Knowledge Graph)")
    print("-" * 70)
    example_semantic_integration_demo()

    print("\n" + "-" * 70)
    print("Component 2: Progress Tracking")
    print("-" * 70)
    example_progress_tracking_demo()

    print("\n" + "-" * 70)
    print("Component 3: Result Management")
    print("-" * 70)
    example_result_manager_demo()

    print("\n" + "-" * 70)
    print("Component 4: Exception Handling")
    print("-" * 70)
    example_exception_handling_demo()

    print("\n" + "-" * 70)
    print("Complete Workflow")
    print("-" * 70)

    generator = EnhancedHypothesisGenerator()
    summary = generator.run_complete_workflow()

    print("\n" + "#" * 70)
    print("# Final Workflow Summary")
    print("#" * 70)
    print(f"\nStatus: {summary.get('status', 'unknown')}")
    print(f"Concepts Loaded: {summary.get('concepts_loaded', 0)}")
    print(f"Semantic Nodes: {summary.get('semantic_nodes', 0)}")
    print(f"Connections Found: {summary.get('connections_found', 0)}")
    print(f"Hypotheses Generated: {summary.get('hypotheses_generated', 0)}")

    saved = summary.get('saved_results', {})
    if saved.get('saved_paths'):
        print(f"\nResults saved to:")
        for fmt, path in saved['saved_paths'].items():
            print(f"  - {fmt}: {path}")

    print("\n" + "#" * 70)
    print("# All demos completed successfully!")
    print("#" * 70)


if __name__ == "__main__":
    main()
