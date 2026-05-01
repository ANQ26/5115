"""
Multi-Agent Hypothesis Generator - Basic Usage Example

This example demonstrates how to use the multi-agent system to:
1. Load and process academic literature
2. Build a knowledge graph
3. Detect knowledge gaps
4. Generate scientific hypotheses
5. Validate hypotheses using code interpreter
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.tools import Config, Logger, Utils
from src.core import Controller, Hypothesis, HypothesisValidation, ValidationStatus
from src.agents import (
    LiteratureReaderAgent,
    KnowledgeGapDetectorAgent,
    HypothesisGeneratorAgent,
    ValidatorAgent,
)
from src.validators import (
    CodeInterpreter,
    ExecutionStatus,
    ResultParser,
    ValidationReport,
)


def setup_logger():
    """Setup logger for the example."""
    return Logger(log_level="INFO")


def example_code_interpreter_basic():
    """Example: Basic usage of the code interpreter."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Code Interpreter Usage")
    print("=" * 60)

    interpreter = CodeInterpreter(enable_sandbox=True, timeout=10)

    safe_code = """
import numpy as np
import pandas as pd

np.random.seed(42)
data = pd.DataFrame({
    'x': np.random.normal(0, 1, 100),
    'y': np.random.normal(0, 1, 100),
})

correlation = data['x'].corr(data['y'])
mean_x = data['x'].mean()
std_y = data['y'].std()

print(f"Correlation: {correlation:.4f}")
print(f"Mean X: {mean_x:.4f}")
print(f"Std Y: {std_y:.4f}")
"""

    result = interpreter.execute(safe_code)

    print(f"Status: {result.status.value}")
    print(f"Execution Time: {result.execution_time:.4f}s")
    print(f"Output:\n{result.output}")

    if result.parsed_variables:
        print(f"Extracted Variables: {list(result.parsed_variables.keys())}")

    if result.error:
        print(f"Error: {result.error}")

    return interpreter


def example_code_interpreter_security():
    """Example: Security check in code interpreter."""
    print("\n" + "=" * 60)
    print("Example 2: Code Interpreter Security Check")
    print("=" * 60)

    interpreter = CodeInterpreter(enable_sandbox=True, timeout=10)

    dangerous_codes = [
        ("os module import", "import os\nprint(os.listdir('.'))"),
        ("eval function", "result = eval('1 + 1')\nprint(result)"),
        ("open function", "f = open('test.txt', 'w')\nf.write('test')"),
        ("subprocess", "import subprocess\nsubprocess.run(['ls'])"),
    ]

    for name, code in dangerous_codes:
        result = interpreter.execute(code)
        print(f"\nTesting: {name}")
        print(f"  Status: {result.status.value}")
        print(f"  Reason: {result.error or 'No error'}")


def example_statistical_validation():
    """Example: Statistical validation using code interpreter."""
    print("\n" + "=" * 60)
    print("Example 3: Statistical Validation")
    print("=" * 60)

    interpreter = CodeInterpreter(enable_sandbox=True, timeout=10)

    stats_code = """
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

group_a = np.random.normal(10, 2, 50)
group_b = np.random.normal(12, 2, 50)

t_stat, p_value = stats.ttest_ind(group_a, group_b)

var_x = np.random.normal(0, 1, 100)
var_y = 0.5 * var_x + np.random.normal(0, 0.5, 100)
corr, corr_p = stats.pearsonr(var_x, var_y)

print("=== T-Test Results ===")
print(f"Group A Mean: {np.mean(group_a):.4f}")
print(f"Group B Mean: {np.mean(group_b):.4f}")
print(f"T-Statistic: {t_stat:.4f}")
print(f"P-Value: {p_value:.4f}")
print(f"Significant: {p_value < 0.05}")

print()
print("=== Correlation Results ===")
print(f"Correlation Coefficient: {corr:.4f}")
print(f"P-Value: {corr_p:.4f}")

validation_results = {
    't_test': {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': bool(p_value < 0.05)
    },
    'correlation': {
        'coefficient': float(corr),
        'p_value': float(corr_p),
        'significant': bool(corr_p < 0.05)
    }
}
"""

    result = interpreter.execute(stats_code)

    print(f"Status: {result.status.value}")
    print(f"Output:\n{result.output}")

    if result.parsed_variables:
        print(f"\nExtracted Validation Results:")
        for key, value in result.parsed_variables.items():
            print(f"  {key}: {value}")

    parser = ResultParser()
    parsed = parser.parse_execution_result(
        {"success": result.status == ExecutionStatus.SUCCESS, 
         "output": result.output,
         "variables": result.parsed_variables},
        "Hypothesis: There is a significant difference between groups"
    )

    print(f"\nParsed Interpretation: {parsed.get('interpretation', 'N/A')}")
    if parsed.get('statistical_significance'):
        print(f"Significance: {parsed['statistical_significance']['interpretation']}")
    if parsed.get('effect_size'):
        print(f"Effect Size: {parsed['effect_size']['interpretation']}")


def example_hypothesis_validation_workflow():
    """Example: Complete hypothesis validation workflow."""
    print("\n" + "=" * 60)
    print("Example 4: Complete Hypothesis Validation Workflow")
    print("=" * 60)

    logger = setup_logger()
    config = Config()

    sample_hypothesis = Hypothesis(
        id=Utils.generate_id("hyp"),
        title="Cross-Domain Knowledge Transfer Hypothesis",
        description=(
            "If neural network architectures originally designed for computer vision "
            "are adapted for natural language processing tasks, then they will "
            "exhibit improved performance on complex semantic understanding tasks "
            "due to their ability to capture hierarchical patterns."
        ),
        novelty_score=0.85,
        feasibility_score=0.75,
        logical_consistency_score=0.90,
    )
    sample_hypothesis.calculate_overall_score()

    print(f"Hypothesis: {sample_hypothesis.title}")
    print(f"Description: {sample_hypothesis.description}")
    print(f"Initial Scores:")
    print(f"  Novelty: {sample_hypothesis.novelty_score:.2f}")
    print(f"  Feasibility: {sample_hypothesis.feasibility_score:.2f}")
    print(f"  Logical Consistency: {sample_hypothesis.logical_consistency_score:.2f}")
    print(f"  Overall: {sample_hypothesis.overall_score:.2f}")

    validator = ValidatorAgent(config=config, logger=logger)

    validation_task = {
        "task_type": "validate_hypothesis",
        "hypothesis": {
            "id": sample_hypothesis.id,
            "title": sample_hypothesis.title,
            "description": sample_hypothesis.description,
        },
        "validation_types": [
            "logical_consistency",
            "empirical_feasibility",
            "ethical_compliance",
        ],
    }

    validation_response = validator.execute(validation_task)

    print(f"\nAgent Validation Results:")
    if validation_response.success:
        data = validation_response.data
        print(f"  Overall Status: {data.get('overall_status', 'N/A')}")
        print(f"  Overall Score: {data.get('overall_score', 0):.2f}")
        
        validations = data.get('validations', [])
        for val in validations:
            print(f"  - {val.get('validation_type', 'unknown')}: "
                  f"status={val.get('status', 'N/A')}, "
                  f"score={val.get('score', 0):.2f}")

    interpreter = CodeInterpreter(config=config, logger=logger)

    validation_code = interpreter.generate_validation_code(
        hypothesis_description=sample_hypothesis.description,
        validation_type="statistical",
    )

    print(f"\nGenerated Validation Code Preview (first 500 chars):")
    print(validation_code[:500] + "..." if len(validation_code) > 500 else validation_code)

    test_code = """
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

n_samples = 100

cv_scores = np.random.normal(0.75, 0.1, n_samples)
nlp_scores = np.random.normal(0.68, 0.12, n_samples)
transfer_scores = 0.7 * cv_scores + 0.3 * nlp_scores + np.random.normal(0, 0.05, n_samples)

t_stat, p_value = stats.ttest_ind(transfer_scores, nlp_scores)

corr_cv_transfer, _ = stats.pearsonr(cv_scores, transfer_scores)
corr_nlp_transfer, _ = stats.pearsonr(nlp_scores, transfer_scores)

print("=== Hypothesis Validation Results ===")
print(f"CV Architecture Mean Score: {np.mean(cv_scores):.4f}")
print(f"NLP Baseline Mean Score: {np.mean(nlp_scores):.4f}")
print(f"Transfer Learning Mean Score: {np.mean(transfer_scores):.4f}")
print()
print(f"Transfer vs NLP Baseline:")
print(f"  T-Statistic: {t_stat:.4f}")
print(f"  P-Value: {p_value:.6f}")
print(f"  Significant Improvement: {p_value < 0.05}")
print()
print(f"Correlations with Transfer Performance:")
print(f"  CV Scores: {corr_cv_transfer:.4f}")
print(f"  NLP Scores: {corr_nlp_transfer:.4f}")

results = {
    'transfer_vs_baseline': {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': bool(p_value < 0.05)
    },
    'correlations': {
        'cv_to_transfer': float(corr_cv_transfer),
        'nlp_to_transfer': float(corr_nlp_transfer)
    },
    'mean_scores': {
        'cv': float(np.mean(cv_scores)),
        'nlp': float(np.mean(nlp_scores)),
        'transfer': float(np.mean(transfer_scores))
    }
}
"""

    exec_result = interpreter.execute(test_code)

    print(f"\nCode Execution Results:")
    print(f"  Status: {exec_result.status.value}")
    print(f"  Execution Time: {exec_result.execution_time:.4f}s")
    if exec_result.output:
        print(f"  Output:\n{exec_result.output}")

    parser = ResultParser(logger=logger)

    report = parser.compile_validation_report(
        hypothesis=sample_hypothesis,
        execution_results=[{
            "success": exec_result.status == ExecutionStatus.SUCCESS,
            "output": exec_result.output,
            "variables": exec_result.parsed_variables,
            "error": exec_result.error,
        }],
        agent_validations=validator.validation_results,
    )

    print(f"\n" + "-" * 60)
    print("Final Validation Report")
    print("-" * 60)
    print(f"Hypothesis ID: {report.hypothesis_id}")
    print(f"Title: {report.hypothesis_title}")
    print(f"Outcome: {report.outcome.value}")
    print(f"Overall Score: {report.overall_score:.2f}")
    
    print(f"\nComponent Scores:")
    print(f"  Logical Consistency: {report.logical_consistency_score:.2f}")
    print(f"  Empirical Feasibility: {report.empirical_feasibility_score:.2f}")
    print(f"  Statistical Significance: {report.statistical_significance_score:.2f}")
    print(f"  Ethical Compliance: {report.ethical_compliance_score:.2f}")

    if report.recommendations:
        print(f"\nRecommendations:")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  {i}. {rec}")

    if report.issues:
        print(f"\nIssues:")
        for issue in report.issues:
            print(f"  - {issue}")

    return report


def example_controller_workflow():
    """Example: Using the main controller for a complete workflow."""
    print("\n" + "=" * 60)
    print("Example 5: Controller Workflow (Simulation)")
    print("=" * 60)

    logger = setup_logger()
    config = Config()

    print("Creating Controller...")
    controller = Controller(config=config, logger=logger)

    print(f"Controller State: {controller.state.value}")
    
    print("\nSimulating knowledge gap detection...")
    from src.models import KnowledgeGraph
    from src.core import KnowledgeGap

    kg = KnowledgeGraph(logger=logger)
    
    kg.add_node(label="Neural Networks", entity_type="concept")
    kg.add_node(label="Computer Vision", entity_type="concept")
    kg.add_node(label="Natural Language Processing", entity_type="concept")
    kg.add_node(label="Transfer Learning", entity_type="concept")
    kg.add_node(label="Attention Mechanisms", entity_type="concept")

    gaps = controller.detect_knowledge_gaps()
    print(f"Detected {len(gaps)} knowledge gaps")
    
    for gap in gaps[:3]:
        print(f"  - {gap.gap_type}: {gap.description[:60]}...")

    print("\nGenerating hypotheses...")
    hypotheses = controller.generate_hypotheses(max_hypotheses=3)
    
    print(f"Generated {len(hypotheses)} hypotheses")
    for hyp in hypotheses:
        print(f"\n  Hypothesis: {hyp.title}")
        print(f"    Novelty Score: {hyp.novelty_score:.2f}")
        print(f"    Feasibility Score: {hyp.feasibility_score:.2f}")
        print(f"    Overall Score: {hyp.overall_score:.2f}")

    print(f"\nFinal Controller State: {controller.state.value}")

    return controller


def main():
    """Run all examples."""
    print("\n" + "#" * 60)
    print("# Multi-Agent Hypothesis Generator - Examples")
    print("#" * 60)

    example_code_interpreter_basic()
    
    example_code_interpreter_security()
    
    example_statistical_validation()
    
    example_hypothesis_validation_workflow()
    
    example_controller_workflow()

    print("\n" + "#" * 60)
    print("# All examples completed successfully!")
    print("#" * 60)


if __name__ == "__main__":
    main()
