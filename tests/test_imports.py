"""
Test imports for the Multi-Agent Hypothesis Generator system.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_tools_import():
    """Test importing tools module."""
    print("Testing tools imports...")
    
    from src.tools import Config, Logger, Utils
    
    config = Config()
    assert config is not None
    
    logger = Logger()
    assert logger is not None
    
    test_id = Utils.generate_id("test")
    assert test_id.startswith("test_")
    
    print("  ✓ Config, Logger, Utils imported successfully")


def test_processors_import():
    """Test importing processors module."""
    print("Testing processors imports...")
    
    from src.processors import (
        LiteratureProcessor,
        LiteratureStore,
        PDFParser,
    )
    
    assert LiteratureProcessor is not None
    assert LiteratureStore is not None
    assert PDFParser is not None
    
    print("  ✓ LiteratureProcessor, LiteratureStore, PDFParser imported successfully")


def test_models_import():
    """Test importing models module."""
    print("Testing models imports...")
    
    from src.models import (
        SemanticModel,
        VectorStore,
        KnowledgeGraph,
    )
    
    assert SemanticModel is not None
    assert VectorStore is not None
    assert KnowledgeGraph is not None
    
    print("  ✓ SemanticModel, VectorStore, KnowledgeGraph imported successfully")


def test_core_import():
    """Test importing core module."""
    print("Testing core imports...")
    
    from src.core import (
        Controller,
        Hypothesis,
        HypothesisValidation,
        KnowledgeGap,
        TreeSearch,
        TreeNode,
        NodeType,
        WorkflowState,
        HypothesisStatus,
        ValidationStatus,
    )
    
    assert Controller is not None
    assert Hypothesis is not None
    assert HypothesisValidation is not None
    assert KnowledgeGap is not None
    assert TreeSearch is not None
    assert TreeNode is not None
    assert NodeType is not None
    assert WorkflowState is not None
    assert HypothesisStatus is not None
    assert ValidationStatus is not None
    
    print("  ✓ All core classes imported successfully")


def test_agents_import():
    """Test importing agents module."""
    print("Testing agents imports...")
    
    from src.agents import (
        AgentBase,
        LiteratureReaderAgent,
        KnowledgeGapDetectorAgent,
        HypothesisGeneratorAgent,
        ValidatorAgent,
        AgentStatus,
        AgentMessage,
        AgentResponse,
    )
    
    assert AgentBase is not None
    assert LiteratureReaderAgent is not None
    assert KnowledgeGapDetectorAgent is not None
    assert HypothesisGeneratorAgent is not None
    assert ValidatorAgent is not None
    assert AgentStatus is not None
    assert AgentMessage is not None
    assert AgentResponse is not None
    
    print("  ✓ All agent classes imported successfully")


def test_validators_import():
    """Test importing validators module."""
    print("Testing validators imports...")
    
    from src.validators import (
        CodeInterpreter,
        ExecutionResult,
        ExecutionStatus,
        CodeExecutor,
        SandboxExecutor,
        ResultParser,
        ValidationReport,
        ValidationOutcome,
    )
    
    assert CodeInterpreter is not None
    assert ExecutionResult is not None
    assert ExecutionStatus is not None
    assert CodeExecutor is not None
    assert SandboxExecutor is not None
    assert ResultParser is not None
    assert ValidationReport is not None
    assert ValidationOutcome is not None
    
    print("  ✓ All validator classes imported successfully")


def test_code_interpreter_basic():
    """Test basic code interpreter functionality."""
    print("Testing code interpreter functionality...")
    
    from src.validators import CodeInterpreter, ExecutionStatus
    
    interpreter = CodeInterpreter(enable_sandbox=True, timeout=10)
    
    test_code = """
import numpy as np

result = np.mean([1, 2, 3, 4, 5])
print(f"Mean: {result}")
"""
    
    execution_result = interpreter.execute(test_code)
    
    assert execution_result.status == ExecutionStatus.SUCCESS, f"Execution failed: {execution_result.error}"
    assert "Mean: 3.0" in execution_result.output
    
    print("  ✓ Code interpreter executed successfully")
    print(f"  Output: {execution_result.output.strip()}")


def test_security_check():
    """Test security check functionality."""
    print("Testing security check...")
    
    from src.validators import CodeInterpreter, ExecutionStatus
    
    interpreter = CodeInterpreter(enable_sandbox=True, timeout=10)
    
    dangerous_code = """
import os
print(os.listdir('.'))
"""
    
    result = interpreter.execute(dangerous_code)
    
    assert result.status == ExecutionStatus.SECURITY_VIOLATION, "Security check did not catch dangerous code"
    
    print("  ✓ Security check blocked dangerous code")
    print(f"  Status: {result.status.value}")


def test_result_parser():
    """Test result parser functionality."""
    print("Testing result parser...")
    
    from src.validators import ResultParser
    
    parser = ResultParser()
    
    sample_output = """
T-Test Results:
T-Statistic: 2.345
P-Value: 0.021
Significant: True

Correlation: r = 0.75
"""
    
    execution_result = {
        "success": True,
        "output": sample_output,
        "variables": {},
    }
    
    parsed = parser.parse_execution_result(
        execution_result,
        "Test hypothesis"
    )
    
    assert parsed["parsed_success"] is True
    
    extracted = parsed.get("extracted_metrics", {})
    assert "p_value" in extracted or "t_statistic" in extracted or "correlation" in extracted
    
    print("  ✓ Result parser extracted metrics successfully")
    print(f"  Extracted: {list(parsed.get('extracted_metrics', {}).keys())}")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Multi-Agent Hypothesis Generator - Import Tests")
    print("=" * 60)
    
    tests = [
        test_tools_import,
        test_processors_import,
        test_models_import,
        test_core_import,
        test_agents_import,
        test_validators_import,
        test_code_interpreter_basic,
        test_security_check,
        test_result_parser,
    ]
    
    passed = 0
    failed = 0
    failures = []
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            failures.append((test.__name__, str(e)))
            print(f"  ✗ {test.__name__} FAILED: {e}")
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Total: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failures:
        print("\nFailures:")
        for name, error in failures:
            print(f"  - {name}: {error}")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
