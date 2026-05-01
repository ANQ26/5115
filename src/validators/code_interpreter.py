import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..tools import Config, Logger, Utils


class ExecutionStatus(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SECURITY_VIOLATION = "security_violation"
    PENDING = "pending"


@dataclass
class ExecutionResult:
    status: ExecutionStatus = ExecutionStatus.PENDING
    output: str = ""
    error: Optional[str] = None
    execution_time: float = 0.0
    code: Optional[str] = None
    parsed_variables: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "output": self.output,
            "error": self.error,
            "execution_time": self.execution_time,
            "code_preview": self.code[:500] if self.code else None,
            "parsed_variables": self._safe_serialize(self.parsed_variables),
            "warnings": self.warnings,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    def _safe_serialize(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self._safe_serialize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._safe_serialize(item) for item in obj]
        elif hasattr(obj, "__dict__"):
            try:
                import json
                json.dumps(obj)
                return obj
            except (TypeError, ValueError):
                return str(obj)
        else:
            try:
                import json
                json.dumps(obj)
                return obj
            except (TypeError, ValueError):
                return str(obj)


class CodeInterpreter:
    DANGEROUS_MODULES = [
        "os",
        "sys",
        "subprocess",
        "shutil",
        "io",
        "builtins",
        "importlib",
        "pickle",
        "shelve",
        "marshal",
        "dbm",
        "sqlite3",
        "socket",
        "http",
        "urllib",
        "requests",
        "ftplib",
        "telnetlib",
        "poplib",
        "imaplib",
        "nntplib",
        "smtplib",
        "xmlrpc",
        "ctypes",
        "cffi",
        "winreg",
        "msvcrt",
        "posix",
        "pwd",
        "grp",
        "spwd",
        "crypt",
        "termios",
        "tty",
        "pty",
        "fcntl",
        "pipes",
        "resource",
        "nis",
        "syslog",
    ]

    DANGEROUS_FUNCTIONS = [
        "exec",
        "eval",
        "compile",
        "open",
        "file",
        "input",
        "raw_input",
        "__import__",
        "reload",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "license",
        "credits",
    ]

    ALLOWED_MODULES = [
        "numpy",
        "np",
        "pandas",
        "pd",
        "scipy",
        "stats",
        "sklearn",
        "matplotlib",
        "plt",
        "seaborn",
        "sns",
        "math",
        "random",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "operator",
        "datetime",
        "time",
        "json",
        "typing",
        "dataclasses",
        "enum",
        "copy",
        "string",
        "re",
        "hashlib",
        "base64",
        "zlib",
        "bisect",
        "heapq",
        "array",
        "struct",
        "weakref",
    ]

    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        enable_sandbox: bool = True,
        timeout: int = 60,
        max_memory_mb: int = 512,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()
        self.enable_sandbox = enable_sandbox
        self.timeout = timeout
        self.max_memory_mb = max_memory_mb

        self._execution_history: List[ExecutionResult] = []
        self._stored_variables: Dict[str, Any] = {}

        validation_config = getattr(self.config, "validation", None)
        if validation_config:
            self.timeout = getattr(validation_config, "code_execution_timeout", timeout)
            self.enable_sandbox = getattr(validation_config, "enable_sandbox", enable_sandbox)

        self.logger.info(
            f"CodeInterpreter initialized (sandbox={enable_sandbox}, timeout={timeout}s)"
        )

    def execute(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        if not code or not code.strip():
            return ExecutionResult(
                status=ExecutionStatus.FAILED,
                error="No code provided for execution",
            )

        timeout = timeout or self.timeout
        start_time = time.time()

        self.logger.info(f"Executing code (length: {len(code)} chars, timeout: {timeout}s)")

        if self.enable_sandbox:
            security_check = self._security_check(code)
            if not security_check["safe"]:
                result = ExecutionResult(
                    status=ExecutionStatus.SECURITY_VIOLATION,
                    error=security_check["reason"],
                    code=code,
                    warnings=security_check.get("warnings", []),
                )
                self._execution_history.append(result)
                return result

        try:
            execution_result = self._execute_in_sandbox(
                code=code,
                context=context or {},
                timeout=timeout,
            )
            execution_result.code = code
            execution_result.execution_time = time.time() - start_time

            if execution_result.status == ExecutionStatus.SUCCESS:
                self._extract_result_variables(execution_result)

            self._execution_history.append(execution_result)

            self.logger.info(
                f"Code execution completed: {execution_result.status.value}, "
                f"time: {execution_result.execution_time:.2f}s"
            )

            return execution_result

        except Exception as e:
            result = ExecutionResult(
                status=ExecutionStatus.FAILED,
                error=str(e),
                code=code,
                execution_time=time.time() - start_time,
            )
            self._execution_history.append(result)
            return result

    def _security_check(self, code: str) -> Dict[str, Any]:
        result = {"safe": True, "reason": None, "warnings": []}

        for func in self.DANGEROUS_FUNCTIONS:
            pattern = rf"\b{func}\s*\("
            if re.search(pattern, code):
                result["safe"] = False
                result["reason"] = f"Security violation: Dangerous function '{func}()' detected"
                return result

        import_patterns = [
            r"import\s+(\w+)",
            r"from\s+(\w+)",
        ]

        found_modules = set()
        for pattern in import_patterns:
            matches = re.findall(pattern, code)
            found_modules.update(matches)

        for module in found_modules:
            if module in self.DANGEROUS_MODULES:
                result["safe"] = False
                result["reason"] = f"Security violation: Dangerous module '{module}' is not allowed"
                return result

        file_patterns = [
            r"open\s*\(",
            r"\.write\s*\(",
            r"\.read\s*\(",
            r"file\s*=",
        ]
        for pattern in file_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                result["warnings"].append(f"Potential file operation detected: {pattern}")

        eval_like_patterns = [
            r"exec\s*\(",
            r"eval\s*\(",
            r"compile\s*\(",
        ]
        for pattern in eval_like_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                result["safe"] = False
                result["reason"] = f"Security violation: Dangerous execution function detected"
                return result

        return result

    def _execute_in_sandbox(
        self,
        code: str,
        context: Dict[str, Any],
        timeout: int,
    ) -> ExecutionResult:
        import io
        import sys
        import traceback

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        old_stdout = sys.stdout
        old_stderr = sys.stderr

        safe_globals = {
            "__builtins__": self._build_safe_builtins(),
        }

        for key, value in context.items():
            safe_globals[key] = value

        for key, value in self._stored_variables.items():
            if key not in safe_globals:
                safe_globals[key] = value

        try:
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture

            import threading

            result_container = {"exception": None}

            def _run_code():
                try:
                    exec(code, safe_globals)
                except Exception as e:
                    result_container["exception"] = e

            thread = threading.Thread(target=_run_code)
            thread.daemon = True
            thread.start()
            thread.join(timeout=timeout)

            if thread.is_alive():
                return ExecutionResult(
                    status=ExecutionStatus.TIMEOUT,
                    error=f"Execution timed out after {timeout} seconds",
                    output=stdout_capture.getvalue(),
                )

            if result_container["exception"]:
                exc = result_container["exception"]
                tb_str = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
                return ExecutionResult(
                    status=ExecutionStatus.FAILED,
                    error=str(exc),
                    output=stdout_capture.getvalue(),
                    warnings=[tb_str],
                )

            output = stdout_capture.getvalue()
            parsed_vars = {}

            for key, value in safe_globals.items():
                if not key.startswith("__") and key not in context:
                    try:
                        import json
                        json.dumps(value)
                        parsed_vars[key] = value
                    except (TypeError, ValueError):
                        parsed_vars[key] = str(value)

            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                output=output,
                parsed_variables=parsed_vars,
            )

        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

    def _build_safe_builtins(self) -> Dict[str, Any]:
        import builtins

        safe_builtins = {}

        safe_funcs = [
            "abs", "all", "any", "ascii", "bin", "bool", "bytearray",
            "bytes", "callable", "chr", "classmethod", "complex", "delattr",
            "dict", "dir", "divmod", "enumerate", "filter", "float", "format",
            "frozenset", "getattr", "hasattr", "hash", "hex", "int", "isinstance",
            "issubclass", "iter", "len", "list", "locals", "map", "max", "memoryview",
            "min", "next", "object", "oct", "ord", "pow", "property", "range",
            "repr", "reversed", "round", "set", "setattr", "slice", "sorted",
            "staticmethod", "str", "sum", "super", "tuple", "type", "vars",
            "zip",
        ]

        for name in safe_funcs:
            if hasattr(builtins, name):
                safe_builtins[name] = getattr(builtins, name)

        safe_builtins["__import__"] = self._safe_import

        safe_exceptions = [
            "ArithmeticError", "AssertionError", "AttributeError", "BaseException",
            "BlockingIOError", "BrokenPipeError", "BufferError", "BytesWarning",
            "ChildProcessError", "ConnectionAbortedError", "ConnectionError",
            "ConnectionRefusedError", "ConnectionResetError", "DeprecationWarning",
            "EOFError", "Ellipsis", "EnvironmentError", "Exception", "FileExistsError",
            "FileNotFoundError", "FloatingPointError", "FutureWarning", "GeneratorExit",
            "IOError", "ImportError", "ImportWarning", "IndentationError", "IndexError",
            "InterruptedError", "IsADirectoryError", "KeyError", "KeyboardInterrupt",
            "LookupError", "MemoryError", "ModuleNotFoundError", "NameError",
            "NotADirectoryError", "NotImplemented", "NotImplementedError", "OSError",
            "OverflowError", "PendingDeprecationWarning", "PermissionError",
            "ProcessLookupError", "RecursionError", "ReferenceError", "ResourceWarning",
            "RuntimeError", "RuntimeWarning", "StopAsyncIteration", "StopIteration",
            "SyntaxError", "SyntaxWarning", "SystemError", "SystemExit", "TabError",
            "TimeoutError", "TypeError", "UnboundLocalError", "UnicodeDecodeError",
            "UnicodeEncodeError", "UnicodeError", "UnicodeTranslateError",
            "UnicodeWarning", "UserWarning", "ValueError", "Warning",
            "ZeroDivisionError",
        ]

        for name in safe_exceptions:
            if hasattr(builtins, name):
                safe_builtins[name] = getattr(builtins, name)

        return safe_builtins

    def _safe_import(self, name: str, *args, **kwargs):
        if name.split(".")[0] in self.ALLOWED_MODULES:
            return __import__(name, *args, **kwargs)
        raise ImportError(f"Import of module '{name}' is not allowed in sandbox mode")

    def _extract_result_variables(self, result: ExecutionResult) -> None:
        if not result.parsed_variables:
            return

        for key, value in result.parsed_variables.items():
            if not key.startswith("_"):
                self._stored_variables[key] = value

    def generate_validation_code(
        self,
        hypothesis_description: str,
        validation_type: str = "general",
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        from ..agents import ValidatorAgent

        validator = ValidatorAgent(config=self.config, logger=self.logger)

        result = validator.execute({
            "task_type": "generate_validation_code",
            "hypothesis": {"description": hypothesis_description},
            "validation_type": validation_type,
            "context": context or {},
        })

        if result.success and "code" in result.data:
            return result.data["code"]

        return self._generate_template_code(validation_type, hypothesis_description)

    def _generate_template_code(
        self,
        validation_type: str,
        hypothesis_description: str,
    ) -> str:
        templates = {
            "general": f'''"""
Validation Code for Hypothesis: {hypothesis_description[:100]}...
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple


def validate_hypothesis(
    hypothesis: str,
    data: pd.DataFrame,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Validate the given hypothesis using statistical methods.
    
    Args:
        hypothesis: The hypothesis statement to validate
        data: The dataset to use for validation
        alpha: Significance level
    
    Returns:
        Validation results dictionary
    """
    
    results = {{
        "hypothesis": hypothesis,
        "validated": False,
        "p_value": None,
        "test_statistic": None,
        "confidence": 0.0,
        "recommendations": [],
        "summary": ""
    }}
    
    print(f"Validating hypothesis: {{hypothesis}}")
    print(f"Dataset shape: {{data.shape}}")
    
    try:
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) >= 2:
            from scipy import stats
            
            col1, col2 = numeric_cols[0], numeric_cols[1]
            
            corr, p_value = stats.pearsonr(data[col1].dropna(), data[col2].dropna())
            
            results["test_statistic"] = float(corr)
            results["p_value"] = float(p_value)
            results["correlation"] = float(corr)
            
            if p_value < alpha:
                results["validated"] = True
                results["confidence"] = 1 - alpha
                results["summary"] = f"Significant correlation found (r={{corr:.3f}}, p={{p_value:.4f}})"
            else:
                results["summary"] = f"No significant correlation found (r={{corr:.3f}}, p={{p_value:.4f}})"
        
        descriptive = data.describe()
        results["descriptive_stats"] = descriptive.to_dict()
        
    except Exception as e:
        results["error"] = str(e)
        results["recommendations"].append("Check data format and ensure numeric columns exist")
    
    return results


if __name__ == "__main__":
    np.random.seed(42)
    
    sample_data = pd.DataFrame({{
        "variable_a": np.random.normal(0, 1, 100),
        "variable_b": np.random.normal(0.5, 1, 100),
        "variable_c": np.random.normal(0, 2, 100),
    }})
    
    result = validate_hypothesis(
        "{hypothesis_description}",
        sample_data
    )
    
    print("\\nValidation Results:")
    for key, value in result.items():
        print(f"  {{key}}: {{value}}")
''',
            "statistical": f'''"""
Statistical Validation for Hypothesis: {hypothesis_description[:100]}...
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class StatisticalResult:
    test_name: str
    statistic: float
    p_value: float
    degrees_of_freedom: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    conclusion: str


def perform_t_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> StatisticalResult:
    """
    Perform independent samples t-test.
    """
    t_stat, p_value = stats.ttest_ind(
        group1, group2,
        alternative=alternative,
        equal_var=False,
        nan_policy="omit"
    )
    
    mean_diff = np.mean(group1) - np.mean(group2)
    se = np.sqrt(np.var(group1, ddof=1)/len(group1) + np.var(group2, ddof=1)/len(group2))
    
    ci_low = mean_diff - stats.t.ppf(1 - alpha/2, min(len(group1), len(group2)) - 1) * se
    ci_high = mean_diff + stats.t.ppf(1 - alpha/2, min(len(group1), len(group2)) - 1) * se
    
    if p_value < alpha:
        conclusion = f"Reject null hypothesis (p={{p_value:.4f}} < {{alpha}})"
    else:
        conclusion = f"Fail to reject null hypothesis (p={{p_value:.4f}} >= {{alpha}})"
    
    return StatisticalResult(
        test_name="Independent t-test",
        statistic=float(t_stat),
        p_value=float(p_value),
        degrees_of_freedom=float(len(group1) + len(group2) - 2),
        confidence_interval=(float(ci_low), float(ci_high)),
        conclusion=conclusion
    )


def perform_correlation_analysis(
    var1: np.ndarray,
    var2: np.ndarray,
    method: str = "pearson",
    alpha: float = 0.05
) -> StatisticalResult:
    """
    Perform correlation analysis.
    """
    var1_clean = var1[~np.isnan(var1) & ~np.isnan(var2)]
    var2_clean = var2[~np.isnan(var1) & ~np.isnan(var2)]
    
    if method == "pearson":
        corr, p_value = stats.pearsonr(var1_clean, var2_clean)
    elif method == "spearman":
        corr, p_value = stats.spearmanr(var1_clean, var2_clean)
    else:
        raise ValueError(f"Unknown method: {{method}}")
    
    if p_value < alpha:
        conclusion = f"Significant {{method}} correlation: r={{corr:.3f}}, p={{p_value:.4f}}"
    else:
        conclusion = f"No significant {{method}} correlation: r={{corr:.3f}}, p={{p_value:.4f}}"
    
    return StatisticalResult(
        test_name=f"{{method.title()}} correlation",
        statistic=float(corr),
        p_value=float(p_value),
        degrees_of_freedom=float(len(var1_clean) - 2),
        confidence_interval=None,
        conclusion=conclusion
    )


def perform_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Perform simple linear regression.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error
    
    X_reshaped = X.reshape(-1, 1) if X.ndim == 1 else X
    
    model = LinearRegression()
    model.fit(X_reshaped, y)
    
    y_pred = model.predict(X_reshaped)
    
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    
    n = len(y)
    p = X_reshaped.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    return {{
        "coefficients": model.coef_.tolist() if hasattr(model.coef_, "tolist") else list(model.coef_),
        "intercept": float(model.intercept_),
        "r_squared": float(r2),
        "adjusted_r_squared": float(adj_r2),
        "mse": float(mse),
        "equation": f"y = {{model.intercept_:.4f}} + {{' + '.join([f'{{coef:.4f}}*x{{i+1}}' for i, coef in enumerate(model.coef_)])}}",
    }}


def validate_hypothesis_statistically(
    hypothesis: str,
    data: pd.DataFrame,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Comprehensive statistical validation.
    """
    results = {{
        "hypothesis": hypothesis,
        "alpha": alpha,
        "tests": [],
        "overall_validated": False,
        "summary": "",
    }}
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) >= 2:
        col1, col2 = numeric_cols[0], numeric_cols[1]
        
        corr_result = perform_correlation_analysis(
            data[col1].values,
            data[col2].values,
            alpha=alpha
        )
        results["tests"].append({{
            "type": "correlation",
            "variables": [col1, col2],
            "result": corr_result.__dict__
        }})
        
        if len(data) >= 20:
            midpoint = len(data) // 2
            group1 = data[col1].iloc[:midpoint].values
            group2 = data[col1].iloc[midpoint:].values
            
            t_result = perform_t_test(group1, group2, alpha=alpha)
            results["tests"].append({{
                "type": "t_test",
                "groups": [f"first_{{midpoint}}", f"last_{{len(data)-midpoint}}"],
                "result": t_result.__dict__
            }})
    
    passed_tests = sum(1 for t in results["tests"] if t["result"]["p_value"] < alpha)
    results["overall_validated"] = passed_tests > 0
    results["summary"] = f"{{passed_tests}}/{{len(results['tests'])}} tests showed statistical significance"
    
    return results


if __name__ == "__main__":
    np.random.seed(42)
    
    n = 100
    x = np.random.normal(0, 1, n)
    y = 0.5 * x + np.random.normal(0, 0.5, n)
    
    sample_data = pd.DataFrame({{
        "predictor": x,
        "outcome": y,
        "control": np.random.normal(0, 1, n),
    }})
    
    result = validate_hypothesis_statistically(
        "{hypothesis_description}",
        sample_data
    )
    
    print("\\nStatistical Validation Results:")
    print(f"Hypothesis: {{result['hypothesis']}}")
    print(f"Overall: {{'Validated' if result['overall_validated'] else 'Not validated'}}")
    
    for test in result["tests"]:
        print(f"\\n  {{test['type'].upper()}}:")
        print(f"    p-value: {{test['result']['p_value']:.4f}}")
        print(f"    Conclusion: {{test['result']['conclusion']}}")
''',
            "logical": f'''"""
Logical Consistency Validation for Hypothesis: {hypothesis_description[:100]}...
"""

import re
from typing import Dict, Any, List, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum


class LogicalIssueType(Enum):
    VAGUE_STATEMENT = "vague_statement"
    CIRCULAR_REASONING = "circular_reasoning"
    SELF_CONTRADICTION = "self_contradiction"
    MISSING_CONDITION = "missing_condition"
    AMBIGUOUS_TERM = "ambiguous_term"
    UNWARRANTED_ASSUMPTION = "unwarranted_assumption"


@dataclass
class LogicalIssue:
    issue_type: LogicalIssueType
    description: str
    severity: float
    location: Optional[str] = None
    suggestion: Optional[str] = None


@dataclass
class LogicalValidationResult:
    is_consistent: bool
    overall_score: float
    issues: List[LogicalIssue] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    structure_analysis: Dict[str, Any] = field(default_factory=dict)


class LogicalValidator:
    VAGUE_TERMS = [
        "may", "might", "could", "possibly", "potentially",
        "some", "many", "few", "several", "various",
        "often", "rarely", "sometimes", "frequently",
        "significant", "important", "relevant", "notable",
    ]
    
    MODALITY_INDICATORS = {
        "necessary": ["must", "necessarily", "required", "essential"],
        "possible": ["can", "could", "may", "might", "possible"],
        "probable": ["likely", "probably", "tends to", "likely to"],
        "impossible": ["cannot", "impossible", "never"],
    }
    
    CONTRADICTION_PATTERNS = [
        (r"not\s+(\w+)", r"\1"),
        (r"(\w+)\s+but\s+not\s+\1", None),
        (r"impossible\s+and\s+possible", None),
        (r"always\s+and\s+never", None),
        (r"all\s+and\s+none", None),
    ]

    def validate(self, hypothesis_text: str) -> LogicalValidationResult:
        issues: List[LogicalIssue] = []
        strengths: List[str] = []
        
        structure = self._analyze_structure(hypothesis_text)
        
        vague_issues = self._check_vague_terms(hypothesis_text)
        issues.extend(vague_issues)
        
        conditional_issues = self._check_conditionals(hypothesis_text)
        issues.extend(conditional_issues)
        
        contradiction_issues = self._check_contradictions(hypothesis_text)
        issues.extend(contradiction_issues)
        
        circular_issues = self._check_circular_reasoning(hypothesis_text)
        issues.extend(circular_issues)
        
        if structure["has_hypothetical_structure"]:
            strengths.append("Hypothesis has clear conditional structure (if-then)")
        
        if structure["has_operational_terms"]:
            strengths.append("Hypothesis contains potentially operationalizable terms")
        
        if not vague_issues and structure["has_clear_prediction"]:
            strengths.append("Hypothesis makes a specific, testable prediction")
        
        issues.sort(key=lambda x: x.severity, reverse=True)
        
        base_score = 0.8
        penalty = sum(issue.severity * 0.1 for issue in issues)
        overall_score = max(0.0, min(1.0, base_score - penalty))
        
        is_consistent = overall_score >= 0.5 and not any(
            i.issue_type in [LogicalIssueType.SELF_CONTRADICTION]
            for i in issues
        )
        
        return LogicalValidationResult(
            is_consistent=is_consistent,
            overall_score=overall_score,
            issues=issues,
            strengths=strengths,
            structure_analysis=structure,
        )

    def _analyze_structure(self, text: str) -> Dict[str, Any]:
        result = {{
            "sentence_count": text.count(".") + text.count("?") + text.count("!"),
            "word_count": len(text.split()),
            "has_if_then": bool(re.search(r"\bif\b.*?\bthen\b", text, re.IGNORECASE)),
            "has_hypothetical_structure": False,
            "has_clear_prediction": False,
            "has_operational_terms": False,
            "modalities": {{}},
        }}
        
        for modality, indicators in self.MODALITY_INDICATORS.items():
            count = sum(1 for ind in indicators if re.search(rf"\b{ind}\b", text, re.IGNORECASE))
            if count > 0:
                result["modalities"][modality] = count
        
        result["has_hypothetical_structure"] = result["has_if_then"] or (
            "necessary" in result["modalities"] and "possible" in result["modalities"]
        )
        
        prediction_verbs = ["predict", "expect", "anticipate", "hypothesize", "propose"]
        result["has_clear_prediction"] = any(
            re.search(rf"\b{verb}\b", text, re.IGNORECASE)
            for verb in prediction_verbs
        )
        
        operational_indicators = ["measure", "observe", "test", "experiment", "quantify"]
        result["has_operational_terms"] = any(
            re.search(rf"\b{ind}\b", text, re.IGNORECASE)
            for ind in operational_indicators
        )
        
        return result

    def _check_vague_terms(self, text: str) -> List[LogicalIssue]:
        issues = []
        found_terms = []
        
        for term in self.VAGUE_TERMS:
            matches = re.findall(rf"\b{term}\b", text, re.IGNORECASE)
            if matches:
                found_terms.append((term, len(matches)))
        
        if found_terms:
            issues.append(LogicalIssue(
                issue_type=LogicalIssueType.VAGUE_STATEMENT,
                description=f"Hypothesis contains vague terms: {{', '.join(t[0] for t in found_terms)}}",
                severity=min(0.8, len(found_terms) * 0.2),
                suggestion="Consider replacing vague terms with more specific, operational definitions"
            ))
        
        return issues

    def _check_conditionals(self, text: str) -> List[LogicalIssue]:
        issues = []
        
        if_pattern = r"\bif\b"
        then_pattern = r"\bthen\b"
        
        has_if = re.search(if_pattern, text, re.IGNORECASE)
        has_then = re.search(then_pattern, text, re.IGNORECASE)
        
        if has_if and not has_then:
            issues.append(LogicalIssue(
                issue_type=LogicalIssueType.MISSING_CONDITION,
                description="Hypothesis contains 'if' but no corresponding 'then' clause",
                severity=0.6,
                suggestion="Add a clear consequence or prediction to complete the conditional statement"
            ))
        
        return issues

    def _check_contradictions(self, text: str) -> List[LogicalIssue]:
        issues = []
        
        contradiction_keywords = [
            ("contradict", 0.9),
            ("contradictory", 0.9),
            ("inconsistent", 0.7),
            ("conflict", 0.6),
            ("paradox", 0.8),
        ]
        
        for keyword, severity in contradiction_keywords:
            if re.search(rf"\b{keyword}\b", text, re.IGNORECASE):
                issues.append(LogicalIssue(
                    issue_type=LogicalIssueType.SELF_CONTRADICTION,
                    description=f"Hypothesis mentions '{{keyword}}' - potential internal contradiction",
                    severity=severity,
                    suggestion="Review whether the hypothesis contains genuinely contradictory claims"
                ))
        
        return issues

    def _check_circular_reasoning(self, text: str) -> List[LogicalIssue]:
        issues = []
        
        words = re.findall(r"\b\w+\b", text.lower())
        word_freq = {{}}
        for word in words:
            if len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        repeated_terms = [word for word, count in word_freq.items() if count >= 3]
        
        if repeated_terms:
            issues.append(LogicalIssue(
                issue_type=LogicalIssueType.CIRCULAR_REASONING,
                description=f"Terms repeated frequently ({{', '.join(repeated_terms)}}) - potential circular reasoning",
                severity=0.4,
                suggestion="Check if the argument uses its conclusion as a premise"
            ))
        
        return issues


def validate_logical_consistency(hypothesis: str) -> Dict[str, Any]:
    """
    Validate the logical consistency of a hypothesis.
    """
    validator = LogicalValidator()
    result = validator.validate(hypothesis)
    
    return {{
        "hypothesis": hypothesis,
        "is_logically_consistent": result.is_consistent,
        "logical_score": result.overall_score,
        "structure_analysis": result.structure_analysis,
        "issues": [
            {{
                "type": issue.issue_type.value,
                "description": issue.description,
                "severity": issue.severity,
                "suggestion": issue.suggestion
            }}
            for issue in result.issues
        ],
        "strengths": result.strengths,
        "summary": _generate_logical_summary(result),
    }}


def _generate_logical_summary(result: LogicalValidationResult) -> str:
    if result.is_consistent:
        if result.issues:
            severe_issues = [i for i in result.issues if i.severity >= 0.7]
            if severe_issues:
                return f"Logically consistent but has {{len(severe_issues)}} significant concern(s) that need attention"
            return f"Generally consistent with {{len(result.issues)}} minor issue(s) to review"
        return "Logically consistent with no detected issues"
    else:
        return "Logical inconsistencies detected - requires careful review and revision"


if __name__ == "__main__":
    test_hypotheses = [
        "{hypothesis_description}",
        "If increased X leads to increased Y, then Y is caused by X.",
        "This treatment may possibly help some patients sometimes.",
    ]
    
    for i, hyp in enumerate(test_hypotheses, 1):
        print(f"\\n=== Hypothesis {{i}} ===")
        print(f"Text: {{hyp}}")
        
        result = validate_logical_consistency(hyp)
        
        print(f"\\nLogical Score: {{result['logical_score']:.2f}}")
        print(f"Consistent: {{result['is_logically_consistent']}}")
        
        if result["issues"]:
            print("\\nIssues:")
            for issue in result["issues"]:
                print(f"  - [{{issue['severity']:.1f}}] {{issue['type']}}: {{issue['description']}}")
                if issue["suggestion"]:
                    print(f"    Suggestion: {{issue['suggestion']}}")
        
        if result["strengths"]:
            print("\\nStrengths:")
            for strength in result["strengths"]:
                print(f"  + {{strength}}")
        
        print(f"\\nSummary: {{result['summary']}}")
''',
        }

        return templates.get(validation_type, templates["general"])

    def get_execution_history(self, limit: Optional[int] = None) -> List[ExecutionResult]:
        if limit is None:
            return self._execution_history.copy()
        return self._execution_history[-limit:].copy()

    def clear_history(self) -> None:
        self._execution_history.clear()
        self._stored_variables.clear()
        self.logger.info("Execution history and variables cleared")

    @property
    def stored_variables(self) -> Dict[str, Any]:
        return self._stored_variables.copy()

    @property
    def last_result(self) -> Optional[ExecutionResult]:
        return self._execution_history[-1] if self._execution_history else None
