import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

from ..tools import Logger, Utils


class ExecutionMode(Enum):
    SANDBOX = "sandbox"
    RESTRICTED = "restricted"
    UNRESTRICTED = "unrestricted"


@dataclass
class ExecutionContext:
    variables: Dict[str, Any] = field(default_factory=dict)
    allowed_modules: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    max_execution_time: float = 60.0
    max_memory_mb: int = 512
    mode: ExecutionMode = ExecutionMode.SANDBOX


class CodeExecutor:
    DEFAULT_ALLOWED_MODULES = [
        "numpy", "np",
        "pandas", "pd",
        "scipy", "stats",
        "sklearn",
        "matplotlib", "plt",
        "seaborn", "sns",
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

    DEFAULT_FORBIDDEN_PATTERNS = [
        r"import\s+(os|sys|subprocess|shutil|pickle)",
        r"from\s+(os|sys|subprocess|shutil|pickle)",
        r"__import__",
        r"eval\s*\(",
        r"exec\s*\(",
        r"compile\s*\(",
        r"open\s*\(",
        r"input\s*\(",
        r"raw_input\s*\(",
        r"globals\s*\(",
        r"locals\s*\(",
        r"vars\s*\(",
        r"dir\s*\(",
        r"getattr\s*\(",
        r"setattr\s*\(",
        r"delattr\s*\(",
        r"breakpoint\s*\(",
        r"exit\s*\(",
        r"quit\s*\(",
        r"help\s*\(",
        r"\.write\s*\(",
        r"\.read\s*\(",
        r"socket\.",
        r"requests\.",
        r"urllib\.",
        r"http\.",
    ]

    def __init__(
        self,
        context: Optional[ExecutionContext] = None,
        logger: Optional[Logger] = None,
    ):
        self.context = context or ExecutionContext()
        self.logger = logger or Logger()
        
        if not self.context.allowed_modules:
            self.context.allowed_modules = self.DEFAULT_ALLOWED_MODULES.copy()
        
        if not self.context.forbidden_patterns:
            self.context.forbidden_patterns = self.DEFAULT_FORBIDDEN_PATTERNS.copy()

        self._execution_count = 0
        self._last_execution_time: Optional[float] = None

    def execute(
        self,
        code: str,
        variables: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        result = {
            "success": False,
            "output": "",
            "error": None,
            "execution_time": 0.0,
            "variables": {},
            "warnings": [],
        }

        if not code or not code.strip():
            result["error"] = "No code provided"
            return result

        start_time = time.time()
        actual_timeout = timeout or self.context.max_execution_time

        if self.context.mode in [ExecutionMode.SANDBOX, ExecutionMode.RESTRICTED]:
            security_result = self._security_check(code)
            if not security_result["safe"]:
                result["error"] = security_result["reason"]
                result["warnings"] = security_result.get("warnings", [])
                result["execution_time"] = time.time() - start_time
                return result

        try:
            execution_result = self._execute_in_context(
                code=code,
                extra_variables=variables or {},
                timeout=actual_timeout,
            )
            
            result.update(execution_result)
            result["execution_time"] = time.time() - start_time
            self._last_execution_time = result["execution_time"]
            self._execution_count += 1

        except Exception as e:
            result["error"] = str(e)
            result["execution_time"] = time.time() - start_time

        return result

    def _security_check(self, code: str) -> Dict[str, Any]:
        result = {
            "safe": True,
            "reason": None,
            "warnings": [],
        }

        for pattern in self.context.forbidden_patterns:
            if re.search(pattern, code, re.IGNORECASE | re.MULTILINE):
                result["safe"] = False
                result["reason"] = f"Security violation: Forbidden pattern detected - {pattern}"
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
            base_module = module.split(".")[0]
            if base_module not in self.context.allowed_modules:
                result["safe"] = False
                result["reason"] = f"Security violation: Module '{module}' is not allowed"
                return result

        return result

    def _execute_in_context(
        self,
        code: str,
        extra_variables: Dict[str, Any],
        timeout: float,
    ) -> Dict[str, Any]:
        import io
        import sys
        import traceback

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        old_stdout = sys.stdout
        old_stderr = sys.stderr

        execution_globals = {
            "__builtins__": self._build_builtins(),
        }

        for key, value in self.context.variables.items():
            execution_globals[key] = value

        for key, value in extra_variables.items():
            execution_globals[key] = value

        result_container = {
            "exception": None,
            "traceback": None,
        }

        def _run_code():
            try:
                exec(code, execution_globals)
            except Exception as e:
                result_container["exception"] = e
                result_container["traceback"] = traceback.format_exc()

        try:
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture

            thread = threading.Thread(target=_run_code)
            thread.daemon = True
            thread.start()
            thread.join(timeout=timeout)

            if thread.is_alive():
                return {
                    "success": False,
                    "output": stdout_capture.getvalue(),
                    "error": f"Execution timed out after {timeout} seconds",
                    "variables": {},
                    "warnings": ["Execution timed out"],
                }

            if result_container["exception"]:
                exc = result_container["exception"]
                tb_str = result_container["traceback"] or str(exc)
                return {
                    "success": False,
                    "output": stdout_capture.getvalue(),
                    "error": str(exc),
                    "variables": {},
                    "warnings": [tb_str],
                }

            output_vars = {}
            for key, value in execution_globals.items():
                if not key.startswith("__") and key not in extra_variables:
                    try:
                        import json
                        json.dumps(value)
                        output_vars[key] = value
                    except (TypeError, ValueError):
                        output_vars[key] = str(value)

            return {
                "success": True,
                "output": stdout_capture.getvalue(),
                "error": None,
                "variables": output_vars,
                "warnings": [],
            }

        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

    def _build_builtins(self) -> Dict[str, Any]:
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
        base_module = name.split(".")[0]
        if base_module in self.context.allowed_modules:
            return __import__(name, *args, **kwargs)
        raise ImportError(f"Import of module '{name}' is not allowed")

    def add_allowed_module(self, module_name: str) -> None:
        if module_name not in self.context.allowed_modules:
            self.context.allowed_modules.append(module_name)
            self.logger.info(f"Added allowed module: {module_name}")

    def remove_allowed_module(self, module_name: str) -> None:
        if module_name in self.context.allowed_modules:
            self.context.allowed_modules.remove(module_name)
            self.logger.info(f"Removed allowed module: {module_name}")

    def add_forbidden_pattern(self, pattern: str) -> None:
        if pattern not in self.context.forbidden_patterns:
            self.context.forbidden_patterns.append(pattern)
            self.logger.info(f"Added forbidden pattern: {pattern}")

    def set_variable(self, name: str, value: Any) -> None:
        self.context.variables[name] = value

    def get_variable(self, name: str) -> Any:
        return self.context.variables.get(name)

    def clear_variables(self) -> None:
        self.context.variables.clear()
        self.logger.info("Cleared all execution variables")

    @property
    def execution_count(self) -> int:
        return self._execution_count

    @property
    def last_execution_time(self) -> Optional[float]:
        return self._last_execution_time


class SandboxExecutor(CodeExecutor):
    def __init__(
        self,
        logger: Optional[Logger] = None,
        max_execution_time: float = 60.0,
        max_memory_mb: int = 512,
    ):
        context = ExecutionContext(
            mode=ExecutionMode.SANDBOX,
            max_execution_time=max_execution_time,
            max_memory_mb=max_memory_mb,
        )
        super().__init__(context=context, logger=logger)

        self.logger.info(
            f"SandboxExecutor initialized (timeout={max_execution_time}s, memory={max_memory_mb}MB)"
        )

    def execute_with_data(
        self,
        code: str,
        data: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        return self.execute(code=code, variables=data, timeout=timeout)

    def validate_code(self, code: str) -> Dict[str, Any]:
        security_result = self._security_check(code)
        
        result = {
            "is_valid": security_result["safe"],
            "issues": [],
            "warnings": security_result.get("warnings", []),
        }

        if not security_result["safe"]:
            result["issues"].append(security_result["reason"])

        syntax_errors = self._check_syntax(code)
        if syntax_errors:
            result["is_valid"] = False
            result["issues"].extend(syntax_errors)

        return result

    def _check_syntax(self, code: str) -> List[str]:
        errors = []
        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error at line {e.lineno}: {e.msg}")
        except Exception as e:
            errors.append(f"Code validation error: {str(e)}")
        return errors
