from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Type
import traceback


class ErrorSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    CONFIGURATION = "configuration"
    LLM_CALL = "llm_call"
    LITERATURE_PARSING = "literature_parsing"
    VECTOR_STORE = "vector_store"
    KNOWLEDGE_GRAPH = "knowledge_graph"
    TREE_SEARCH = "tree_search"
    VALIDATION = "validation"
    CODE_EXECUTION = "code_execution"
    IO = "io"
    UNKNOWN = "unknown"


class RecoveryAction(Enum):
    RETRY = "retry"
    FALLBACK = "fallback"
    SKIP = "skip"
    ABORT = "abort"
    MANUAL = "manual"


@dataclass
class ErrorContext:
    timestamp: datetime = field(default_factory=datetime.now)
    component: str = ""
    operation: str = ""
    input_data: Optional[Dict[str, Any]] = None
    retry_count: int = 0
    max_retries: int = 3
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "component": self.component,
            "operation": self.operation,
            "input_data": self.input_data,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "metadata": self.metadata,
        }


@dataclass
class ErrorRecord:
    error_id: str
    exception_type: str
    message: str
    severity: ErrorSeverity
    category: ErrorCategory
    context: ErrorContext
    traceback: Optional[str] = None
    recovery_action: Optional[RecoveryAction] = None
    recovery_successful: Optional[bool] = None
    resolution_notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_id": self.error_id,
            "exception_type": self.exception_type,
            "message": self.message,
            "severity": self.severity.value,
            "category": self.category.value,
            "context": self.context.to_dict(),
            "traceback": self.traceback,
            "recovery_action": self.recovery_action.value if self.recovery_action else None,
            "recovery_successful": self.recovery_successful,
            "resolution_notes": self.resolution_notes,
        }


class HypothesisGeneratorException(Exception):
    def __init__(
        self,
        message: str,
        category: ErrorCategory = ErrorCategory.UNKNOWN,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        context: Optional[ErrorContext] = None,
        original_exception: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.message = message
        self.category = category
        self.severity = severity
        self.context = context or ErrorContext()
        self.original_exception = original_exception
        self.timestamp = datetime.now()

    def __str__(self) -> str:
        return f"[{self.category.value}:{self.severity.value}] {self.message}"


class ConfigurationException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.CONFIGURATION,
            severity=ErrorSeverity.HIGH,
            **kwargs,
        )


class LLMCallException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.LLM_CALL,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class LiteratureParsingException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.LITERATURE_PARSING,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class VectorStoreException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.VECTOR_STORE,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class KnowledgeGraphException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.KNOWLEDGE_GRAPH,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class TreeSearchException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.TREE_SEARCH,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class ValidationException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.VALIDATION,
            severity=ErrorSeverity.MEDIUM,
            **kwargs,
        )


class CodeExecutionException(HypothesisGeneratorException):
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.CODE_EXECUTION,
            severity=ErrorSeverity.HIGH,
            **kwargs,
        )


class ErrorHandler:
    _instance: Optional["ErrorHandler"] = None
    _error_records: List[ErrorRecord] = []
    _recovery_strategies: Dict[ErrorCategory, Dict[Type[Exception], RecoveryAction]] = {}

    def __new__(cls) -> "ErrorHandler":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._recovery_strategies:
            self._setup_default_recovery_strategies()

    def _setup_default_recovery_strategies(self):
        self._recovery_strategies = {
            ErrorCategory.LLM_CALL: {
                Exception: RecoveryAction.RETRY,
            },
            ErrorCategory.LITERATURE_PARSING: {
                Exception: RecoveryAction.SKIP,
            },
            ErrorCategory.VECTOR_STORE: {
                Exception: RecoveryAction.FALLBACK,
            },
            ErrorCategory.CODE_EXECUTION: {
                Exception: RecoveryAction.SKIP,
            },
        }

    def record_error(
        self,
        exception: Exception,
        context: Optional[ErrorContext] = None,
        category: Optional[ErrorCategory] = None,
        severity: Optional[ErrorSeverity] = None,
    ) -> ErrorRecord:
        from .utils import Utils

        error_id = Utils.generate_id("err")

        if isinstance(exception, HypothesisGeneratorException):
            exc_category = exception.category
            exc_severity = exception.severity
            exc_context = exception.context
        else:
            exc_category = category or ErrorCategory.UNKNOWN
            exc_severity = severity or ErrorSeverity.MEDIUM
            exc_context = context or ErrorContext()

        tb_str = traceback.format_exc() if exception.__traceback__ else None

        record = ErrorRecord(
            error_id=error_id,
            exception_type=type(exception).__name__,
            message=str(exception),
            severity=exc_severity,
            category=exc_category,
            context=exc_context,
            traceback=tb_str,
        )

        self._error_records.append(record)
        return record

    def get_recovery_action(
        self,
        exception: Exception,
        category: ErrorCategory,
    ) -> RecoveryAction:
        category_strategies = self._recovery_strategies.get(category, {})

        for exc_type, action in category_strategies.items():
            if isinstance(exception, exc_type):
                return action

        return RecoveryAction.MANUAL

    def get_errors_by_category(self, category: ErrorCategory) -> List[ErrorRecord]:
        return [r for r in self._error_records if r.category == category]

    def get_errors_by_severity(self, severity: ErrorSeverity) -> List[ErrorRecord]:
        return [r for r in self._error_records if r.severity == severity]

    def get_recent_errors(self, limit: int = 10) -> List[ErrorRecord]:
        return list(self._error_records[-limit:])

    def get_error_statistics(self) -> Dict[str, Any]:
        if not self._error_records:
            return {
                "total_errors": 0,
                "by_category": {},
                "by_severity": {},
                "recovery_stats": {},
            }

        category_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}
        recovery_stats: Dict[str, int] = {"recovered": 0, "failed": 0, "unknown": 0}

        for record in self._error_records:
            cat = record.category.value
            category_counts[cat] = category_counts.get(cat, 0) + 1

            sev = record.severity.value
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

            if record.recovery_successful is True:
                recovery_stats["recovered"] += 1
            elif record.recovery_successful is False:
                recovery_stats["failed"] += 1
            else:
                recovery_stats["unknown"] += 1

        return {
            "total_errors": len(self._error_records),
            "by_category": category_counts,
            "by_severity": severity_counts,
            "recovery_stats": recovery_stats,
        }

    def clear_errors(self) -> None:
        self._error_records.clear()

    def export_errors(self, filepath: str) -> None:
        from .utils import Utils

        data = {
            "export_time": datetime.now().isoformat(),
            "total_errors": len(self._error_records),
            "errors": [r.to_dict() for r in self._error_records],
            "statistics": self.get_error_statistics(),
        }
        Utils.save_json(data, filepath)


def with_error_handling(
    category: ErrorCategory = ErrorCategory.UNKNOWN,
    default_return: Any = None,
    max_retries: int = 3,
    retry_delay: float = 1.0,
):
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            import time

            error_handler = ErrorHandler()
            retry_count = 0

            while retry_count < max_retries:
                try:
                    return func(*args, **kwargs)
                except HypothesisGeneratorException as e:
                    record = error_handler.record_error(e)
                    action = error_handler.get_recovery_action(e, e.category)

                    if action == RecoveryAction.RETRY and retry_count < max_retries - 1:
                        retry_count += 1
                        record.context.retry_count = retry_count
                        time.sleep(retry_delay * (2 ** retry_count))
                        continue
                    elif action == RecoveryAction.SKIP:
                        record.recovery_action = RecoveryAction.SKIP
                        record.recovery_successful = True
                        record.resolution_notes = "Operation skipped due to error"
                        return default_return
                    elif action == RecoveryAction.FALLBACK:
                        record.recovery_action = RecoveryAction.FALLBACK
                        return default_return
                    else:
                        raise
                except Exception as e:
                    context = ErrorContext(
                        component=func.__module__,
                        operation=func.__name__,
                        retry_count=retry_count,
                        max_retries=max_retries,
                    )
                    record = error_handler.record_error(e, context, category)

                    action = error_handler.get_recovery_action(e, category)
                    if action == RecoveryAction.RETRY and retry_count < max_retries - 1:
                        retry_count += 1
                        time.sleep(retry_delay * (2 ** retry_count))
                        continue
                    else:
                        raise

            return default_return

        return wrapper

    return decorator
