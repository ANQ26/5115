from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union
import threading
import time


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProgressStage(Enum):
    INITIALIZATION = "initialization"
    LITERATURE_LOADING = "literature_loading"
    KNOWLEDGE_GRAPH_BUILDING = "knowledge_graph_building"
    SEMANTIC_INDEXING = "semantic_indexing"
    GAP_DETECTION = "gap_detection"
    HYPOTHESIS_GENERATION = "hypothesis_generation"
    VALIDATION = "validation"
    TREE_SEARCH = "tree_search"
    RESULT_SAVING = "result_saving"
    COMPLETED = "completed"


@dataclass
class ProgressUpdate:
    timestamp: datetime = field(default_factory=datetime.now)
    stage: ProgressStage = ProgressStage.INITIALIZATION
    current: int = 0
    total: int = 0
    message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    percentage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "stage": self.stage.value,
            "current": self.current,
            "total": self.total,
            "message": self.message,
            "metadata": self.metadata,
            "percentage": self.percentage,
        }


@dataclass
class TaskProgress:
    task_id: str
    name: str
    status: TaskStatus = TaskStatus.PENDING
    stage: ProgressStage = ProgressStage.INITIALIZATION
    current_progress: int = 0
    total_progress: int = 100
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    last_update: Optional[datetime] = None
    error_message: Optional[str] = None
    updates: List[ProgressUpdate] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def percentage(self) -> float:
        if self.total_progress <= 0:
            return 0.0
        return min(100.0, (self.current_progress / self.total_progress) * 100)

    @property
    def elapsed_time(self) -> Optional[timedelta]:
        if self.start_time is None:
            return None
        end = self.end_time or datetime.now()
        return end - self.start_time

    @property
    def estimated_remaining_time(self) -> Optional[timedelta]:
        if self.elapsed_time is None or self.percentage <= 0:
            return None
        if self.percentage >= 100:
            return timedelta(0)
        remaining_percent = 100 - self.percentage
        rate = self.percentage / self.elapsed_time.total_seconds()
        remaining_seconds = remaining_percent / rate if rate > 0 else 0
        return timedelta(seconds=remaining_seconds)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "status": self.status.value,
            "stage": self.stage.value,
            "current_progress": self.current_progress,
            "total_progress": self.total_progress,
            "percentage": self.percentage,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "last_update": self.last_update.isoformat() if self.last_update else None,
            "error_message": self.error_message,
            "elapsed_seconds": self.elapsed_time.total_seconds() if self.elapsed_time else None,
            "estimated_remaining_seconds": (
                self.estimated_remaining_time.total_seconds()
                if self.estimated_remaining_time else None
            ),
            "updates_count": len(self.updates),
            "metadata": self.metadata,
        }


class ProgressTracker:
    _instance: Optional["ProgressTracker"] = None
    _tasks: Dict[str, TaskProgress] = {}
    _callbacks: List[Callable[[ProgressUpdate], None]] = []
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "ProgressTracker":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def start_task(
        self,
        task_name: str,
        total: int = 100,
        stage: ProgressStage = ProgressStage.INITIALIZATION,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        from .utils import Utils

        task_id = Utils.generate_id("task")

        with self._lock:
            task = TaskProgress(
                task_id=task_id,
                name=task_name,
                status=TaskStatus.RUNNING,
                stage=stage,
                total_progress=total,
                start_time=datetime.now(),
                metadata=metadata or {},
            )
            self._tasks[task_id] = task

        self._emit_update(
            task=task,
            stage=stage,
            current=0,
            total=total,
            message=f"Started task: {task_name}",
        )

        return task_id

    def update_task(
        self,
        task_id: str,
        current: int,
        total: Optional[int] = None,
        stage: Optional[ProgressStage] = None,
        message: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status != TaskStatus.RUNNING:
                return False

            task.current_progress = current
            if total is not None:
                task.total_progress = total
            if stage is not None:
                task.stage = stage
            if metadata:
                task.metadata.update(metadata)
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=task.stage,
                current=current,
                total=task.total_progress,
                message=message,
                metadata=metadata,
            )

            return True

    def increment_task(
        self,
        task_id: str,
        amount: int = 1,
        message: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status != TaskStatus.RUNNING:
                return False

            task.current_progress += amount
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=task.stage,
                current=task.current_progress,
                total=task.total_progress,
                message=message,
                metadata=metadata,
            )

            return True

    def set_stage(
        self,
        task_id: str,
        stage: ProgressStage,
        message: str = "",
        total: Optional[int] = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False

            task.stage = stage
            if total is not None:
                task.total_progress = total
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=stage,
                current=task.current_progress,
                total=task.total_progress,
                message=message,
            )

            return True

    def pause_task(self, task_id: str, message: str = "") -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False

            task.status = TaskStatus.PAUSED
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=task.stage,
                current=task.current_progress,
                total=task.total_progress,
                message=f"Task paused: {message}",
            )

            return True

    def resume_task(self, task_id: str, message: str = "") -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status != TaskStatus.PAUSED:
                return False

            task.status = TaskStatus.RUNNING
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=task.stage,
                current=task.current_progress,
                total=task.total_progress,
                message=f"Task resumed: {message}",
            )

            return True

    def complete_task(
        self,
        task_id: str,
        message: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False

            task.status = TaskStatus.COMPLETED
            task.current_progress = task.total_progress
            task.end_time = datetime.now()
            task.last_update = datetime.now()
            if metadata:
                task.metadata.update(metadata)

            self._emit_update(
                task=task,
                stage=ProgressStage.COMPLETED,
                current=task.total_progress,
                total=task.total_progress,
                message=f"Task completed: {message}",
                metadata=metadata,
            )

            return True

    def fail_task(
        self,
        task_id: str,
        error_message: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False

            task.status = TaskStatus.FAILED
            task.error_message = error_message
            task.end_time = datetime.now()
            task.last_update = datetime.now()
            if metadata:
                task.metadata.update(metadata)

            self._emit_update(
                task=task,
                stage=task.stage,
                current=task.current_progress,
                total=task.total_progress,
                message=f"Task failed: {error_message}",
                metadata={"error": error_message, **(metadata or {})},
            )

            return True

    def cancel_task(self, task_id: str, message: str = "") -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False

            task.status = TaskStatus.CANCELLED
            task.end_time = datetime.now()
            task.last_update = datetime.now()

            self._emit_update(
                task=task,
                stage=task.stage,
                current=task.current_progress,
                total=task.total_progress,
                message=f"Task cancelled: {message}",
            )

            return True

    def get_task(self, task_id: str) -> Optional[TaskProgress]:
        return self._tasks.get(task_id)

    def get_all_tasks(self) -> List[TaskProgress]:
        return list(self._tasks.values())

    def get_tasks_by_status(self, status: TaskStatus) -> List[TaskProgress]:
        return [t for t in self._tasks.values() if t.status == status]

    def add_callback(self, callback: Callable[[ProgressUpdate], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[ProgressUpdate], None]) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def _emit_update(
        self,
        task: TaskProgress,
        stage: ProgressStage,
        current: int,
        total: int,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        percentage = (current / total * 100) if total > 0 else 0.0

        update = ProgressUpdate(
            stage=stage,
            current=current,
            total=total,
            message=message,
            metadata=metadata or {},
            percentage=percentage,
        )

        task.updates.append(update)

        for callback in self._callbacks:
            try:
                callback(update)
            except Exception:
                pass

    def get_progress_summary(self) -> Dict[str, Any]:
        total_tasks = len(self._tasks)
        status_counts: Dict[str, int] = {}

        for task in self._tasks.values():
            status = task.status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        running_tasks = [
            t for t in self._tasks.values()
            if t.status == TaskStatus.RUNNING
        ]

        return {
            "total_tasks": total_tasks,
            "status_counts": status_counts,
            "running_tasks_count": len(running_tasks),
            "running_tasks": [
                {
                    "task_id": t.task_id,
                    "name": t.name,
                    "stage": t.stage.value,
                    "percentage": t.percentage,
                    "elapsed_seconds": t.elapsed_time.total_seconds() if t.elapsed_time else None,
                }
                for t in running_tasks
            ],
        }

    def clear_completed_tasks(self) -> int:
        with self._lock:
            completed_ids = [
                tid for tid, task in self._tasks.items()
                if task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]
            ]
            for tid in completed_ids:
                del self._tasks[tid]
            return len(completed_ids)


class ProgressBar:
    def __init__(
        self,
        total: int = 100,
        description: str = "",
        bar_length: int = 50,
        show_percentage: bool = True,
        show_eta: bool = True,
    ):
        self.total = total
        self.description = description
        self.bar_length = bar_length
        self.show_percentage = show_percentage
        self.show_eta = show_eta
        self.current = 0
        self.start_time = time.time()

    def update(self, current: int, description: Optional[str] = None) -> None:
        self.current = current
        if description is not None:
            self.description = description
        self._display()

    def increment(self, amount: int = 1) -> None:
        self.current += amount
        self._display()

    def _display(self) -> None:
        percentage = min(100.0, (self.current / self.total) * 100) if self.total > 0 else 0
        filled = int(self.bar_length * percentage / 100)
        bar = "█" * filled + "░" * (self.bar_length - filled)

        parts = [f"{self.description}|{bar}|"]

        if self.show_percentage:
            parts.append(f"{percentage:.1f}%")

        if self.show_eta and self.current > 0:
            elapsed = time.time() - self.start_time
            rate = self.current / elapsed
            remaining = (self.total - self.current) / rate if rate > 0 else 0
            parts.append(f"ETA: {remaining:.1f}s")

        print("\r" + " ".join(parts), end="", flush=True)

        if self.current >= self.total:
            print()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.current < self.total:
            print()
        return False
