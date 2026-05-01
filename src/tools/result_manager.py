import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, TypeVar, Union
import csv


T = TypeVar("T")


class ResultFormat(Enum):
    JSON = "json"
    CSV = "csv"
    JSONL = "jsonl"
    MARKDOWN = "md"


class ResultStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass
class HypothesisResult:
    hypothesis_id: str
    title: str
    description: str
    hypothesis_type: str = "conceptual"
    source_gap_id: Optional[str] = None
    novelty_score: float = 0.0
    feasibility_score: float = 0.0
    logical_consistency_score: float = 0.0
    overall_score: float = 0.0
    status: str = "generated"
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    experimental_designs: List[Dict[str, Any]] = field(default_factory=list)
    validation_results: List[Dict[str, Any]] = field(default_factory=list)
    cross_domain_connections: List[Dict[str, Any]] = field(default_factory=list)
    supporting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "description": self.description,
            "hypothesis_type": self.hypothesis_type,
            "source_gap_id": self.source_gap_id,
            "novelty_score": self.novelty_score,
            "feasibility_score": self.feasibility_score,
            "logical_consistency_score": self.logical_consistency_score,
            "overall_score": self.overall_score,
            "status": self.status,
            "predictions": self.predictions,
            "experimental_designs": self.experimental_designs,
            "validation_results": self.validation_results,
            "cross_domain_connections": self.cross_domain_connections,
            "supporting_evidence": self.supporting_evidence,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisResult":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        else:
            created_at = datetime.now()

        updated_at = data.get("updated_at")
        if isinstance(updated_at, str):
            updated_at = datetime.fromisoformat(updated_at)
        else:
            updated_at = datetime.now()

        return cls(
            hypothesis_id=data.get("hypothesis_id", ""),
            title=data.get("title", ""),
            description=data.get("description", ""),
            hypothesis_type=data.get("hypothesis_type", "conceptual"),
            source_gap_id=data.get("source_gap_id"),
            novelty_score=data.get("novelty_score", 0.0),
            feasibility_score=data.get("feasibility_score", 0.0),
            logical_consistency_score=data.get("logical_consistency_score", 0.0),
            overall_score=data.get("overall_score", 0.0),
            status=data.get("status", "generated"),
            predictions=data.get("predictions", []),
            experimental_designs=data.get("experimental_designs", []),
            validation_results=data.get("validation_results", []),
            cross_domain_connections=data.get("cross_domain_connections", []),
            supporting_evidence=data.get("supporting_evidence", []),
            metadata=data.get("metadata", {}),
            created_at=created_at,
            updated_at=updated_at,
        )


@dataclass
class KnowledgeGapResult:
    gap_id: str
    description: str
    gap_type: str
    confidence: float = 0.0
    novelty_score: float = 0.0
    source_concepts: List[str] = field(default_factory=list)
    target_concepts: List[str] = field(default_factory=list)
    source_literatures: List[str] = field(default_factory=list)
    detection_method: str = "hybrid"
    supporting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "description": self.description,
            "gap_type": self.gap_type,
            "confidence": self.confidence,
            "novelty_score": self.novelty_score,
            "source_concepts": self.source_concepts,
            "target_concepts": self.target_concepts,
            "source_literatures": self.source_literatures,
            "detection_method": self.detection_method,
            "supporting_evidence": self.supporting_evidence,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeGapResult":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        else:
            created_at = datetime.now()

        return cls(
            gap_id=data.get("gap_id", ""),
            description=data.get("description", ""),
            gap_type=data.get("gap_type", "unknown"),
            confidence=data.get("confidence", 0.0),
            novelty_score=data.get("novelty_score", 0.0),
            source_concepts=data.get("source_concepts", []),
            target_concepts=data.get("target_concepts", []),
            source_literatures=data.get("source_literatures", []),
            detection_method=data.get("detection_method", "hybrid"),
            supporting_evidence=data.get("supporting_evidence", []),
            metadata=data.get("metadata", {}),
            created_at=created_at,
        )


@dataclass
class ExecutionSummary:
    run_id: str
    status: ResultStatus = ResultStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    total_literatures_processed: int = 0
    total_knowledge_gaps_detected: int = 0
    total_hypotheses_generated: int = 0
    total_validations_performed: int = 0
    hypotheses: List[HypothesisResult] = field(default_factory=list)
    knowledge_gaps: List[KnowledgeGapResult] = field(default_factory=list)
    error_count: int = 0
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    configuration: Dict[str, Any] = field(default_factory=dict)
    statistics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def execution_time_seconds(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "execution_time_seconds": self.execution_time_seconds,
            "total_literatures_processed": self.total_literatures_processed,
            "total_knowledge_gaps_detected": self.total_knowledge_gaps_detected,
            "total_hypotheses_generated": self.total_hypotheses_generated,
            "total_validations_performed": self.total_validations_performed,
            "hypotheses_count": len(self.hypotheses),
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "knowledge_gaps_count": len(self.knowledge_gaps),
            "knowledge_gaps": [g.to_dict() for g in self.knowledge_gaps],
            "error_count": self.error_count,
            "errors": self.errors,
            "warnings": self.warnings,
            "configuration": self.configuration,
            "statistics": self.statistics,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionSummary":
        start_time = data.get("start_time")
        if isinstance(start_time, str):
            start_time = datetime.fromisoformat(start_time)

        end_time = data.get("end_time")
        if isinstance(end_time, str):
            end_time = datetime.fromisoformat(end_time)

        status_str = data.get("status", "pending")
        try:
            status = ResultStatus(status_str)
        except ValueError:
            status = ResultStatus.PENDING

        return cls(
            run_id=data.get("run_id", ""),
            status=status,
            start_time=start_time,
            end_time=end_time,
            total_literatures_processed=data.get("total_literatures_processed", 0),
            total_knowledge_gaps_detected=data.get("total_knowledge_gaps_detected", 0),
            total_hypotheses_generated=data.get("total_hypotheses_generated", 0),
            total_validations_performed=data.get("total_validations_performed", 0),
            hypotheses=[HypothesisResult.from_dict(h) for h in data.get("hypotheses", [])],
            knowledge_gaps=[KnowledgeGapResult.from_dict(g) for g in data.get("knowledge_gaps", [])],
            error_count=data.get("error_count", 0),
            errors=data.get("errors", []),
            warnings=data.get("warnings", []),
            configuration=data.get("configuration", {}),
            statistics=data.get("statistics", {}),
            metadata=data.get("metadata", {}),
        )


class ResultManager:
    def __init__(
        self,
        output_directory: Union[str, Path],
        logger: Optional[Any] = None,
    ):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self._current_run: Optional[ExecutionSummary] = None

    def start_run(
        self,
        configuration: Optional[Dict[str, Any]] = None,
    ) -> str:
        from .utils import Utils

        run_id = Utils.generate_id("run")
        self._current_run = ExecutionSummary(
            run_id=run_id,
            status=ResultStatus.PROCESSING,
            start_time=datetime.now(),
            configuration=configuration or {},
        )

        if self.logger:
            self.logger.info(f"Started execution run: {run_id}")

        return run_id

    def end_run(
        self,
        status: ResultStatus = ResultStatus.COMPLETED,
        statistics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ExecutionSummary:
        if self._current_run is None:
            raise RuntimeError("No active run to end")

        self._current_run.status = status
        self._current_run.end_time = datetime.now()

        if statistics:
            self._current_run.statistics.update(statistics)
        if metadata:
            self._current_run.metadata.update(metadata)

        if self.logger:
            self.logger.info(
                f"Ended execution run: {self._current_run.run_id} "
                f"with status: {status.value}"
            )

        return self._current_run

    def add_hypothesis(self, hypothesis: HypothesisResult) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.hypotheses.append(hypothesis)
        self._current_run.total_hypotheses_generated = len(self._current_run.hypotheses)

    def add_knowledge_gap(self, gap: KnowledgeGapResult) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.knowledge_gaps.append(gap)
        self._current_run.total_knowledge_gaps_detected = len(self._current_run.knowledge_gaps)

    def add_error(self, error: Dict[str, Any]) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.errors.append(error)
        self._current_run.error_count = len(self._current_run.errors)

    def add_warning(self, warning: Dict[str, Any]) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.warnings.append(warning)

    def set_statistic(self, key: str, value: Any) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.statistics[key] = value

    def set_metadata(self, key: str, value: Any) -> None:
        if self._current_run is None:
            raise RuntimeError("No active run")

        self._current_run.metadata[key] = value

    def save_current_run(
        self,
        formats: Optional[List[ResultFormat]] = None,
        include_hypotheses: bool = True,
        include_gaps: bool = True,
    ) -> Dict[str, Path]:
        if self._current_run is None:
            raise RuntimeError("No active run to save")

        if formats is None:
            formats = [ResultFormat.JSON]

        saved_paths = {}
        run_id = self._current_run.run_id
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        run_dir = self.output_directory / f"run_{run_id}_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)

        for fmt in formats:
            if fmt == ResultFormat.JSON:
                path = self._save_json(self._current_run, run_dir, include_hypotheses, include_gaps)
                saved_paths["json"] = path
            elif fmt == ResultFormat.JSONL:
                path = self._save_jsonl(self._current_run, run_dir)
                saved_paths["jsonl"] = path
            elif fmt == ResultFormat.CSV:
                paths = self._save_csv(self._current_run, run_dir)
                saved_paths["csv"] = paths
            elif fmt == ResultFormat.MARKDOWN:
                path = self._save_markdown(self._current_run, run_dir)
                saved_paths["markdown"] = path

        if self.logger:
            self.logger.info(f"Saved run {run_id} to {run_dir}")

        return saved_paths

    def _save_json(
        self,
        summary: ExecutionSummary,
        run_dir: Path,
        include_hypotheses: bool,
        include_gaps: bool,
    ) -> Path:
        data = summary.to_dict()

        if not include_hypotheses:
            data["hypotheses"] = []
        if not include_gaps:
            data["knowledge_gaps"] = []

        file_path = run_dir / "execution_summary.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        return file_path

    def _save_jsonl(
        self,
        summary: ExecutionSummary,
        run_dir: Path,
    ) -> Path:
        file_path = run_dir / "hypotheses.jsonl"

        with open(file_path, "w", encoding="utf-8") as f:
            for hypothesis in summary.hypotheses:
                line = json.dumps(hypothesis.to_dict(), ensure_ascii=False, default=str)
                f.write(line + "\n")

        return file_path

    def _save_csv(
        self,
        summary: ExecutionSummary,
        run_dir: Path,
    ) -> Dict[str, Path]:
        paths = {}

        if summary.hypotheses:
            file_path = run_dir / "hypotheses.csv"
            with open(file_path, "w", encoding="utf-8", newline="") as f:
                first_hypothesis = summary.hypotheses[0]
                fieldnames = [
                    "hypothesis_id", "title", "hypothesis_type",
                    "novelty_score", "feasibility_score",
                    "logical_consistency_score", "overall_score",
                    "status", "description", "created_at"
                ]

                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()

                for h in summary.hypotheses:
                    writer.writerow(h.to_dict())

            paths["hypotheses"] = file_path

        if summary.knowledge_gaps:
            file_path = run_dir / "knowledge_gaps.csv"
            with open(file_path, "w", encoding="utf-8", newline="") as f:
                first_gap = summary.knowledge_gaps[0]
                fieldnames = [
                    "gap_id", "gap_type", "confidence",
                    "novelty_score", "description", "created_at"
                ]

                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()

                for g in summary.knowledge_gaps:
                    writer.writerow(g.to_dict())

            paths["knowledge_gaps"] = file_path

        return paths

    def _save_markdown(
        self,
        summary: ExecutionSummary,
        run_dir: Path,
    ) -> Path:
        file_path = run_dir / "report.md"

        lines = []
        lines.append(f"# Research Hypothesis Generation Report")
        lines.append(f"")
        lines.append(f"**Run ID**: {summary.run_id}")
        lines.append(f"**Status**: {summary.status.value}")
        if summary.start_time:
            lines.append(f"**Start Time**: {summary.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        if summary.end_time:
            lines.append(f"**End Time**: {summary.end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        if summary.execution_time_seconds:
            lines.append(f"**Execution Time**: {summary.execution_time_seconds:.2f} seconds")
        lines.append(f"")

        lines.append(f"## Summary Statistics")
        lines.append(f"")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Literatures Processed | {summary.total_literatures_processed} |")
        lines.append(f"| Knowledge Gaps Detected | {summary.total_knowledge_gaps_detected} |")
        lines.append(f"| Hypotheses Generated | {summary.total_hypotheses_generated} |")
        lines.append(f"| Validations Performed | {summary.total_validations_performed} |")
        lines.append(f"| Errors | {summary.error_count} |")
        lines.append(f"")

        if summary.hypotheses:
            lines.append(f"## Top Hypotheses")
            lines.append(f"")

            sorted_hypotheses = sorted(
                summary.hypotheses,
                key=lambda h: h.overall_score,
                reverse=True
            )

            for i, h in enumerate(sorted_hypotheses[:10], 1):
                lines.append(f"### Hypothesis {i}: {h.title}")
                lines.append(f"")
                lines.append(f"**ID**: {h.hypothesis_id}")
                lines.append(f"**Type**: {h.hypothesis_type}")
                lines.append(f"**Overall Score**: {h.overall_score:.3f}")
                lines.append(f"  - Novelty: {h.novelty_score:.3f}")
                lines.append(f"  - Feasibility: {h.feasibility_score:.3f}")
                lines.append(f"  - Logical Consistency: {h.logical_consistency_score:.3f}")
                lines.append(f"")
                lines.append(f"**Description**:")
                lines.append(f"")
                lines.append(f"{h.description}")
                lines.append(f"")

                if h.predictions:
                    lines.append(f"**Testable Predictions**:")
                    lines.append(f"")
                    for j, p in enumerate(h.predictions, 1):
                        lines.append(f"{j}. {p.get('statement', 'N/A')}")
                    lines.append(f"")

                if h.validation_results:
                    lines.append(f"**Validation Results**:")
                    lines.append(f"")
                    for j, v in enumerate(h.validation_results, 1):
                        status = v.get('status', 'unknown')
                        lines.append(f"{j}. Status: {status}")
                    lines.append(f"")

        if summary.errors:
            lines.append(f"## Errors")
            lines.append(f"")
            for i, err in enumerate(summary.errors, 1):
                lines.append(f"{i}. {err.get('message', 'Unknown error')}")
            lines.append(f"")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return file_path

    def load_run(self, file_path: Union[str, Path]) -> ExecutionSummary:
        file_path = Path(file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return ExecutionSummary.from_dict(data)

    def list_runs(self) -> List[Dict[str, Any]]:
        runs = []

        for item in self.output_directory.iterdir():
            if item.is_dir() and item.name.startswith("run_"):
                summary_file = item / "execution_summary.json"
                if summary_file.exists():
                    try:
                        summary = self.load_run(summary_file)
                        runs.append({
                            "run_id": summary.run_id,
                            "status": summary.status.value,
                            "start_time": summary.start_time,
                            "hypotheses_count": len(summary.hypotheses),
                            "gaps_count": len(summary.knowledge_gaps),
                            "directory": item,
                        })
                    except Exception:
                        continue

        runs.sort(key=lambda x: x["start_time"] or datetime.min, reverse=True)
        return runs

    def get_current_run(self) -> Optional[ExecutionSummary]:
        return self._current_run
