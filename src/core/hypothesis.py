from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from ..tools import Utils


class HypothesisStatus(Enum):
    DRAFT = "draft"
    PENDING_VALIDATION = "pending_validation"
    VALIDATED = "validated"
    REJECTED = "rejected"
    OPTIMIZED = "optimized"


class ValidationStatus(Enum):
    PASSED = "passed"
    FAILED = "failed"
    PENDING = "pending"
    PARTIAL = "partial"


@dataclass
class KnowledgeGap:
    id: str
    description: str
    gap_type: str
    source_concepts: List[str] = field(default_factory=list)
    target_concepts: List[str] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    literature_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    discovered_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "gap_type": self.gap_type,
            "source_concepts": self.source_concepts,
            "target_concepts": self.target_concepts,
            "evidence": self.evidence,
            "literature_ids": self.literature_ids,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "discovered_at": self.discovered_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeGap":
        return cls(
            id=data.get("id", Utils.generate_id("gap")),
            description=data.get("description", ""),
            gap_type=data.get("gap_type", "unknown"),
            source_concepts=data.get("source_concepts", []),
            target_concepts=data.get("target_concepts", []),
            evidence=data.get("evidence", []),
            literature_ids=data.get("literature_ids", []),
            confidence=data.get("confidence", 0.0),
            metadata=data.get("metadata", {}),
            discovered_at=data.get("discovered_at", Utils.timestamp()),
        )


@dataclass
class HypothesisValidation:
    id: str
    hypothesis_id: str
    validation_type: str
    status: ValidationStatus = ValidationStatus.PENDING
    score: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    validation_code: Optional[str] = None
    execution_output: Optional[str] = None
    error_message: Optional[str] = None
    execution_time: float = 0.0
    validator_notes: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    validated_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "hypothesis_id": self.hypothesis_id,
            "validation_type": self.validation_type,
            "status": self.status.value,
            "score": self.score,
            "details": self.details,
            "validation_code": self.validation_code,
            "execution_output": self.execution_output,
            "error_message": self.error_message,
            "execution_time": self.execution_time,
            "validator_notes": self.validator_notes,
            "metadata": self.metadata,
            "validated_at": self.validated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisValidation":
        status = data.get("status", "pending")
        if isinstance(status, str):
            status = ValidationStatus(status)

        return cls(
            id=data.get("id", Utils.generate_id("val")),
            hypothesis_id=data.get("hypothesis_id", ""),
            validation_type=data.get("validation_type", "unknown"),
            status=status,
            score=data.get("score", 0.0),
            details=data.get("details", {}),
            validation_code=data.get("validation_code"),
            execution_output=data.get("execution_output"),
            error_message=data.get("error_message"),
            execution_time=data.get("execution_time", 0.0),
            validator_notes=data.get("validator_notes"),
            metadata=data.get("metadata", {}),
            validated_at=data.get("validated_at", Utils.timestamp()),
        )


@dataclass
class Hypothesis:
    id: str
    title: str
    description: str
    status: HypothesisStatus = HypothesisStatus.DRAFT
    source_knowledge_gap_id: Optional[str] = None
    source_literature_ids: List[str] = field(default_factory=list)
    supporting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    contradicting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    validations: List[HypothesisValidation] = field(default_factory=list)
    novelty_score: float = 0.0
    feasibility_score: float = 0.0
    logical_consistency_score: float = 0.0
    overall_score: float = 0.0
    predictions: List[str] = field(default_factory=list)
    experiments: List[Dict[str, Any]] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())
    updated_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "source_knowledge_gap_id": self.source_knowledge_gap_id,
            "source_literature_ids": self.source_literature_ids,
            "supporting_evidence": self.supporting_evidence,
            "contradicting_evidence": self.contradicting_evidence,
            "validations": [v.to_dict() for v in self.validations],
            "novelty_score": self.novelty_score,
            "feasibility_score": self.feasibility_score,
            "logical_consistency_score": self.logical_consistency_score,
            "overall_score": self.overall_score,
            "predictions": self.predictions,
            "experiments": self.experiments,
            "tags": self.tags,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Hypothesis":
        status = data.get("status", "draft")
        if isinstance(status, str):
            status = HypothesisStatus(status)

        validations = [
            HypothesisValidation.from_dict(v)
            for v in data.get("validations", [])
        ]

        return cls(
            id=data.get("id", Utils.generate_id("hyp")),
            title=data.get("title", ""),
            description=data.get("description", ""),
            status=status,
            source_knowledge_gap_id=data.get("source_knowledge_gap_id"),
            source_literature_ids=data.get("source_literature_ids", []),
            supporting_evidence=data.get("supporting_evidence", []),
            contradicting_evidence=data.get("contradicting_evidence", []),
            validations=validations,
            novelty_score=data.get("novelty_score", 0.0),
            feasibility_score=data.get("feasibility_score", 0.0),
            logical_consistency_score=data.get("logical_consistency_score", 0.0),
            overall_score=data.get("overall_score", 0.0),
            predictions=data.get("predictions", []),
            experiments=data.get("experiments", []),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", Utils.timestamp()),
            updated_at=data.get("updated_at", Utils.timestamp()),
        )

    def calculate_overall_score(self) -> float:
        scores = []
        weights = []

        if self.novelty_score > 0:
            scores.append(self.novelty_score)
            weights.append(0.35)

        if self.feasibility_score > 0:
            scores.append(self.feasibility_score)
            weights.append(0.30)

        if self.logical_consistency_score > 0:
            scores.append(self.logical_consistency_score)
            weights.append(0.20)

        if self.validations:
            validation_scores = [v.score for v in self.validations if v.status == ValidationStatus.PASSED]
            if validation_scores:
                avg_validation = sum(validation_scores) / len(validation_scores)
                scores.append(avg_validation)
                weights.append(0.15)

        if not scores:
            self.overall_score = 0.0
            return 0.0

        total_weight = sum(weights)
        if total_weight == 0:
            self.overall_score = 0.0
            return 0.0

        normalized_weights = [w / total_weight for w in weights]
        self.overall_score = sum(s * w for s, w in zip(scores, normalized_weights))

        self.updated_at = Utils.timestamp()
        return self.overall_score

    def add_validation(self, validation: HypothesisValidation) -> None:
        self.validations.append(validation)

        if validation.status == ValidationStatus.PASSED:
            self.status = HypothesisStatus.VALIDATED
        elif validation.status == ValidationStatus.FAILED:
            if all(v.status == ValidationStatus.FAILED for v in self.validations):
                self.status = HypothesisStatus.REJECTED

        self.calculate_overall_score()

    def add_supporting_evidence(
        self, evidence: str, source: str, confidence: float = 0.8
    ) -> None:
        self.supporting_evidence.append({
            "evidence": evidence,
            "source": source,
            "confidence": confidence,
            "added_at": Utils.timestamp(),
        })
        self.updated_at = Utils.timestamp()

    def add_contradicting_evidence(
        self, evidence: str, source: str, confidence: float = 0.8
    ) -> None:
        self.contradicting_evidence.append({
            "evidence": evidence,
            "source": source,
            "confidence": confidence,
            "added_at": Utils.timestamp(),
        })
        self.updated_at = Utils.timestamp()

    def add_prediction(self, prediction: str) -> None:
        self.predictions.append(prediction)
        self.updated_at = Utils.timestamp()

    def add_experiment(
        self,
        name: str,
        description: str,
        expected_results: Optional[str] = None,
    ) -> None:
        self.experiments.append({
            "name": name,
            "description": description,
            "expected_results": expected_results,
            "status": "planned",
            "created_at": Utils.timestamp(),
        })
        self.updated_at = Utils.timestamp()
