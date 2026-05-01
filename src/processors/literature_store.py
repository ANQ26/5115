import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..tools import Logger, Utils
from .literature_processor import TextChunk, LiteratureSection
from .pdf_parser import PDFMetadata


@dataclass
class Literature:
    id: str
    metadata: PDFMetadata
    full_text: str
    text_chunks: List[TextChunk]
    sections: List[LiteratureSection]
    references: List[str]
    processed_at: str
    domain_tags: List[str] = field(default_factory=list)
    summary: Optional[str] = None
    key_findings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "metadata": asdict(self.metadata) if hasattr(self.metadata, "__dataclass_fields__") else self.metadata,
            "full_text": self.full_text,
            "text_chunks": [asdict(chunk) for chunk in self.text_chunks],
            "sections": [
                {
                    "section_number": s.section_number,
                    "section_title": s.section_title,
                    "content": s.content,
                    "text_chunks": [asdict(chunk) for chunk in s.text_chunks],
                }
                for s in self.sections
            ],
            "references": self.references,
            "processed_at": self.processed_at,
            "domain_tags": self.domain_tags,
            "summary": self.summary,
            "key_findings": self.key_findings,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Literature":
        metadata = PDFMetadata(**data.get("metadata", {}))

        text_chunks = [
            TextChunk(**chunk_data)
            for chunk_data in data.get("text_chunks", [])
        ]

        sections = [
            LiteratureSection(
                section_number=s.get("section_number", ""),
                section_title=s.get("section_title", ""),
                content=s.get("content", ""),
                text_chunks=[TextChunk(**chunk_data) for chunk_data in s.get("text_chunks", [])],
            )
            for s in data.get("sections", [])
        ]

        return cls(
            id=data.get("id", Utils.generate_id("lit")),
            metadata=metadata,
            full_text=data.get("full_text", ""),
            text_chunks=text_chunks,
            sections=sections,
            references=data.get("references", []),
            processed_at=data.get("processed_at", Utils.timestamp()),
            domain_tags=data.get("domain_tags", []),
            summary=data.get("summary"),
            key_findings=data.get("key_findings", []),
        )


class LiteratureStore:
    def __init__(
        self,
        storage_path: Optional[Union[str, Path]] = None,
        logger: Optional[Logger] = None,
    ):
        self.logger = logger or Logger()
        self.storage_path = Path(storage_path) if storage_path else None
        self._literatures: Dict[str, Literature] = {}

        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self._load_from_storage()

    def add(self, literature_data: Dict[str, Any]) -> Literature:
        literature = Literature.from_dict(literature_data)
        self._literatures[literature.id] = literature

        if self.storage_path:
            self._save_to_storage(literature)

        self.logger.info(f"Added literature: {literature.id}")
        return literature

    def add_batch(self, literatures_data: List[Dict[str, Any]]) -> List[Literature]:
        added = []
        for data in literatures_data:
            literature = self.add(data)
            added.append(literature)
        self.logger.info(f"Added {len(added)} literatures in batch")
        return added

    def get(self, literature_id: str) -> Optional[Literature]:
        return self._literatures.get(literature_id)

    def get_all(self) -> List[Literature]:
        return list(self._literatures.values())

    def get_by_domain(self, domain_tag: str) -> List[Literature]:
        return [
            lit for lit in self._literatures.values()
            if domain_tag in lit.domain_tags
        ]

    def get_by_author(self, author: str) -> List[Literature]:
        return [
            lit for lit in self._literatures.values()
            if any(author.lower() in a.lower() for a in lit.metadata.authors)
        ]

    def get_by_year(self, year: int) -> List[Literature]:
        return [
            lit for lit in self._literatures.values()
            if lit.metadata.year == year
        ]

    def search_by_keyword(self, keyword: str) -> List[Dict[str, Any]]:
        results = []
        keyword_lower = keyword.lower()

        for lit in self._literatures.values():
            if keyword_lower in lit.full_text.lower():
                matches = []
                for chunk in lit.text_chunks:
                    if keyword_lower in chunk.text.lower():
                        matches.append({
                            "chunk_id": chunk.id,
                            "text": chunk.text,
                            "chunk_index": chunk.chunk_index,
                        })

                results.append({
                    "literature_id": lit.id,
                    "title": lit.metadata.title,
                    "authors": lit.metadata.authors,
                    "year": lit.metadata.year,
                    "matching_chunks": matches,
                    "match_count": len(matches),
                })

        results.sort(key=lambda x: x["match_count"], reverse=True)
        return results

    def update(self, literature_id: str, updates: Dict[str, Any]) -> Optional[Literature]:
        literature = self._literatures.get(literature_id)
        if not literature:
            self.logger.warning(f"Literature not found: {literature_id}")
            return None

        for key, value in updates.items():
            if hasattr(literature, key):
                setattr(literature, key, value)

        if self.storage_path:
            self._save_to_storage(literature)

        self.logger.info(f"Updated literature: {literature_id}")
        return literature

    def delete(self, literature_id: str) -> bool:
        if literature_id not in self._literatures:
            return False

        del self._literatures[literature_id]

        if self.storage_path:
            file_path = self.storage_path / f"{literature_id}.json"
            if file_path.exists():
                file_path.unlink()

        self.logger.info(f"Deleted literature: {literature_id}")
        return True

    def get_statistics(self) -> Dict[str, Any]:
        literatures = self.get_all()

        if not literatures:
            return {
                "total_literatures": 0,
                "total_chunks": 0,
                "total_references": 0,
                "domains": {},
                "year_range": None,
            }

        years = [lit.metadata.year for lit in literatures if lit.metadata.year]
        domains = {}
        for lit in literatures:
            for tag in lit.domain_tags:
                domains[tag] = domains.get(tag, 0) + 1

        return {
            "total_literatures": len(literatures),
            "total_chunks": sum(len(lit.text_chunks) for lit in literatures),
            "total_references": sum(len(lit.references) for lit in literatures),
            "domains": domains,
            "year_range": {
                "min": min(years) if years else None,
                "max": max(years) if years else None,
            },
        }

    def _save_to_storage(self, literature: Literature) -> None:
        if not self.storage_path:
            return

        file_path = self.storage_path / f"{literature.id}.json"
        Utils.save_json(literature.to_dict(), file_path)

    def _load_from_storage(self) -> None:
        if not self.storage_path:
            return

        for file_path in self.storage_path.glob("*.json"):
            try:
                data = Utils.load_json(file_path)
                literature = Literature.from_dict(data)
                self._literatures[literature.id] = literature
            except Exception as e:
                self.logger.error(f"Failed to load {file_path}: {e}")

        self.logger.info(f"Loaded {len(self._literatures)} literatures from storage")
