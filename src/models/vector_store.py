import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..tools import Logger, Utils
from .semantic_model import SemanticModel


@dataclass
class VectorEntry:
    id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    literature_id: Optional[str] = None
    chunk_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "embedding": self.embedding,
            "metadata": self.metadata,
            "literature_id": self.literature_id,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorEntry":
        return cls(
            id=data.get("id", Utils.generate_id("vec")),
            text=data.get("text", ""),
            embedding=data.get("embedding", []),
            metadata=data.get("metadata", {}),
            literature_id=data.get("literature_id"),
            chunk_index=data.get("chunk_index"),
        )


class VectorStore:
    def __init__(
        self,
        semantic_model: Optional[SemanticModel] = None,
        storage_path: Optional[Union[str, Path]] = None,
        logger: Optional[Logger] = None,
    ):
        self.semantic_model = semantic_model or SemanticModel()
        self.logger = logger or Logger()
        self.storage_path = Path(storage_path) if storage_path else None
        self._entries: Dict[str, VectorEntry] = {}
        self._embeddings_matrix: Optional[np.ndarray] = None
        self._id_to_index: Dict[str, int] = {}

        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self._load_from_storage()

    def add(
        self,
        text: str,
        embedding: Optional[List[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        literature_id: Optional[str] = None,
        chunk_index: Optional[int] = None,
    ) -> VectorEntry:
        if embedding is None:
            embedding = self.semantic_model.embed_text(text)

        entry = VectorEntry(
            id=Utils.generate_id("vec"),
            text=text,
            embedding=embedding,
            metadata=metadata or {},
            literature_id=literature_id,
            chunk_index=chunk_index,
        )

        self._entries[entry.id] = entry
        self._invalidate_cache()

        if self.storage_path:
            self._save_to_storage(entry)

        self.logger.debug(f"Added vector entry: {entry.id}")
        return entry

    def add_batch(
        self,
        texts: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        literature_ids: Optional[List[Optional[str]]] = None,
        chunk_indices: Optional[List[Optional[int]]] = None,
    ) -> List[VectorEntry]:
        if embeddings is None:
            embeddings = self.semantic_model.embed_texts(texts)

        if metadatas is None:
            metadatas = [{} for _ in texts]

        if literature_ids is None:
            literature_ids = [None for _ in texts]

        if chunk_indices is None:
            chunk_indices = [None for _ in texts]

        entries = []
        for text, embedding, metadata, lit_id, chunk_idx in zip(
            texts, embeddings, metadatas, literature_ids, chunk_indices
        ):
            entry = self.add(
                text=text,
                embedding=embedding,
                metadata=metadata,
                literature_id=lit_id,
                chunk_index=chunk_idx,
            )
            entries.append(entry)

        self.logger.info(f"Added {len(entries)} vector entries in batch")
        return entries

    def get(self, entry_id: str) -> Optional[VectorEntry]:
        return self._entries.get(entry_id)

    def get_by_literature(self, literature_id: str) -> List[VectorEntry]:
        return [
            entry for entry in self._entries.values()
            if entry.literature_id == literature_id
        ]

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if not self._entries:
            return []

        query_embedding = self.semantic_model.embed_text(query)
        query_array = np.array(query_embedding)

        self._build_cache()

        if self._embeddings_matrix is None:
            return []

        similarities = np.dot(self._embeddings_matrix, query_array) / (
            np.linalg.norm(self._embeddings_matrix, axis=1) * np.linalg.norm(query_array)
        )

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            entry_id = [k for k, v in self._id_to_index.items() if v == idx][0]
            entry = self._entries[entry_id]

            if filter_metadata and not self._match_metadata(entry.metadata, filter_metadata):
                continue

            results.append({
                "entry_id": entry.id,
                "text": entry.text,
                "metadata": entry.metadata,
                "literature_id": entry.literature_id,
                "chunk_index": entry.chunk_index,
                "similarity": float(similarities[idx]),
            })

        return results

    def _match_metadata(
        self, entry_metadata: Dict[str, Any], filter_metadata: Dict[str, Any]
    ) -> bool:
        for key, value in filter_metadata.items():
            if key not in entry_metadata:
                return False
            if isinstance(value, list):
                if entry_metadata[key] not in value:
                    return False
            else:
                if entry_metadata[key] != value:
                    return False
        return True

    def _build_cache(self) -> None:
        if self._embeddings_matrix is not None and len(self._id_to_index) == len(self._entries):
            return

        if not self._entries:
            return

        embeddings = []
        self._id_to_index = {}

        for i, (entry_id, entry) in enumerate(self._entries.items()):
            embeddings.append(entry.embedding)
            self._id_to_index[entry_id] = i

        self._embeddings_matrix = np.array(embeddings)

    def _invalidate_cache(self) -> None:
        self._embeddings_matrix = None
        self._id_to_index = {}

    def delete(self, entry_id: str) -> bool:
        if entry_id not in self._entries:
            return False

        del self._entries[entry_id]
        self._invalidate_cache()

        if self.storage_path:
            file_path = self.storage_path / f"{entry_id}.json"
            if file_path.exists():
                file_path.unlink()

        self.logger.debug(f"Deleted vector entry: {entry_id}")
        return True

    def delete_by_literature(self, literature_id: str) -> int:
        entries_to_delete = [
            entry_id for entry_id, entry in self._entries.items()
            if entry.literature_id == literature_id
        ]

        count = 0
        for entry_id in entries_to_delete:
            if self.delete(entry_id):
                count += 1

        self.logger.info(f"Deleted {count} entries for literature: {literature_id}")
        return count

    def get_statistics(self) -> Dict[str, Any]:
        if not self._entries:
            return {
                "total_entries": 0,
                "total_literatures": 0,
                "embedding_dimension": None,
            }

        literature_ids = set()
        for entry in self._entries.values():
            if entry.literature_id:
                literature_ids.add(entry.literature_id)

        first_entry = next(iter(self._entries.values()))

        return {
            "total_entries": len(self._entries),
            "total_literatures": len(literature_ids),
            "embedding_dimension": len(first_entry.embedding) if first_entry.embedding else None,
        }

    def _save_to_storage(self, entry: VectorEntry) -> None:
        if not self.storage_path:
            return

        file_path = self.storage_path / f"{entry.id}.json"
        Utils.save_json(entry.to_dict(), file_path)

    def _load_from_storage(self) -> None:
        if not self.storage_path:
            return

        for file_path in self.storage_path.glob("*.json"):
            try:
                data = Utils.load_json(file_path)
                entry = VectorEntry.from_dict(data)
                self._entries[entry.id] = entry
            except Exception as e:
                self.logger.error(f"Failed to load vector entry {file_path}: {e}")

        self._invalidate_cache()
        self.logger.info(f"Loaded {len(self._entries)} vector entries from storage")
