import hashlib
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


class Utils:
    @staticmethod
    def generate_id(prefix: str = "") -> str:
        unique_id = str(uuid.uuid4())[:8]
        return f"{prefix}_{unique_id}" if prefix else unique_id

    @staticmethod
    def hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\n+", "\n", text)
        text = text.strip()
        return text

    @staticmethod
    def extract_references(text: str) -> List[str]:
        reference_patterns = [
            r"\[\d+\]",
            r"\([A-Za-z]+ et al\., \d{4}\)",
            r"[A-Za-z]+ \(\d{4}\)",
        ]
        references = []
        for pattern in reference_patterns:
            matches = re.findall(pattern, text)
            references.extend(matches)
        return list(set(references))

    @staticmethod
    def cosine_similarity(
        vector1: Union[List[float], np.ndarray], vector2: Union[List[float], np.ndarray]
    ) -> float:
        if isinstance(vector1, list):
            vector1 = np.array(vector1)
        if isinstance(vector2, list):
            vector2 = np.array(vector2)

        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(vector1, vector2) / (norm1 * norm2))

    @staticmethod
    def normalize_scores(scores: List[float]) -> List[float]:
        if not scores:
            return []

        min_score = min(scores)
        max_score = max(scores)

        if min_score == max_score:
            return [1.0 for _ in scores]

        return [(score - min_score) / (max_score - min_score) for score in scores]

    @staticmethod
    def save_json(data: Any, filepath: Union[str, Path], indent: int = 2) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent, default=str)

    @staticmethod
    def load_json(filepath: Union[str, Path]) -> Any:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def timestamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    @staticmethod
    def timestamp_to_datetime(timestamp_str: str) -> Optional[datetime]:
        try:
            return datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
        except ValueError:
            return None

    @staticmethod
    def calculate_execution_time(start_time: float) -> float:
        return time.time() - start_time

    @staticmethod
    def chunk_text(
        text: str, chunk_size: int = 1000, chunk_overlap: int = 200
    ) -> List[str]:
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                last_period = text.rfind(".", start, end)
                if last_period != -1 and last_period > start:
                    end = last_period + 1

            chunk = text[start:end]
            chunks.append(chunk)

            start = end - chunk_overlap if end < len(text) else len(text)

        return chunks

    @staticmethod
    def extract_keywords(text: str, top_k: int = 10) -> List[str]:
        words = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
        word_freq = {}
        for word in words:
            if len(word.split()) >= 2:
                word_freq[word] = word_freq.get(word, 0) + 1

        sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [kw[0] for kw in sorted_keywords[:top_k]]

    @staticmethod
    def merge_dicts(dict1: Dict, dict2: Dict) -> Dict:
        result = dict1.copy()
        for key, value in dict2.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Utils.merge_dicts(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def validate_email(email: str) -> bool:
        pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
        return bool(re.match(pattern, email))

    @staticmethod
    def safe_eval(expression: str, safe_dict: Optional[Dict] = None) -> Any:
        if safe_dict is None:
            safe_dict = {"__builtins__": {}}

        try:
            return eval(expression, safe_dict)
        except Exception:
            return None
