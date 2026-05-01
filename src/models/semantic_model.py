import numpy as np
from typing import Any, List, Optional, Union

from ..tools import Config, Logger, Utils


class SemanticModel:
    def __init__(
        self,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
    ):
        self.config = config or Config()
        self.logger = logger or Logger()
        self._embedding_model = None
        self._initialize_model()

    def _initialize_model(self) -> None:
        try:
            from langchain_openai import OpenAIEmbeddings

            self._embedding_model = OpenAIEmbeddings(
                model=self.config.embedding.model_name,
                api_key=self.config.embedding.api_key,
            )
            self.logger.info(
                f"Initialized OpenAI embeddings model: {self.config.embedding.model_name}"
            )
        except ImportError:
            self.logger.warning(
                "langchain-openai not installed. Using fallback embedding method."
            )
            self._embedding_model = None

    def embed_text(self, text: str) -> List[float]:
        if self._embedding_model:
            try:
                embedding = self._embedding_model.embed_query(text)
                return embedding
            except Exception as e:
                self.logger.error(f"Embedding failed: {e}")
                return self._fallback_embedding(text)
        else:
            return self._fallback_embedding(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self._embedding_model:
            try:
                embeddings = self._embedding_model.embed_documents(texts)
                return embeddings
            except Exception as e:
                self.logger.error(f"Batch embedding failed: {e}")
                return [self._fallback_embedding(text) for text in texts]
        else:
            return [self._fallback_embedding(text) for text in texts]

    def _fallback_embedding(self, text: str) -> List[float]:
        import hashlib

        words = text.lower().split()
        embedding_dim = self.config.embedding.dimension

        embedding = np.zeros(embedding_dim)
        for word in words:
            hash_val = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
            for i in range(embedding_dim):
                if (hash_val >> i) & 1:
                    embedding[i] += 1.0
                else:
                    embedding[i] -= 1.0

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding.tolist()

    def semantic_similarity(
        self, text1: str, text2: str
    ) -> float:
        embedding1 = self.embed_text(text1)
        embedding2 = self.embed_text(text2)
        return Utils.cosine_similarity(embedding1, embedding2)

    def semantic_similarity_batch(
        self, query: str, texts: List[str]
    ) -> List[float]:
        query_embedding = self.embed_text(query)
        text_embeddings = self.embed_texts(texts)

        similarities = [
            Utils.cosine_similarity(query_embedding, emb)
            for emb in text_embeddings
        ]
        return similarities

    def rank_by_similarity(
        self, query: str, candidates: List[Any], text_key: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        if text_key:
            texts = [c.get(text_key, "") if isinstance(c, dict) else str(c) for c in candidates]
        else:
            texts = [str(c) for c in candidates]

        similarities = self.semantic_similarity_batch(query, texts)

        ranked = []
        for i, (candidate, similarity) in enumerate(zip(candidates, similarities)):
            ranked.append({
                "index": i,
                "candidate": candidate,
                "similarity": similarity,
            })

        ranked.sort(key=lambda x: x["similarity"], reverse=True)
        return ranked

    def find_most_similar(
        self, query: str, candidates: List[Any], text_key: Optional[str] = None, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        ranked = self.rank_by_similarity(query, candidates, text_key)
        return ranked[:top_k]

    def cluster_by_semantics(
        self, texts: List[str], n_clusters: int = 5
    ) -> Dict[int, List[Dict[str, Any]]]:
        if len(texts) < n_clusters:
            n_clusters = len(texts)

        embeddings = self.embed_texts(texts)
        embeddings_array = np.array(embeddings)

        try:
            from sklearn.cluster import KMeans

            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings_array)

            clusters: Dict[int, List[Dict[str, Any]]] = {}
            for i, (text, label) in enumerate(zip(texts, labels)):
                if label not in clusters:
                    clusters[label] = []
                clusters[label].append({
                    "index": i,
                    "text": text,
                    "embedding": embeddings[i],
                })

            return clusters
        except ImportError:
            self.logger.warning("scikit-learn not installed. Cannot perform clustering.")
            return {0: [{"index": i, "text": t, "embedding": embeddings[i]} for i, t in enumerate(texts)]}

    def extract_themes(self, texts: List[str], max_themes: int = 10) -> List[Dict[str, Any]]:
        all_keywords = []
        for text in texts:
            keywords = Utils.extract_keywords(text, top_k=5)
            all_keywords.extend(keywords)

        keyword_freq = {}
        for kw in all_keywords:
            keyword_freq[kw] = keyword_freq.get(kw, 0) + 1

        sorted_keywords = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)

        themes = []
        for keyword, freq in sorted_keywords[:max_themes]:
            related_texts = [
                i for i, text in enumerate(texts)
                if keyword.lower() in text.lower()
            ]

            themes.append({
                "theme": keyword,
                "frequency": freq,
                "related_text_indices": related_texts,
                "coverage": len(related_texts) / len(texts) if texts else 0,
            })

        return themes
