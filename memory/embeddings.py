from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
from typing import Any, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)


class EmbeddingEngine:
    def __init__(self, model_name: str, cache_size: int = 1024) -> None:
        self.model_name = model_name
        self.cache_size = cache_size
        self._model: Any | None = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for embeddings. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc
        self._model = SentenceTransformer(self.model_name)
        LOGGER.info("Loaded embedding model: %s", self.model_name)
        return self._model

    def preload(self) -> None:
        self._ensure_model()

    def _cache_key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _store_cache(self, key: str, embedding: np.ndarray) -> None:
        self._cache[key] = embedding
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [text.strip() if text.strip() else "[empty]" for text in texts]
        vectors: list[np.ndarray | None] = [None] * len(cleaned)
        missing_texts: list[str] = []
        missing_indexes: list[int] = []
        missing_keys: list[str] = []

        for idx, text in enumerate(cleaned):
            key = self._cache_key(text)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                vectors[idx] = cached
                continue
            missing_indexes.append(idx)
            missing_texts.append(text)
            missing_keys.append(key)

        if missing_texts:
            model = self._ensure_model()
            new_vectors = model.encode(
                missing_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for idx, key, vector in zip(missing_indexes, missing_keys, new_vectors):
                vector_array = vector.astype(np.float32)
                self._store_cache(key, vector_array)
                vectors[idx] = vector_array

        output: list[list[float]] = []
        for vector in vectors:
            if vector is None:
                raise RuntimeError("Embedding generation failed for one or more texts.")
            output.append(vector.tolist())
        return output

    def embed_one(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

