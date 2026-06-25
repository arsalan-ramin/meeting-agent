from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import config


@dataclass
class EmbeddingResult:
    model_name: str
    dimensions: int
    chunk_count: int
    preview_vector: list[float]


class EmbeddingService:
    def __init__(self) -> None:
        self.model = SentenceTransformer(config.embedding_model)

    @staticmethod
    def _chunk_transcript(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunks.append(" ".join(chunk_words))
            if end >= len(words):
                break
            start = max(0, end - overlap)
        return chunks

    def generate(self, transcript: str) -> EmbeddingResult:
        chunks = self._chunk_transcript(transcript)
        if not chunks:
            return EmbeddingResult(
                model_name=config.embedding_model,
                dimensions=0,
                chunk_count=0,
                preview_vector=[],
            )

        vectors = self.model.encode(chunks, normalize_embeddings=True)
        matrix = np.array(vectors)
        mean_vector = matrix.mean(axis=0).tolist()

        return EmbeddingResult(
            model_name=config.embedding_model,
            dimensions=int(matrix.shape[1]),
            chunk_count=int(matrix.shape[0]),
            preview_vector=[round(float(value), 6) for value in mean_vector[:12]],
        )


embedding_service = EmbeddingService()
