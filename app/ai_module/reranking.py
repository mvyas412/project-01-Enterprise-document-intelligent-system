"""Cross-encoders that score passages in input order, on a zero-to-one scale."""
from math import exp, isfinite
from pathlib import Path
from threading import Lock
from typing import Protocol

import httpx

from app.config.config import Settings


class Reranker(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]: ...


class LocalCrossEncoder:
    def __init__(self, model: str, cache_dir: Path):
        self.model = model
        self.cache_dir = cache_dir
        self._encoder = None
        self._load_lock = Lock()

    def score(self, question: str, passages: list[str]) -> list[float]:
        with self._load_lock:
            if self._encoder is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._encoder = TextCrossEncoder(
                    model_name=self.model, cache_dir=str(self.cache_dir), threads=2,
                    providers=["CPUExecutionProvider"],
                )
        logits = self._encoder.rerank(question, passages, batch_size=8)
        return [
            1.0 / (1.0 + exp(-max(-60.0, min(logit, 60.0)))) if isfinite(logit) else float("nan")
            for logit in logits
        ]

    def truncated_passages(self, question: str, passages: list[str]) -> set[int]:
        """Return the input positions whose passage tokens were clipped during scoring."""
        from tokenizers import Tokenizer

        if self._encoder is None:
            return set()
        backend = self._encoder.model
        pairs = [(question, passage) for passage in passages]
        scored = backend.tokenize(pairs)
        overflowing = [i for i, encoding in enumerate(scored) if encoding.overflowing]
        if not overflowing:
            return set()

        # Keep the shared scoring tokenizer unchanged and distinguish passage loss from query-only overflow.
        tokenizer = Tokenizer.from_str(backend.tokenizer.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        full = tokenizer.encode_batch([pairs[i] for i in overflowing])
        return {
            i for i, encoding in zip(overflowing, full, strict=True)
            if scored[i].sequence_ids.count(1) < encoding.sequence_ids.count(1)
        }


class CohereReranker:
    def __init__(self, model: str, key: str, timeout: int):
        self.model = model
        self._key = key
        self.timeout = timeout

    def score(self, question: str, passages: list[str]) -> list[float]:
        response = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self.model, "query": question, "documents": passages},
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json()["results"]
        indexed_scores = {item["index"]: float(item["relevance_score"]) for item in results}
        if len(results) != len(passages) or indexed_scores.keys() != set(range(len(passages))):
            raise ValueError("The reranker did not return one score per candidate")
        return [indexed_scores[index] for index in range(len(passages))]


def create_reranker(settings: Settings) -> Reranker | None:
    model = settings.retrieval_reranker_model
    if settings.retrieval_reranker == "local":
        return LocalCrossEncoder(
            model or "Xenova/ms-marco-MiniLM-L-6-v2", settings.storage_root / "reranker_models",
        )
    if settings.retrieval_reranker == "cohere":
        return CohereReranker(model or "rerank-v5.0-pro", settings.cohere_api_key, settings.model_timeout_seconds)
    return None
