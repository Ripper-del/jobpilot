"""Vector stores for fact chunks: in-memory (tests) and PostgreSQL + pgvector."""
from __future__ import annotations

import math
from typing import Protocol

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..db import FactChunkRow
from ..models import FactChunk, Hit


class VectorStore(Protocol):
    def replace_all(self, chunks: list[FactChunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[Hit]: ...

    def chunks(self) -> list[FactChunk]: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryStore:
    def __init__(self) -> None:
        self._chunks: list[FactChunk] = []
        self._vectors: list[list[float]] = []

    def replace_all(self, chunks: list[FactChunk], vectors: list[list[float]]) -> None:
        self._chunks, self._vectors = list(chunks), list(vectors)

    def search(self, vector: list[float], k: int) -> list[Hit]:
        scored = [Hit(chunk=c, score=_cosine(vector, v)) for c, v in zip(self._chunks, self._vectors)]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def chunks(self) -> list[FactChunk]:
        return list(self._chunks)


class PgVectorStore:
    """Cosine search in PostgreSQL with the pgvector `<=>` operator."""

    def __init__(self, session: Session):
        self.session = session

    def replace_all(self, chunks: list[FactChunk], vectors: list[list[float]]) -> None:
        self.session.execute(text("DELETE FROM fact_chunks"))
        for c, v in zip(chunks, vectors):
            self.session.add(FactChunkRow(id=c.id, section=c.section, status=c.status,
                                          text=c.text, embedding=v))
        self.session.commit()

    def search(self, vector: list[float], k: int) -> list[Hit]:
        distance = FactChunkRow.embedding.cosine_distance(vector)
        rows = self.session.execute(
            select(FactChunkRow, distance.label("distance")).order_by(distance).limit(k)
        ).all()
        return [Hit(chunk=self._to_chunk(r[0]), score=1.0 - float(r[1])) for r in rows]

    def chunks(self) -> list[FactChunk]:
        rows = self.session.execute(select(FactChunkRow).order_by(FactChunkRow.id)).scalars().all()
        return [self._to_chunk(r) for r in rows]

    @staticmethod
    def _to_chunk(row: FactChunkRow) -> FactChunk:
        return FactChunk(id=row.id, section=row.section, status=row.status, text=row.text)
