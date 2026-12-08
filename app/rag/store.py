"""Index and search policy chunks.

Postgres: ordered by pgvector cosine distance (`<=>`) in SQL.
Other databases (SQLite in tests): cosine similarity in Python. The policy set is small.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import Float, Select, String, bindparam, cast, delete, select
from sqlalchemy.orm import Session

from app.db.models import PolicyChunk
from app.rag.chunking import Chunk
from app.rag.embeddings import Embedder


@dataclass(frozen=True)
class PolicyHit:
    section_id: str
    section_title: str
    lang: str
    source: str
    text: str
    score: float  # cosine similarity, higher is better


def index_chunks(session: Session, embedder: Embedder, chunks: list[Chunk]) -> int:
    """Replace the whole policy index with `chunks`. Returns the number indexed."""
    session.execute(delete(PolicyChunk))
    vectors = embedder.embed([c.text for c in chunks])
    session.add_all(
        PolicyChunk(
            source=c.source,
            lang=c.lang,
            section_id=c.section_id,
            section_title=c.section_title,
            text=c.text,
            embedding=v,
        )
        for c, v in zip(chunks, vectors, strict=True)
    )
    session.commit()
    return len(chunks)


def _to_hit(row: PolicyChunk, score: float) -> PolicyHit:
    return PolicyHit(
        section_id=row.section_id,
        section_title=row.section_title,
        lang=row.lang,
        source=row.source,
        text=row.text,
        score=round(float(score), 4),
    )


def pgvector_search_stmt(query_vec: list[float], k: int, lang: str | None) -> Select:
    """Top-k chunks by pgvector cosine distance (`<=>`). Postgres only."""
    from pgvector.sqlalchemy import Vector

    literal = "[" + ",".join(f"{x:.7f}" for x in query_vec) + "]"
    qvec = cast(bindparam("qvec", literal, type_=String), Vector(len(query_vec)))
    distance = PolicyChunk.embedding.op("<=>", return_type=Float)(qvec).label("distance")
    stmt = select(PolicyChunk, distance)
    if lang:
        stmt = stmt.where(PolicyChunk.lang == lang)
    return stmt.order_by(distance).limit(k)


def search(
    session: Session, embedder: Embedder, query: str, k: int = 4, lang: str | None = None
) -> list[PolicyHit]:
    query_vec = embedder.embed([query])[0]

    if session.get_bind().dialect.name == "postgresql":
        rows = session.execute(pgvector_search_stmt(query_vec, k, lang)).all()
        return [_to_hit(row, 1.0 - dist) for row, dist in rows]

    stmt = select(PolicyChunk)
    if lang:
        stmt = stmt.where(PolicyChunk.lang == lang)
    rows = list(session.scalars(stmt))
    if not rows:
        return []
    matrix = np.asarray([r.embedding for r in rows], dtype=np.float32)
    q = np.asarray(query_vec, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
    scores = matrix @ q / np.where(norms == 0, 1.0, norms)
    top = np.argsort(-scores)[:k]
    return [_to_hit(rows[i], scores[i]) for i in top]
