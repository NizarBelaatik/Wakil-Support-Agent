from __future__ import annotations

from dataclasses import asdict

from sqlalchemy.orm import Session

from app.rag import store
from app.rag.embeddings import Embedder
from app.tools.schemas import PolicyHitOut, SearchPolicyInput, SearchPolicyOutput


def search_policy(
    session: Session, embedder: Embedder, payload: SearchPolicyInput
) -> SearchPolicyOutput:
    hits = store.search(session, embedder, payload.query, k=payload.k, lang=payload.lang)
    return SearchPolicyOutput(hits=[PolicyHitOut(**asdict(h)) for h in hits])
