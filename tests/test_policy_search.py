from __future__ import annotations

from app.config import get_settings
from app.rag.chunking import chunk_markdown, load_policy_chunks
from app.rag.store import index_chunks
from app.tools import search_policy
from app.tools.schemas import SearchPolicyInput

SAMPLE = """# Title

> intro that is not part of any section

## 1. Scope

Covers everything.

## 5. Refunds

General refund rules.

### 5.2 Automatic refunds
Up to 500 MAD within 14 days.

### 5.3 Manager review
Everything else.
"""


def test_chunk_markdown_sections_and_ids():
    chunks = chunk_markdown(SAMPLE, "policy_en.md", "en")
    assert [c.section_id for c in chunks] == ["1", "5", "5.2", "5.3"]
    assert chunks[2].section_title == "Refunds > Automatic refunds"
    assert chunks[2].text.startswith("Refunds > Automatic refunds\n")
    assert "intro" not in " ".join(c.text for c in chunks)


def test_real_policies_parse_in_both_languages():
    chunks = load_policy_chunks(get_settings().policies_dir)
    langs = {c.lang for c in chunks}
    assert langs == {"en", "fr"}
    en_ids = {c.section_id for c in chunks if c.lang == "en"}
    fr_ids = {c.section_id for c in chunks if c.lang == "fr"}
    assert en_ids == fr_ids, "EN and FR policies must have the same section numbers"
    assert "5.2" in en_ids


def test_search_policy_finds_refund_rule(session, embedder):
    index_chunks(session, embedder, load_policy_chunks(get_settings().policies_dir))
    out = search_policy(
        session,
        embedder,
        SearchPolicyInput(
            query="can support approve automatic refunds without a manager", lang="en"
        ),
    )
    assert out.hits, "expected at least one hit"
    assert "5.2" in [h.section_id for h in out.hits[:3]]
    assert all(h.lang == "en" for h in out.hits)


def test_search_policy_french(session, embedder):
    index_chunks(session, embedder, load_policy_chunks(get_settings().policies_dir))
    out = search_policy(
        session, embedder, SearchPolicyInput(query="frais de livraison gratuite", lang="fr", k=2)
    )
    assert out.hits[0].section_id == "3.2"
    assert len(out.hits) == 2


def test_pgvector_query_compiles_for_postgres():
    """Catches Postgres-only query bugs offline; the real run is in tests/integration."""
    from sqlalchemy.dialects import postgresql

    from app.rag.store import pgvector_search_stmt

    stmt = pgvector_search_stmt([0.5, -0.25, 0.0], k=3, lang="en")
    sql = str(stmt.compile(dialect=postgresql.psycopg.dialect()))
    assert "policy_chunks.embedding <=> CAST(" in sql
    assert "AS VECTOR(3))" in sql
    assert "ORDER BY distance" in sql
    assert "policy_chunks.lang =" in sql
