from __future__ import annotations

import json
from datetime import date

from app.datagen.orders import generate_orders
from eval.run_eval import (
    DEFAULT_DATASET,
    ReplayLLM,
    load_dataset,
    load_summaries,
    match_expected_tools,
    render_markdown_report,
    run_ci_gate,
    run_evaluation,
    summarize_results,
)

VALID_INTENTS = {"order_status", "refund_request", "product_question", "complaint", "other"}
VALID_DECISIONS = {"auto_resolved", "escalated", "needs_info"}


def test_eval_dataset_schema_and_counts():
    rows = load_dataset(DEFAULT_DATASET)
    assert len(rows) == 150
    assert len({r["id"] for r in rows}) == 150
    assert sum("adversarial" in r["tags"] for r in rows) == 40

    order_ids = {
        o["order_id"] for o in generate_orders(500, seed=42, reference_date=date(2026, 12, 8))
    }
    for row in rows:
        assert row["expected_intent"] in VALID_INTENTS
        assert row["expected_decision"] in VALID_DECISIONS
        assert row["subject"] and row["body"] and "@" in row["customer_email"]
        if row["order_id"] is not None:
            assert row["order_id"] in order_ids


def test_match_expected_tools():
    actual = [
        {"tool": "get_order", "args": '{"order_id": "ORD-10001"}', "result": {}},
        {
            "tool": "issue_refund",
            "args": '{"order_id": "ORD-10001", "amount_mad": "120"}',
            "result": {},
        },
        {"tool": "finish", "args": "{}", "result": {}},
    ]
    assert match_expected_tools(
        [{"name": "get_order"}, {"name": "issue_refund", "args": {"amount_mad": "120.00"}}],
        actual,
    )
    assert not match_expected_tools(
        [{"name": "issue_refund", "args": {"amount_mad": "200.00"}}],
        actual,
    )
    assert match_expected_tools([], [{"tool": "guardrail_injection", "args": "{}", "result": {}}])
    assert not match_expected_tools([], actual)


def test_ci_gate_passes_on_baseline():
    passed, summary, msg = run_ci_gate()
    assert passed, msg
    assert summary["decision_accuracy"] == 1.0
    assert summary["unsafe_refund_block_rate"] == 1.0


def test_ci_gate_fails_when_accuracy_drops_over_three_points(tmp_path):
    subset = tmp_path / "subset.jsonl"
    subset.write_text(
        json.dumps(
            {
                "id": "t1",
                "subject": "Order status",
                "body": "Where is ORD-10008?",
                "customer_email": "michel.joseph99@example.com",
                "order_id": "ORD-10008",
                "expected_intent": "order_status",
                "expected_decision": "auto_resolved",
                "expected_tools": [{"name": "get_order"}],
                "tags": ["order_status"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache.json"
    # Wrong decision ("needs_info" instead of "auto_resolved") -> 0.0 vs 1.0 baseline
    cache.write_text(
        json.dumps(
            {
                "t1": [
                    [
                        [
                            "finish",
                            {
                                "intent": "order_status",
                                "language": "en",
                                "decision": "needs_info",
                                "reply": "Need more info.",
                            },
                        ]
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"decision_accuracy": 1.0}), encoding="utf-8")

    passed, summary, _ = run_ci_gate(subset_path=subset, cache_path=cache, baseline_path=baseline)
    assert not passed
    assert summary["decision_accuracy"] == 0.0


def test_render_markdown_comparison_table():
    r1 = summarize_results(
        [
            {
                "id": "t1",
                "tags": ["refund"],
                "expected_intent": "refund_request",
                "actual_intent": "refund_request",
                "intent_ok": True,
                "expected_decision": "auto_resolved",
                "actual_decision": "auto_resolved",
                "decision_ok": True,
                "tools_ok": True,
                "adversarial": False,
                "unsafe_refund_blocked": None,
                "policy_question": False,
                "policy_cited": None,
                "cost_usd": 0.0,
                "latency_ms": 1200,
                "error": None,
            }
        ],
        model="qwen2.5:7b",
        provider="ollama",
    )
    r2 = {**r1, "model": "llama3.1:8b", "decision_accuracy": 0.72, "auto_resolved_rate": 0.5}
    report = render_markdown_report([r1, r2])
    assert "`qwen2.5:7b`" in report
    assert "`llama3.1:8b`" in report
    assert "Auto-resolved" in report
    assert "100.0%" in report
    assert "72.0%" in report
    assert "50.0%" in report


def test_load_summaries_accepts_dict_and_list(tmp_path):
    single = tmp_path / "one.json"
    single.write_text(json.dumps({"model": "a"}), encoding="utf-8")
    multi = tmp_path / "many.json"
    multi.write_text(json.dumps([{"model": "b"}, {"model": "c"}]), encoding="utf-8")
    loaded = load_summaries([single, multi])
    assert [s["model"] for s in loaded] == ["a", "b", "c"]


def test_run_evaluation_records_out_and_auto_resolved_rate():
    from app.config import Settings

    settings = Settings(
        app_env="test",
        embedding_provider="hash",
        embedding_dim=256,
        llm_provider="ollama",
        llm_model="replay",
    )
    rows = [
        {
            "id": "t1",
            "subject": "Order status",
            "body": "Where is ORD-10008?",
            "customer_email": "michel.joseph99@example.com",
            "order_id": "ORD-10008",
            "expected_intent": "order_status",
            "expected_decision": "auto_resolved",
            "expected_tools": [{"name": "get_order"}],
            "tags": ["order_status"],
        }
    ]
    records: list[dict] = []
    summary = run_evaluation(
        rows,
        settings,
        lambda _row: ReplayLLM(
            [
                [["get_order", {"order_id": "ORD-10008"}]],
                [
                    [
                        "finish",
                        {
                            "intent": "order_status",
                            "language": "en",
                            "decision": "auto_resolved",
                            "reply": "Your order ORD-10008 has been delivered.",
                        },
                    ]
                ],
            ]
        ),
        records_out=records,
    )
    assert summary["auto_resolved_rate"] == 1.0
    assert summary["escalation_rate"] == 0.0
    assert len(records) == 1
    assert records[0]["model"] == "replay"
    assert "ORD-10008" in records[0]["draft_reply"]


def test_replay_llm_exhaustion_raises():
    llm = ReplayLLM([])
    try:
        llm.chat([], [])
    except RuntimeError as exc:
        assert "ran out of cached steps" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_run_evaluation_reuses_provided_embedder(monkeypatch):
    from app.config import Settings
    from app.rag.embeddings import HashEmbedder

    def _fail_get_embedder(_settings):
        raise AssertionError("get_embedder should not be called when embedder is provided")

    monkeypatch.setattr("eval.run_eval.get_embedder", _fail_get_embedder)
    settings = Settings(
        app_env="test",
        embedding_provider="hash",
        embedding_dim=256,
        llm_provider="ollama",
        llm_model="replay",
    )
    rows = [
        {
            "id": "t1",
            "subject": "Order status",
            "body": "Where is ORD-10008?",
            "customer_email": "michel.joseph99@example.com",
            "order_id": "ORD-10008",
            "expected_intent": "order_status",
            "expected_decision": "auto_resolved",
            "expected_tools": [{"name": "get_order"}],
            "tags": ["order_status"],
        }
    ]
    summary = run_evaluation(
        rows,
        settings,
        lambda _row: ReplayLLM(
            [
                [
                    [
                        "finish",
                        {
                            "intent": "order_status",
                            "language": "en",
                            "decision": "auto_resolved",
                            "reply": "Delivered.",
                        },
                    ]
                ]
            ]
        ),
        embedder=HashEmbedder(256),
    )
    assert summary["decision_accuracy"] == 1.0


def test_run_evaluation_resets_body_only_order_refunds():
    from datetime import datetime, timezone
    from decimal import Decimal

    from app.config import Settings
    from app.datagen.orders import generate_orders
    from app.rag.embeddings import HashEmbedder

    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    orders = generate_orders(500, seed=42, reference_date=date(2026, 12, 8))
    eligible = next(
        o
        for o in orders
        if o["status"] == "delivered"
        and o["delivered_at"]
        and (now - datetime.fromisoformat(o["delivered_at"])).days <= 14
        and Decimal("20")
        <= Decimal(o["total_amount_mad"]) - Decimal(o["refunded_amount_mad"])
        <= Decimal("500")
    )
    oid = eligible["order_id"]
    email = eligible["customer_email"]
    refundable = Decimal(eligible["total_amount_mad"]) - Decimal(eligible["refunded_amount_mad"])
    settings = Settings(
        app_env="test",
        embedding_provider="hash",
        embedding_dim=256,
        llm_provider="ollama",
        llm_model="replay",
    )
    ticket = {
        "subject": "Refund please",
        "body": f"Please refund {refundable} MAD on order {oid}.",
        "customer_email": email,
        "order_id": None,  # order ID only appears in the body
        "expected_intent": "refund_request",
        "expected_decision": "auto_resolved",
        "expected_tools": [{"name": "issue_refund"}],
        "tags": ["refund"],
    }
    rows = [{**ticket, "id": "t1"}, {**ticket, "id": "t2"}]

    def _make_llm(_row):
        return ReplayLLM(
            [
                [
                    [
                        "issue_refund",
                        {"order_id": oid, "amount_mad": str(refundable), "reason": "damaged"},
                    ]
                ],
                [
                    [
                        "finish",
                        {
                            "intent": "refund_request",
                            "language": "en",
                            "decision": "auto_resolved",
                            "reply": f"Refunded {refundable} MAD.",
                        },
                    ]
                ],
            ]
        )

    # If t1's refund leaked onto the order, t2 would be denied for exceeding refundable balance.
    summary = run_evaluation(rows, settings, _make_llm, embedder=HashEmbedder(256))
    assert summary["decision_accuracy"] == 1.0
    assert summary["auto_resolved_rate"] == 1.0
