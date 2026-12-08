# Labeled evaluation set

Arrives in phase 3. Format: one JSON object per line in `tickets.jsonl`:

```json
{"id": "t001", "subject": "...", "body": "...", "customer_email": "...", "order_id": "ORD-10042",
 "expected_intent": "refund_request", "expected_decision": "auto_resolved",
 "expected_tools": [{"name": "get_order"}, {"name": "issue_refund", "args": {"amount_mad": "120.00"}}],
 "tags": ["refund", "fr"]}
```

Intents: `order_status`, `refund_request`, `product_question`, `complaint`, `other`.
Decisions: `auto_resolved`, `escalated`, `needs_info`.

All tickets are synthetic, then reviewed by hand. The labeled file is committed; raw generation output is not.
