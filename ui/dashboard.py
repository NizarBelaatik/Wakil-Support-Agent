"""Wakil Operations Dashboard & Human Review Queue (one-file Streamlit app)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def _api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    resp = httpx.get(f"{API_URL}{path}", params=params, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


def _api_post(
    path: str,
    payload: dict[str, Any],
    auth: tuple[str, str] | None = None,
) -> Any:
    # Slightly above LLM.chat's 120s timeout so cold local-model loads do not time out in the UI.
    resp = httpx.post(f"{API_URL}{path}", json=payload, auth=auth, timeout=130.0)
    resp.raise_for_status()
    return resp.json()


def _verify_admin(username: str, password: str) -> bool:
    resp = httpx.get(f"{API_URL}/admin/me", auth=(username, password), timeout=10.0)
    return resp.status_code == 200


def _render_sidebar() -> None:
    st.sidebar.header("Admin Review Login")
    if st.session_state.get("admin_auth"):
        user = st.session_state["admin_auth"][0]
        st.sidebar.success(f"Signed in as `{user}`")
        if st.sidebar.button("Sign out", use_container_width=True):
            st.session_state.pop("admin_auth", None)
            st.rerun()
    else:
        with st.sidebar.form("admin_login_form"):
            username = st.text_input("Username", value="admin")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            try:
                if _verify_admin(username, password):
                    st.session_state["admin_auth"] = (username, password)
                    st.rerun()
                else:
                    st.sidebar.error("Invalid username or password.")
            except httpx.HTTPError as exc:
                st.sidebar.error(f"API unreachable: {exc}")

    st.sidebar.divider()
    st.sidebar.header("Submit Test Ticket")
    with st.sidebar.form("submit_ticket_form", clear_on_submit=True):
        subject = st.text_input("Subject", placeholder="Where is my order?")
        email = st.text_input("Customer email", placeholder="salma.idrissi@example.com")
        order_id = st.text_input("Order ID (optional)", placeholder="ORD-10001")
        body = st.text_area("Message", placeholder="Describe the issue...")
        send = st.form_submit_button("Send to Wakil", use_container_width=True)
    if send:
        payload: dict[str, Any] = {
            "subject": subject.strip(),
            "body": body.strip(),
            "customer_email": email.strip(),
            "channel": "form",
        }
        if order_id.strip():
            payload["order_id"] = order_id.strip()
        try:
            created = _api_post("/tickets", payload)
            st.sidebar.success(f"Ticket #{created['id']} → {created['status']}")
            if created.get("draft_reply"):
                st.sidebar.caption(created["draft_reply"])
        except httpx.HTTPStatusError as exc:
            st.sidebar.error(f"Rejected ({exc.response.status_code}): {exc.response.text}")
        except httpx.HTTPError as exc:
            st.sidebar.error(f"Request failed: {exc}")


def _render_metrics(metrics: dict[str, Any]) -> None:
    st.subheader("Overview")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Tickets", metrics["total_tickets"])
    c2.metric("Auto-resolved", f"{metrics['auto_resolved_rate'] * 100:.1f}%")
    c3.metric("Escalation rate", f"{metrics['escalation_rate'] * 100:.1f}%")
    c4.metric("Avg cost / ticket", f"${metrics['avg_cost_usd']:.5f}")
    c5.metric("p95 latency", f"{metrics['p95_latency_ms'] / 1000:.2f} s")
    c6.metric("Failed tool calls", metrics["failed_tool_calls"])

    col_chart, col_stats = st.columns([2, 1])
    with col_chart:
        st.caption("Decisions breakdown")
        st.bar_chart(metrics["decisions"])
    with col_stats:
        st.caption("Operations")
        st.write(f"- Total runs: **{metrics['total_runs']}**")
        st.write(f"- Total spend: **${metrics['total_cost_usd']:.5f}**")
        st.write(f"- Avg latency: **{metrics['avg_latency_ms']:.0f} ms**")
        st.write(f"- Failed runs: **{metrics['failed_runs']}**")
        st.write(f"- Pending escalations: **{metrics['pending_escalations']}**")
        st.write(f"- Reviewed escalations: **{metrics['reviewed_escalations']}**")


def _render_runs() -> None:
    st.subheader("Recent Agent Runs")
    decision_filter = st.selectbox(
        "Filter runs by decision",
        ["all", "auto_resolved", "escalated", "needs_info"],
    )
    params: dict[str, Any] = {"limit": 50}
    if decision_filter != "all":
        params["decision"] = decision_filter
    runs = _api_get("/runs", params=params)
    if not runs:
        st.info("No runs recorded yet.")
        return

    rows = [
        {
            "Run": r["id"],
            "Ticket": f"#{r['ticket_id']} {r['ticket_subject']}",
            "Model": f"{r['provider']}/{r['model']}",
            "Decision": r["decision"],
            "Intent": r["intent"] or "—",
            "Tools": ", ".join(c.get("tool", "?") for c in r["tool_calls"]) or "—",
            "Tokens": r["input_tokens"] + r["output_tokens"],
            "Cost ($)": round(r["cost_usd"], 5),
            "Latency (ms)": r["latency_ms"],
            "Error": r["error"] or "",
        }
        for r in runs
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_review_queue() -> None:
    st.subheader("Human Review Queue")
    status_filter = st.selectbox(
        "Filter escalations by status",
        ["pending", "approved", "edited", "rejected", "all"],
    )
    params: dict[str, Any] = {"limit": 50}
    if status_filter != "all":
        params["status"] = status_filter
    escalations = _api_get("/escalations", params=params)

    if not escalations:
        st.info(f"No {status_filter} escalations.")
        return

    admin_auth: tuple[str, str] | None = st.session_state.get("admin_auth")
    if status_filter in ("pending", "all") and not admin_auth:
        st.warning("Sign in with admin credentials in the sidebar to approve, edit, or reject.")

    for esc in escalations:
        title = (
            f"Escalation #{esc['id']} · Ticket #{esc['ticket_id']} "
            f"[{esc['category']}] — {esc['status'].upper()}"
        )
        with st.expander(title, expanded=(esc["status"] == "pending")):
            meta_cols = st.columns(4)
            meta_cols[0].write(f"**Customer:** `{esc['masked_customer_email']}`")
            meta_cols[1].write(f"**Order:** `{esc['ticket_order_id'] or '—'}`")
            meta_cols[2].write(f"**Intent:** `{esc['ticket_intent'] or '—'}`")
            meta_cols[3].write(f"**Lang:** `{esc['ticket_language'] or '—'}`")

            st.write(f"**Subject:** {esc['ticket_subject']}")
            st.write(esc["ticket_body"])
            st.caption(f"Escalation reason: {esc['reason']}")

            if esc["status"] == "pending":
                reply_key = f"reply_{esc['id']}"
                note_key = f"note_{esc['id']}"
                edited_reply = st.text_area(
                    "Draft / Final reply",
                    value=esc["draft_reply"] or "",
                    key=reply_key,
                    height=130,
                    disabled=(admin_auth is None),
                )
                note = st.text_input(
                    "Reviewer note (optional feedback)",
                    key=note_key,
                    disabled=(admin_auth is None),
                )
                if admin_auth:
                    b1, b2, b3 = st.columns(3)
                    if b1.button("Approve draft", key=f"app_{esc['id']}", use_container_width=True):
                        _submit_review(esc["id"], "approve", edited_reply, note, admin_auth)
                    if b2.button("Save edit", key=f"edit_{esc['id']}", use_container_width=True):
                        _submit_review(esc["id"], "edit", edited_reply, note, admin_auth)
                    if b3.button("Reject", key=f"rej_{esc['id']}", use_container_width=True):
                        _submit_review(esc["id"], "reject", None, note, admin_auth)
            else:
                st.write(
                    f"**Reviewed by:** `{esc['reviewed_by'] or '—'}` "
                    f"at `{esc['reviewed_at'] or '—'}`"
                )
                if esc["review_note"]:
                    st.write(f"**Reviewer note:** {esc['review_note']}")
                if esc["draft_reply"]:
                    st.text_area(
                        "Original agent draft",
                        value=esc["draft_reply"],
                        disabled=True,
                        key=f"orig_{esc['id']}",
                    )
                if esc["reviewed_reply"]:
                    st.text_area(
                        "Final reviewed reply",
                        value=esc["reviewed_reply"],
                        disabled=True,
                        key=f"rev_{esc['id']}",
                    )


def _submit_review(
    escalation_id: int,
    action: str,
    final_reply: str | None,
    note: str,
    auth: tuple[str, str],
) -> None:
    try:
        _api_post(
            f"/escalations/{escalation_id}/review",
            {"action": action, "final_reply": final_reply, "note": note or None},
            auth=auth,
        )
        st.success(f"Escalation #{escalation_id} marked {action}.")
        st.rerun()
    except httpx.HTTPStatusError as exc:
        st.error(f"Review failed ({exc.response.status_code}): {exc.response.text}")
    except httpx.HTTPError as exc:
        st.error(f"Request failed: {exc}")


def main() -> None:
    st.set_page_config(page_title="Wakil · Support Agent Dashboard", layout="wide")
    st.title("Wakil — Support Agent Monitor & Review Queue")
    st.caption(f"Connected to `{API_URL}`")

    _render_sidebar()

    try:
        metrics = _api_get("/metrics")
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach Wakil API at {API_URL}: {exc}")
        return

    _render_metrics(metrics)
    st.divider()
    _render_review_queue()
    st.divider()
    _render_runs()


if __name__ == "__main__":
    main()
