from __future__ import annotations


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/health/ready").json() == {"status": "ready"}


def test_create_and_get_ticket(client):
    payload = {
        "subject": "Where is my order?",
        "body": "I ordered a week ago and nothing has arrived.",
        "customer_email": "salma.idrissi@example.com",
        "order_id": "ORD-10001",
    }
    created = client.post("/tickets", json=payload)
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "auto_resolved"  # decision from the (fake) agent
    assert body["draft_reply"] == "Your order was delivered."
    assert body["order_id"] == "ORD-10001"

    fetched = client.get(f"/tickets/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["subject"] == payload["subject"]

    listed = client.get("/tickets").json()
    assert [t["id"] for t in listed] == [body["id"]]


def test_create_ticket_validation(client):
    bad = {"subject": "x", "body": "y", "customer_email": "not-an-email"}
    assert client.post("/tickets", json=bad).status_code == 422
    bad_order = {"subject": "x", "body": "y", "customer_email": "a@example.com", "order_id": "42"}
    assert client.post("/tickets", json=bad_order).status_code == 422
    extra = {"subject": "x", "body": "y", "customer_email": "a@example.com", "admin": True}
    assert client.post("/tickets", json=extra).status_code == 422


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_unknown_ticket_404(client):
    assert client.get("/tickets/999").status_code == 404
