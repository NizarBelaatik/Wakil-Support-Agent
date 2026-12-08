from __future__ import annotations

from fastapi import FastAPI

from app import __version__
from app.api.routes import health, tickets


def create_app() -> FastAPI:
    app = FastAPI(
        title="Wakil",
        version=__version__,
        description="Customer support agent with evaluation, guardrails and monitoring.",
    )
    app.include_router(health.router)
    app.include_router(tickets.router)
    return app


app = create_app()
