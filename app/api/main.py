from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app import __version__
from app.api.routes import dashboard, health, tickets


def create_app() -> FastAPI:
    app = FastAPI(
        title="Wakil",
        version=__version__,
        description="Customer support agent with evaluation, guardrails and monitoring.",
    )
    app.include_router(health.router)
    app.include_router(tickets.router)
    app.include_router(dashboard.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


app = create_app()
