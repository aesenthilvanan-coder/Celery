"""FastAPI application."""

from __future__ import annotations

from fastapi import FastAPI

from api.routes import context, design, evaluate

app = FastAPI(title="Celery-Xeno API", version="0.1.0")
app.include_router(design.router)
app.include_router(evaluate.router)
app.include_router(context.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
