"""Dependency FastAPI bersama."""

from __future__ import annotations

from fastapi import Request

from .services.model_service import ModelService


def get_model_service(request: Request) -> ModelService:
    """Ambil ``ModelService`` yang dimuat saat startup."""
    return request.app.state.model_service
