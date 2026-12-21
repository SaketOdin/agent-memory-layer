"""ASGI entry point: ``uvicorn aml.main:app``."""

from __future__ import annotations

from aml.api import create_app
from aml.config import get_settings
from aml.container import build_container
from aml.observability import configure_logging

settings = get_settings()
configure_logging(settings.env)
app = create_app(build_container(settings))
