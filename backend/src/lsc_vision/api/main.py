"""Punto de entrada para uvicorn: `uvicorn lsc_vision.api.main:app`."""

from lsc_vision.api.app import create_app

app = create_app()
