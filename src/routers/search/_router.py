"""Shared APIRouter for the /search endpoints.

Lives in its own module so each endpoint module can register routes on it
without importing the package ``__init__``. Every route reads the ``core`` library.
"""

from fastapi import APIRouter, Depends

from src.routers.core_binding import bind_core


router = APIRouter(
    prefix='/search',
    tags=['Visual Search'],
    dependencies=[Depends(bind_core)],
)
