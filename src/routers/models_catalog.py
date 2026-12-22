"""``GET /models/catalog``: every model of the deployment, what it costs and whether it is on.

Administrators only (``src/routers/_access.py``). Models are turned on and off by
``PATCH /curation/admin/settings``, section ``models``.
"""

from __future__ import annotations

from fastapi import APIRouter

from src.schemas.model_catalog import ModelCatalogResponse
from src.services.models import model_catalog


router = APIRouter()


@router.get('/catalog', response_model=ModelCatalogResponse)
async def get_model_catalog() -> ModelCatalogResponse:
    """The models of the repository, the uploaded and promoted detectors of every project, the card they share and
    the words the Models screen shows. An engine that does not answer leaves its figures unknown
    (``engine_reachable`` is false); nothing is guessed."""
    return await model_catalog.catalog()
