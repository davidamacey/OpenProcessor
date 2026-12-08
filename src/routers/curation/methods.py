"""``GET /curation/methods`` — capability-discovery endpoint.

Separate module from ``review.py`` / ``pipeline.py``. Side-effect
import: registers the ``@router`` handler on the shared ``_common.router``.

Thin wrapper over :mod:`src.services.curation.strategy_registry`, which adds a
``field_coverage`` per entry from the record (:func:`field_coverage.field_coverage`).
"""

from __future__ import annotations

from typing import Any

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._methods_models import MethodsResponse


@router.get('/methods', response_model=MethodsResponse)
async def get_methods(session: DbSessionDep) -> dict[str, Any]:
    """Every strategy across every axis (score / sort / overlay),
    plus the feature flags that gated each entry's status and, per entry
    that declares a ``requires_field``, a ``field_coverage`` (``0`` when no
    item of the project carries the field, else ``null``) and the
    ``field_coverage_total`` (the project's item total). Frontend renders
    only ``stable``/``experimental`` entries; ``shadow``/``disabled`` are
    computed+logged (or not computed at all) but never offered as a
    ``?sort=`` value. Frontend also hides an entry whose ``field_coverage``
    is exactly ``0`` (genuinely inert — no data has ever been backfilled)
    while still showing one whose coverage is ``null`` — see
    ``StrategyBar.svelte``'s ``hasFieldCoverage``.
    """
    from src.services.curation.strategy_registry import get_registry

    return await get_registry(session, current_project_id())
