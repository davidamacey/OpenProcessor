"""The VLM state a route serves is refreshed or the route says it could not be."""

from __future__ import annotations

from src.core.logging import get_logger
from src.routers.curation._api_error import api_error
from src.services.config_store import ConfigStoreUnavailableError
from src.services.labeling.vlm_endpoints import refresh_vlm_state


logger = get_logger(__name__)


async def refreshed_vlm_state() -> None:
    """Bring this process's VLM registry and the bound project's activation up to date.

    An unreadable config store is 503 ``config_store_unavailable`` (logged), never the stale snapshot
    served as current. Any other failure, an unbound project included, is a bug and surfaces."""
    try:
        await refresh_vlm_state()
    except ConfigStoreUnavailableError as exc:
        logger.warning('vlm_state_refresh_unavailable', error=str(exc))
        raise api_error(503, 'config_store_unavailable', str(exc)) from exc
