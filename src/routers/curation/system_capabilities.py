"""``GET {api_prefix}/system/capabilities``: the one document the screens read to hide or explain a
feature this deployment leaves off (deployment profiles plan, section 8)."""

from __future__ import annotations

from src.routers.curation.projects import global_router
from src.schemas.curation.system_capabilities import SystemCapabilities
from src.services.system_capabilities import system_capabilities


@global_router.get('/system/capabilities', response_model=SystemCapabilities)
async def global_system_capabilities() -> SystemCapabilities:
    """The footprint, the installed tiers, the card and one row per feature: `available`, the
    closed `reason` it is off and the sentence to show. Always 200."""
    return await system_capabilities()
