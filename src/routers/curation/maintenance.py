"""``GET /curation/maintenance``: whether the install asks everyone to wait, and why.

Global (no project) and answered from the maintenance file, never from the database, so a screen can
show the restore's progress while the database is being swapped. It is one of the few routes ``offline``
still serves (``src/domain/maintenance.py``).
"""

from __future__ import annotations

from src.routers.curation.projects import global_router
from src.schemas.curation.backup import MaintenanceState
from src.utils.maintenance_state import read_state


@global_router.get('/maintenance', response_model=MaintenanceState)
async def maintenance_state() -> MaintenanceState:
    """The state in the file, at most a second old; ``off`` when there is no file."""
    return MaintenanceState.model_validate(read_state().state.model_dump())
