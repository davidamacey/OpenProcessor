"""``GET /curation/maintenance``: whether the install asks everyone to wait, and why.

Global (no project) and answered from the maintenance file, never from the database, so a screen can
show the restore's progress while the database is being swapped. It is one of the few routes ``offline``
still serves (``src/domain/maintenance.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.routers.curation.projects import global_router
from src.schemas.curation.backup import MaintenanceState
from src.utils.maintenance_state import read_state


if TYPE_CHECKING:
    from src.domain.maintenance import MaintenanceFile


def wire_state(file: MaintenanceFile) -> MaintenanceState:
    """The file model as the wire state (the two share their fields; a test keeps them equal)."""
    return MaintenanceState.model_validate(file.state.model_dump())


def current_state() -> MaintenanceState:
    """The wire state of this install now, at most a second old."""
    return wire_state(read_state())


@global_router.get('/maintenance', response_model=MaintenanceState)
async def maintenance_state() -> MaintenanceState:
    """The state in the file, at most a second old; ``off`` when there is no file."""
    return current_state()
