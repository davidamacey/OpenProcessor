"""The region stage's pause marker, shared by the API side and the workers.

It lives under ``src`` so that a module every worker image loads (the purge job reads the pause) never
imports ``scripts``: a worker image copies only the ``scripts/`` folders it runs.
"""

from __future__ import annotations

from typing import Final


REGION_STAGE_PAUSED_FLAG_NAME: Final = 'region_stage_paused.flag'
"""The file in a project's state directory whose presence pauses that project's region stage."""
