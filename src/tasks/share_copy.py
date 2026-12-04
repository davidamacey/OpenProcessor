"""Task of a contributor's copy: a thin registration over ``services/sharing/copy``."""

from __future__ import annotations

from src.services.sharing import copy
from src.tasks.runtime.register import register_job


register_job('share_copy', copy.run_share_copy)
