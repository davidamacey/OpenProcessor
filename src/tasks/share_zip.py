"""The task of a link's zip: a thin registration over ``services/sharing/share_zip``."""

from __future__ import annotations

from src.services.sharing import share_zip
from src.tasks.runtime.register import register_job


register_job('share_zip', share_zip.run_share_zip)
