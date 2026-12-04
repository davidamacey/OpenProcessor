"""The ``library_path_repair`` job: a thin registration over ``services/library/path_repair``."""

from __future__ import annotations

from src.services.library import path_repair
from src.tasks.runtime.register import register_job


register_job('library_path_repair', path_repair.run)
