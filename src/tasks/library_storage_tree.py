"""The readable folder tree build: a thin registration over ``services/library/storage_tree``."""

from __future__ import annotations

from src.services.library import storage_tree
from src.tasks.runtime.register import register_job


register_job('library_storage_tree', storage_tree.run_build_job)
