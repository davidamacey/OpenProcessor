"""Tasks of the library source scan: a thin registration over ``services/library/metadata``."""

from __future__ import annotations

from src.services.library.metadata import scan
from src.tasks.runtime.register import register_job


register_job('library_metadata_scan', scan.run)
