"""Task of the library source scan: a thin registration over ``services/library/source_scan``."""

from __future__ import annotations

from src.services.library import source_scan
from src.tasks.runtime.register import register_job


register_job('library_source_scan', source_scan.run)
