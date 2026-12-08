"""Tasks of the XMP sidecar export: a thin registration over ``services/library/metadata``."""

from __future__ import annotations

from src.services.library.metadata import sidecars
from src.tasks.runtime.register import register_job


register_job('library_sidecar_export', sidecars.run_job)
