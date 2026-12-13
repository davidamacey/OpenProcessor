"""Tasks of the library's metadata jobs: a thin registration over ``services/library/metadata``."""

from __future__ import annotations

from src.services.library import camera_clocks
from src.services.library.metadata import (
    batch_edit,
    face_regions,
    geotag,
    keyword_import,
    motion_photos,
    report,
)
from src.tasks.runtime.register import register_job


register_job('library_metadata_edit', batch_edit.run_edit_job)
register_job('library_gpx_geotag', geotag.run_geotag_job)
register_job('library_keyword_import', keyword_import.run_job)
register_job('library_camera_clock_apply', camera_clocks.run_apply_job)
register_job('library_metadata_report', report.run_report_job)
register_job('library_face_regions', face_regions.run_job)
register_job('library_motion_photos', motion_photos.run_job)
