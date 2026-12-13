"""Job kinds of the library's metadata (chapter 4): large edits, the keyword import, the report."""

from __future__ import annotations

from src.config.job_kinds.kind import JobKind
from src.config.queue import TaskQueues


KINDS: tuple[JobKind, ...] = (
    # A large edit or geotag: one operation written in chunks of 1,000, resumed on the same
    # operation after a kill. Overlapping edits serialise on the photo locks.
    JobKind(
        name='library_metadata_edit',
        task_name='op.library_metadata.edit',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        auto_resume=True,
    ),
    JobKind(
        name='library_gpx_geotag',
        task_name='op.library_metadata.gpx_geotag',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        auto_resume=True,
    ),
    # Keywords the files carry become keywords of the library; the beat starts it when a photo
    # above the stored mark exists.
    JobKind(
        name='library_keyword_import',
        task_name='op.library_metadata.keyword_import',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=30 * 60,
        hard_limit_s=35 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_keyword_import',
        auto_resume=True,
    ),
    # The photos of one camera body refolded under its clock, a chunk of 500 at a time by key; the events ledger of the
    # photos whose time moved is opened and the stack passes run on them. The idempotent refold makes the edit and its
    # undo the same job; one at a time per library, a kill resumes after the last chunk.
    JobKind(
        name='library_camera_clock_apply',
        task_name='op.library_metadata.camera_clock_apply',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_camera_clock_apply',
        auto_resume=True,
    ),
    # The report's result is the job's own result; the route starts it when the stored one is old.
    JobKind(
        name='library_metadata_report',
        task_name='op.library_metadata.report',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=10 * 60,
        hard_limit_s=12 * 60,
        max_queue_wait_s=60 * 60,
        exclusive_group='library_metadata_report',
    ),
    # The names files gave faces (Metadata Working Group regions) become people. Started after each
    # photo run of a library that reads them and by the people route; one at a time per library, a
    # kill or a pause resumes after the last page.
    JobKind(
        name='library_face_regions',
        task_name='op.library_metadata.face_regions',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_face_regions',
        auto_resume=True,
        pausable=True,
    ),
    # The video inside an Android motion photo becomes the photo's motion file once its range is checked
    # against the file. Started after each photo run and by nothing else: the work list is the ledger's,
    # so a backfill is the same job; one at a time per library, a kill or a pause resumes after the last page.
    JobKind(
        name='library_motion_photos',
        task_name='op.library_metadata.motion_photos',
        queue=TaskQueues.LIBRARY,
        project_scope='project',
        soft_limit_s=60 * 60,
        hard_limit_s=65 * 60,
        max_queue_wait_s=24 * 3600,
        exclusive_group='library_motion_photos',
        auto_resume=True,
        pausable=True,
    ),
)
