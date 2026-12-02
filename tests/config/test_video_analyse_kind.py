"""The job kind of the video analysis: its queue, limits, singleton scope and slice."""

from __future__ import annotations

from src.config.job_kinds import KINDS
from src.config.job_kinds.kind import VLM_REQUEST_TIMEOUT_S
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES


def test_the_kind_runs_on_the_analysis_queue_one_video_at_a_time_in_half_hour_slices() -> None:
    kind = KINDS['library_video_analyse']
    assert kind.queue == TaskQueues.MEDIA_ANALYSE
    assert (kind.project_scope, kind.exclusive_group, kind.exclusive_scope) == (
        'project',
        'library_video_analyse',
        'image_id',
    )
    assert (kind.pausable, kind.slice_s) == (True, 1_800)
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (2_400, 2_700, 6 * 3600)
    assert kind.slice_s is not None
    assert kind.soft_limit_s > kind.slice_s + VLM_REQUEST_TIMEOUT_S


def test_its_task_is_routed_to_the_analysis_queue() -> None:
    kind = KINDS['library_video_analyse']
    assert ROUTES[kind.task_name] == TaskQueues.MEDIA_ANALYSE
