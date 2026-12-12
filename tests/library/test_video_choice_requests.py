"""Guard (plan 13, card VC1): the default video choice states exactly what today's analysis runs.

``build_request`` (the engine's task statement) and ``still_plan`` (the photo-engine branches of each still) are the
code the job runs today; the default choice's :func:`~src.domain.video_choice.engine_tasks` and
:func:`~src.domain.video_choice.still_branches` must say the same, so the choice machinery changes nothing for a
library that never picks."""

from __future__ import annotations

import pytest
from _video_analyse_fakes import facts

from src.clients import video_engine as engine_client
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.domain.video_choice import (
    VideoFacts,
    engine_tasks,
    resolve_video_choice,
    still_branches,
    stored_video_choice,
)
from src.services.library import settings
from src.services.library.video import analyse_stills
from src.services.library.video.analyse_job import State, build_request


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT, {DEFAULT: ('person',)}, frozenset(), pose_installed=False, segmenter_configured=False
)


@pytest.fixture(autouse=True)
def _faces_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.delenv('OP_VIDEO_OBJECT_MODEL', raising=False)


@pytest.mark.parametrize('faces', [True, False])
def test_the_default_choice_states_the_request_the_job_builds_today(faces: bool) -> None:
    choice = stored_video_choice(None, library_faces=faces, faces_allowed=faces)
    tasks = engine_tasks(choice, default_detector=engine_client.video_object_model())
    request = build_request(
        facts(), State(), path='a.mp4', priority='fresh', faces=faces, tasks_version=2
    )
    assert request.want_faces is tasks.faces is faces
    assert request.sample_every_s == tasks.sample_every_s == SAMPLE_EVERY_S
    assert request.object_model == tasks.object_model == DEFAULT
    assert request.run_objects is (tasks.object_model is not None)
    assert tuple(request.classes) == tasks.classes == ()


@pytest.mark.parametrize('faces', [True, False])
def test_the_default_choice_runs_the_branches_a_still_runs_today(faces: bool) -> None:
    choice = stored_video_choice(None, library_faces=faces, faces_allowed=faces)
    values = settings.LibraryValues(faces_enabled=faces)
    assert set(analyse_stills.still_plan(values).branches) == set(still_branches(choice))


def test_the_preset_full_resolved_by_a_write_is_the_same_choice_as_no_document() -> None:
    written = resolve_video_choice(preset='full', faces_allowed=True, facts=FACTS)
    assert written == stored_video_choice(None, library_faces=True, faces_allowed=True)
