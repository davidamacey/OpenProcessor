"""Guard (plan 13, cards VC1 and VC6): the default video choice states exactly what today's analysis runs.

``build_request`` (the engine's task statement) and ``still_plan`` (the photo-engine branches of each still) are
built from the choice a run resolves; for a library that never picks they must say what the job said before choices
existed, so the choice machinery changes nothing for it."""

from __future__ import annotations

import pytest
from _switch_sets import faces_switch
from _video_analyse_fakes import facts

from src.domain.video_analysis import SAMPLE_EVERY_S
from src.domain.video_choice import (
    VideoFacts,
    resolve_video_choice,
    still_branches,
    stored_video_choice,
)
from src.services.library import settings
from src.services.library.video import analyse_stills
from src.services.library.video.analyse_choice import ChoiceInputs, RunChoice, plan_for
from src.services.library.video.analyse_job import State, build_request


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT, {DEFAULT: ('person',)}, frozenset(), pose_installed=False, segmenter_configured=False
)


@pytest.fixture(autouse=True)
def _faces_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.delenv('OP_VIDEO_OBJECT_MODEL', raising=False)


def _plan(faces: bool) -> RunChoice:
    inputs = ChoiceInputs(
        stored_video_choice(None, allowed=faces_switch(faces), on=faces_switch(faces)),
        faces_switch(faces),
        FACTS,
    )
    plan = plan_for(inputs, facts())
    assert isinstance(plan, RunChoice)
    return plan


@pytest.mark.parametrize('faces', [True, False])
def test_the_default_choice_states_the_request_the_job_builds_today(faces: bool) -> None:
    """Today's request (plan 13 VC3): the deployment's detector on every class, faces by the switch, 2 s."""
    request = build_request(
        facts(),
        State(),
        path='a.mp4',
        priority='fresh',
        plan=_plan(faces),
        tasks_version=2,
        crop_encoder=None,
    )
    assert request.want_faces is faces
    assert request.sample_every_s == SAMPLE_EVERY_S
    assert (request.tasks_version, request.run_objects, request.object_model) == (2, True, DEFAULT)
    assert list(request.classes) == []
    assert request.start_s == 0.0


@pytest.mark.parametrize('faces', [True, False])
def test_the_default_choice_runs_the_branches_a_still_runs_today(faces: bool) -> None:
    """Today's still plan: the whole-frame vector, the text, the quality signals and, with faces on, the faces."""
    plan = _plan(faces)
    values = settings.LibraryValues(faces_enabled=faces)
    today = {'embed_frame', 'ocr', 'signals', *(['faces', 'face_embed'] if faces else [])}
    assert set(analyse_stills.still_plan(plan.choice, values).branches) == today
    assert set(still_branches(plan.choice)) == today


def test_the_preset_full_resolved_by_a_write_is_the_same_choice_as_no_document() -> None:
    written = resolve_video_choice(preset='full', allowed=faces_switch(True), facts=FACTS)
    assert written == stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True))
