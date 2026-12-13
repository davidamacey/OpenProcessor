"""The crop encoder a video analysis names (plan 14 section 4.8, TK11c): the library's crop encoder follows the
library, so the request carries its served model name and the engine makes the object tracks' vectors in its
space. A library with no video-track space, a run with no detector and an engine that takes no task statement
state none."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _switch_sets import faces_switch
from _video_analyse_fakes import FACTS, facts

from src.domain.video_choice import resolve_video_choice, stored_video_choice, stored_video_form
from src.services.library import settings
from src.services.library.video.analyse_choice import ChoiceInputs, RunChoice, plan_for
from src.services.library.video.analyse_job import State, build_request
from src.services.library.video.analyse_ports import track_crop_encoder


if TYPE_CHECKING:
    from src.clients._video_engine_pb import video_engine_v1_pb2 as pb


CROP = 'pe_crop_encoder'


def _plan(stages: list[str] | None = None) -> RunChoice:
    video = facts()
    if stages is not None:
        choice = resolve_video_choice(stages=stages, allowed=faces_switch(False), facts=FACTS)
        video = facts(requested_choice=stored_video_form(choice))
    inputs = ChoiceInputs(
        stored_video_choice(None, allowed=faces_switch(False), on=faces_switch(False)),
        faces_switch(False),
        FACTS,
    )
    plan = plan_for(inputs, video)
    assert isinstance(plan, RunChoice)
    return plan


def _request(plan: RunChoice, crop: str | None, tasks_version: int = 2) -> pb.AnalyseRequest:
    return build_request(
        facts(),
        State(),
        path='a.mp4',
        priority='fresh',
        plan=plan,
        tasks_version=tasks_version,
        crop_encoder=crop,
    )


def test_the_request_carries_the_libraries_crop_encoder_with_the_detector() -> None:
    request = _request(_plan(), CROP)
    assert request.run_objects is True
    assert request.crop_encoder == CROP


def test_a_library_with_no_crop_encoder_states_none() -> None:
    assert _request(_plan(), None).crop_encoder == ''


def test_a_run_with_no_detector_states_none_as_its_tracks_are_not_made() -> None:
    request = _request(_plan(['ocr']), CROP)
    assert request.run_objects is False
    assert request.crop_encoder == ''


def test_an_engine_that_takes_no_task_statement_is_told_none() -> None:
    assert _request(_plan(), CROP, tasks_version=0).crop_encoder == ''


@pytest.mark.parametrize(
    ('encoder', 'model'),
    [('pe', 'pe_crop_encoder'), ('mobileclip', 'mobileclip2_s2_image_encoder')],
)
def test_the_name_is_the_crop_model_of_the_libraries_encoder(encoder: str, model: str) -> None:
    values = settings.LibraryValues(encoder=encoder)
    assert track_crop_encoder(values, has_track_space=True) == model


def test_a_library_with_no_video_track_space_has_none() -> None:
    assert track_crop_encoder(settings.LibraryValues(encoder='pe'), has_track_space=False) is None
