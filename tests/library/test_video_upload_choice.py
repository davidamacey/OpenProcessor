"""The video choice a file asks for at upload (plan 13, card VC2b): narrowed from the library's, stored as the video's
own choice, refused when it breaks a rule or widens the library's."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _switch_sets import faces_switch

from src.core.exceptions import RequestRejectedError
from src.domain.content_ref import ContentRef
from src.domain.video_choice import (
    VIDEO_STAGES,
    VideoFacts,
    resolve_video_choice,
    stored_video_choice,
    stored_video_form,
)
from src.schemas.curation.processing import VideoChoiceBody
from src.services.library.video import upload_choice, uploads
from src.services.library.video.analyse_choice import ChoiceInputs
from src.services.library.video.register import Registered
from src.services.library.video.upload_choice import file_choice_document
from tests._fake_args import fake_session


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT,
    {DEFAULT: ('person', 'car'), 'plate_det': ('plate',)},
    frozenset(),
    pose_installed=False,
    segmenter_configured=False,
)
FULL = ChoiceInputs(
    stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
    faces_switch(True),
    FACTS,
)
LIBRARY_WITHOUT_OCR = ChoiceInputs(
    resolve_video_choice(
        stages=['detect', 'faces', 'embed_frame'], allowed=faces_switch(True), facts=FACTS
    ),
    faces_switch(True),
    FACTS,
)


def _stages(**on: bool) -> dict[str, bool]:
    base: dict[str, bool] = dict.fromkeys(VIDEO_STAGES, False)
    return {**base, **on}


def _on(document: dict[str, Any] | None) -> list[str] | None:
    return None if document is None else sorted(k for k, v in document['stages'].items() if v)


def _body(**kw: Any) -> VideoChoiceBody:
    return VideoChoiceBody.model_validate(kw)


def _refusal(body: VideoChoiceBody, inputs: ChoiceInputs = FULL) -> dict[str, Any]:
    with pytest.raises(RequestRejectedError) as refused:
        file_choice_document(body, inputs)
    assert refused.value.status_code == 422
    return refused.value.detail


def test_a_files_stages_narrow_the_librarys_and_keep_its_detector_and_interval() -> None:
    document = file_choice_document(_body(stages=_stages(detect=True, ocr=True)), FULL)
    assert _on(document) == ['detect', 'ocr']
    assert document['preset'] == 'custom'
    assert (document['detector'], document['classes'], document['sample_every_s']) == (
        None,
        [],
        2.0,
    )


def test_a_preset_equal_to_the_librarys_is_stored_under_its_name() -> None:
    assert file_choice_document(_body(preset='full'), FULL) == stored_video_form(FULL.library)


def test_a_stage_the_library_has_off_is_stage_not_in_choice() -> None:
    detail = _refusal(_body(stages=_stages(detect=True, ocr=True)), LIBRARY_WITHOUT_OCR)
    assert (detail['error'], detail['reason'], detail['stage']) == (
        'processing_invalid',
        'stage_not_in_choice',
        'ocr',
    )


@pytest.mark.parametrize(
    ('body', 'reason'),
    [
        ({'stages': _stages(detect=True), 'detector': 'no_such_model'}, 'model_missing'),
        ({'stages': _stages(detect=True), 'classes': ['giraffe']}, 'unknown_class'),
        ({'stages': _stages(pose=True)}, 'missing_dependency'),
    ],
)
def test_a_choice_that_breaks_a_rule_is_refused_not_trimmed(
    body: dict[str, Any], reason: str
) -> None:
    detail = _refusal(_body(**body))
    assert detail['error'] == 'processing_invalid'
    assert detail['reason'] == reason


def test_a_stated_detector_or_interval_that_differs_from_the_librarys_is_refused() -> None:
    for extra in (
        {'detector': 'plate_det'},
        {'sample_every_s': 5.0},
        {'keep_stills': True},
        {'classes': ['car']},
    ):
        detail = _refusal(_body(stages=_stages(detect=True), **extra))
        assert detail['reason'] == upload_choice.WIDENS, extra


def test_a_stated_value_equal_to_the_librarys_is_accepted() -> None:
    document = file_choice_document(
        _body(stages=_stages(detect=True), detector=DEFAULT, sample_every_s=2.0), FULL
    )
    assert _on(document) == ['detect']


@pytest.mark.asyncio
async def test_no_file_with_a_choice_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def never() -> Any:
        raise AssertionError('no read for files that follow the library')

    monkeypatch.setattr(upload_choice, 'async_session_factory', never)
    assert await upload_choice.requested_documents(uuid.uuid4(), [None, None]) == [None, None]


@pytest.mark.asyncio
async def test_the_library_is_read_once_for_all_the_files(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[int] = []

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    class Tx(Session):
        pass

    async def inputs(_s: Any, _p: Any) -> ChoiceInputs:
        reads.append(1)
        return FULL

    monkeypatch.setattr(upload_choice, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(upload_choice, 'project_tx', lambda _s, _p: Tx())
    monkeypatch.setattr(upload_choice, 'choice_inputs_or_refuse', inputs)
    got = await upload_choice.requested_documents(
        uuid.uuid4(),
        [_body(stages=_stages(detect=True)), None, _body(stages=_stages(ocr=True))],
    )
    assert reads == [1]
    assert [_on(d) for d in got] == [['detect'], None, ['ocr']]


@pytest.mark.asyncio
async def test_a_registered_video_stores_its_own_choice_through_the_one_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[tuple[list[int], Any]] = []

    async def set_requested(_s: Any, photos: Any, choice: Any) -> None:
        written.append((list(photos), choice))

    monkeypatch.setattr(uploads.video_frames, 'set_requested_choice', set_requested)
    own = {'preset': 'custom', 'stages': ['ocr']}
    content = ContentRef(size=1, imohash='a' * 32, sha256='b' * 64)
    videos = [
        uploads.LandedVideo('k1', 'a.mov', content, own),
        uploads.LandedVideo('k2', 'b.mov', content, None),
        uploads.LandedVideo('k3', 'c.mov', content, own),
        uploads.LandedVideo('k4', 'd.mov', content, own),
    ]
    answers = [
        Registered('k1', 'registered', photo_key=11),
        Registered('k2', 'registered', photo_key=12),
        Registered('k3', 'registered', photo_key=13),
        Registered('k4', 'duplicate', image_id='x'),
    ]
    await uploads._store_requested_choices(fake_session(), list(zip(videos, answers, strict=True)))
    assert written == [([11, 13], own)]
