"""Which tasks one analysis run of a video runs (``analyse_choice.resolve_run``): the choice is resolved before
anything is stored, a run already started keeps its own, and every way the choice cannot run is a refusal with a
re-openable code. Reads are replaced by a recorder (no database, no engine)."""

from __future__ import annotations

from typing import Any

import pytest
from _switch_sets import faces_switch
from _video_analyse_fakes import facts

from src.domain.stage_choice import ChoiceError
from src.domain.video_choice import (
    VideoFacts,
    resolve_video_choice,
    stored_video_choice,
    stored_video_form,
)
from src.services.curation.ingest_detector import IngestProfileUnresolvedError
from src.services.curation.processing_store import StoredChoiceInvalidError
from src.services.curation.video_processing_facts import ModelUnreadableError
from src.services.library.video.analyse_choice import (
    ChoiceInputs,
    Refusal,
    RunChoice,
    resolve_run,
    starts_from_zero,
)


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT,
    {DEFAULT: ('person', 'car', 'traffic light'), 'plate_det': ('plate',)},
    frozenset(),
    pose_installed=False,
    segmenter_configured=False,
)


class Reads:
    def __init__(self, library: Any = None, *, faces: bool = False, error: Exception | None = None):
        self.library = library or stored_video_choice(
            None, allowed=faces_switch(faces), on=faces_switch(faces)
        )
        self.faces, self.error = faces, error

    async def choice_inputs(self) -> ChoiceInputs:
        if self.error is not None:
            raise self.error
        return ChoiceInputs(self.library, faces_switch(self.faces), FACTS)


def _choice(**kw: Any) -> Any:
    return resolve_video_choice(allowed=faces_switch(False), facts=FACTS, **kw)


@pytest.mark.asyncio
async def test_a_first_run_runs_the_library_choice_and_records_it() -> None:
    run = await resolve_run(Reads(), facts())
    assert isinstance(run, RunChoice)
    assert run.tasks.object_model == DEFAULT
    assert run.choice.stages == {'detect', 'embed_frame', 'ocr'}
    assert run.record['detector'] is None
    assert run.record['sample_every_s'] == 2.0


@pytest.mark.asyncio
async def test_the_classes_go_to_the_engine_as_the_detectors_own_labels() -> None:
    library = _choice(preset='full', classes=['traffic_light'])
    run = await resolve_run(Reads(library), facts())
    assert isinstance(run, RunChoice)
    assert run.tasks.classes == ('traffic_light',)
    assert run.labels == ('traffic light',)


@pytest.mark.asyncio
async def test_a_video_follows_its_own_choice_over_the_library_default() -> None:
    own = stored_video_form(_choice(stages=['ocr']))
    run = await resolve_run(Reads(), facts(requested_choice=own))
    assert isinstance(run, RunChoice)
    assert run.choice.stages == {'ocr'}
    assert run.tasks.object_model is None


@pytest.mark.asyncio
async def test_a_run_already_started_keeps_its_own_choice_when_the_library_default_changed() -> (
    None
):
    started = await resolve_run(Reads(_choice(preset='find_in_videos')), facts())
    assert isinstance(started, RunChoice)
    midway = facts(
        analysed_to_s=60.0,
        analysed_stages=['embed_frame', 'ocr'],
        analysed_choice=started.record,
        sample_every_s=5.0,
    )
    again = await resolve_run(Reads(_choice(preset='full')), midway)
    assert isinstance(again, RunChoice)
    assert again.choice.stages == {'embed_frame', 'ocr'}
    assert again.choice.sample_every_s == 5.0


@pytest.mark.asyncio
async def test_a_run_started_before_choices_were_recorded_runs_the_default_choice() -> None:
    midway = facts(analysed_to_s=60.0, analysed_stages=None)
    run = await resolve_run(Reads(_choice(preset='find_in_videos')), midway)
    assert isinstance(run, RunChoice)
    assert run.choice == stored_video_choice(
        None, allowed=faces_switch(False), on=faces_switch(False)
    )


@pytest.mark.asyncio
async def test_an_ask_that_replaces_the_stored_detector_is_refused_before_anything_is_deleted() -> (
    None
):
    stored = facts(
        analysed_to_s=90.0,
        reanalyse_from_zero=True,
        analysed_stages=['detect', 'embed_frame', 'ocr'],
        analysed_choice=None,
    )
    asked = _choice(preset='full', detector='plate_det', classes=['plate'])
    refusal = await resolve_run(Reads(asked), stored)
    assert refusal == Refusal('would_drop_outputs')


@pytest.mark.asyncio
async def test_a_loss_the_person_confirmed_runs_and_a_loss_outside_it_is_refused() -> None:
    asked = _choice(preset='full', detector='plate_det', classes=['plate'])
    stored = {
        'analysed_to_s': 90.0,
        'reanalyse_from_zero': True,
        'analysed_stages': ['detect', 'embed_frame', 'ocr'],
    }
    confirmed = facts(**stored, confirmed_losses=[['detector_replaced', 'detect']])
    run = await resolve_run(Reads(asked), confirmed)
    assert isinstance(run, RunChoice)
    assert run.tasks.object_model == 'plate_det'
    other = facts(**stored, confirmed_losses=[['classes_narrowed', 'detect']])
    assert await resolve_run(Reads(asked), other) == Refusal('would_drop_outputs')
    nothing = facts(**stored, confirmed_losses='not a list')
    assert await resolve_run(Reads(asked), nothing) == Refusal('would_drop_outputs')


@pytest.mark.asyncio
async def test_a_narrower_ask_runs_the_stored_stages_too() -> None:
    stored = facts(
        analysed_to_s=90.0,
        reanalyse_from_zero=True,
        analysed_stages=['detect', 'embed_frame', 'ocr'],
        requested_choice=stored_video_form(_choice(stages=['ocr'])),
    )
    run = await resolve_run(Reads(), stored)
    assert isinstance(run, RunChoice)
    assert run.choice.stages == {'detect', 'embed_frame', 'ocr'}


@pytest.mark.parametrize(
    ('error', 'code'),
    [
        (StoredChoiceInvalidError(ChoiceError('stored_malformed'), 3), 'video_choice_invalid'),
        (IngestProfileUnresolvedError('no detector'), 'video_choice_invalid'),
        (ModelUnreadableError('yolo26_small_trt'), 'model_missing'),
    ],
)
@pytest.mark.asyncio
async def test_a_choice_that_cannot_be_read_is_a_refusal_with_a_reopenable_code(
    error: Exception, code: str
) -> None:
    assert await resolve_run(Reads(error=error), facts()) == Refusal(code)


@pytest.mark.asyncio
async def test_a_detector_that_is_no_longer_installed_is_model_missing() -> None:
    stored = facts(requested_choice=stored_video_form(_choice(preset='full', detector='plate_det')))
    gone = VideoFacts(
        DEFAULT,
        {DEFAULT: ('person',)},
        frozenset(),
        pose_installed=False,
        segmenter_configured=False,
    )

    class Gone(Reads):
        async def choice_inputs(self) -> ChoiceInputs:
            return ChoiceInputs(self.library, faces_switch(False), gone)

    assert await resolve_run(Gone(), stored) == Refusal('model_missing')


def test_a_run_starts_from_zero_when_flagged_or_with_no_resume_point() -> None:
    assert starts_from_zero(facts())
    assert starts_from_zero(facts(analysed_to_s=0.0))
    assert starts_from_zero(facts(analysed_to_s=60.0, reanalyse_from_zero=True))
    assert not starts_from_zero(facts(analysed_to_s=60.0))
