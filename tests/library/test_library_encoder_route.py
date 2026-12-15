"""``GET {L}/encoder`` and ``POST {L}/encoder/re_embed``: each state, its served sentence, 202 then 200.

The answer is derived from the library's spaces and the newest run of each space its chosen
encoder needs (:func:`src.services.library.encoder.describe`); the snapshot here is plain data.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import Response
from fastapi.routing import APIRoute

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import Role, Status, Target
from src.routers.curation import library_encoder as routes
from src.routers.curation._common import router
from src.services.library import encoder
from src.services.library.scope import require_library
from tests._fake_args import fake_session
from tests.embedding_spaces._switch_world import (
    KEY_CLIP,
    TARGETS,
    pe_primaries,
    run,
    snapshot,
    space,
)


@pytest.fixture(autouse=True)
def _mobileclip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')


def _candidates(status: Status = Status.READY) -> list[Any]:
    return [space(t, KEY_CLIP, status=status) for t in TARGETS]


def test_a_pe_library_set_to_mobileclip_needs_the_switch() -> None:
    answer = encoder.describe(snapshot(pe_primaries()), None)
    assert (answer.encoder, answer.label, answer.model) == (
        'pe',
        'PE-Core L/14-336',
        'pe_core_l14_336@1',
    )
    assert (answer.install_encoder, answer.install_label) == ('mobileclip', 'MobileCLIP2-S2')
    assert answer.state == 'switch_needed'
    assert answer.reason == (
        "This library's photos were embedded with PE-Core L/14-336; it is set to "
        'MobileCLIP2-S2. Search, things, memories and stacks need a re-embed: 12,400 photos '
        'and 51,000 objects, no re-ingest.'
    )
    assert answer.progress is None
    assert answer.job_ids == []


def test_a_library_on_its_chosen_encoder_is_ready() -> None:
    spaces = [space(t, KEY_CLIP, role=Role.PRIMARY) for t in TARGETS]
    snap = snapshot(spaces)
    answer = encoder.describe(snap, None)
    assert answer.state == 'ready'
    assert answer.reason == (
        'Search, things, memories and stacks use MobileCLIP2-S2, the model this library chose.'
    )
    assert 'install' not in answer.reason
    assert answer.progress is None


def test_running_builds_are_re_embedding_with_the_progress_of_all_three_runs() -> None:
    spaces = [*pe_primaries(), *(space(t, KEY_CLIP, status=Status.BUILDING) for t in TARGETS)]
    runs = {
        Target.FRAME: run(total=12_400, done=6_000, status='running'),
        Target.ITEM: run(total=51_000, done=1_000, skipped=20, status='running'),
        Target.BOX: run(total=51_000, done=0, status='queued'),
    }
    answer = encoder.describe(snapshot(spaces, runs), None)
    assert answer.state == 're_embedding'
    assert answer.progress is not None
    assert (answer.progress.done, answer.progress.total) == (7_020, 114_400)
    assert len(answer.job_ids) == 3
    assert 'Re-embedding this library with MobileCLIP2-S2: 7,020 of 114,400 done' in answer.reason
    assert 'New photos wait' in answer.reason


def test_a_build_with_failed_photos_is_failed_and_the_old_encoder_still_answers() -> None:
    spaces = [*pe_primaries(), *_candidates()]
    runs = {
        Target.FRAME: run(total=12_400, done=12_399, failed=1, status='completed_with_errors'),
        Target.ITEM: run(),
        Target.BOX: run(),
    }
    answer = encoder.describe(snapshot(spaces, runs), None)
    assert answer.state == 'failed'
    assert '1 of 12,400 photos could not be embedded' in answer.reason
    assert 'still answers with PE-Core L/14-336' in answer.reason
    assert answer.encoder == 'pe'  # the old primaries serve until the flip


def test_a_failed_job_without_counts_is_failed_too() -> None:
    spaces = [*pe_primaries(), space(Target.FRAME, KEY_CLIP, status=Status.FAILED)]
    answer = encoder.describe(snapshot(spaces, {Target.FRAME: run(status='failed', done=0)}), None)
    assert answer.state == 'failed'
    assert 'the photos build stopped' in answer.reason


def test_built_but_not_flipped_is_switch_needed_so_the_next_post_finishes_it() -> None:
    spaces = [*pe_primaries(), *_candidates()]
    runs = {t: run() for t in TARGETS}
    answer = encoder.describe(snapshot(spaces, runs), None)
    assert answer.state == 'switch_needed'
    assert answer.reason == (
        'The MobileCLIP2-S2 vectors of this library are built; start the re-embed to finish the '
        'switch. Until then it answers with PE-Core L/14-336.'
    )


def test_a_backfill_is_measured_against_the_subjects_it_started_from() -> None:
    """A backfill of 100 missing photos on a library of 12,400 is 50 of 100 done, not 50 of 114,400."""
    spaces = [*pe_primaries(), *_candidates()]
    runs = {
        Target.FRAME: run(total=100, done=50, status='running', finished=False),
        Target.ITEM: run(total=51_000, done=51_000),
        Target.BOX: run(total=51_000, done=51_000),
    }
    answer = encoder.describe(snapshot(spaces, runs), None)
    assert answer.state == 're_embedding'
    assert answer.progress is not None
    assert (answer.progress.done, answer.progress.total) == (102_050, 102_100)


@pytest.mark.asyncio
@pytest.mark.parametrize(('created', 'queued'), [(True, True), (False, False)])
async def test_the_post_says_202_only_when_a_job_was_created_now(
    monkeypatch: pytest.MonkeyPatch, created: bool, queued: bool
) -> None:
    """A repeat of an old key answers the first job (``created`` false): a 202 would say that
    something runs when nothing was queued."""
    from src.services.embedding_spaces import start

    async def start_switch(*_a: Any, **_k: Any) -> list[start.Started]:
        return [start.Started(space(Target.FRAME, KEY_CLIP), uuid.uuid4(), None, None, created)]

    async def status(*_a: Any, **_k: Any) -> Any:
        return encoder.describe(snapshot(pe_primaries()), None)

    monkeypatch.setattr(encoder.switch, 'start_switch', start_switch)
    monkeypatch.setattr(encoder, 'status', status)
    _answer, was_queued = await encoder.re_embed(fake_session(object()), uuid.uuid4(), 'a-key-of-8')
    assert was_queued is queued


@pytest.mark.asyncio
async def test_the_post_answers_202_when_builds_were_queued_and_200_when_there_is_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = uuid.uuid4()
    monkeypatch.setattr(routes, 'current_project_id', lambda: project)
    answered = encoder.describe(snapshot(pe_primaries()), None)
    calls: list[tuple[uuid.UUID, str | None]] = []
    queued = [True, False]

    async def re_embed(_session: Any, project_id: uuid.UUID, key: str | None) -> Any:
        calls.append((project_id, key))
        return answered, queued.pop(0)

    monkeypatch.setattr(routes.encoder, 're_embed', re_embed)
    first, second = Response(), Response()
    first.status_code = second.status_code = None  # type: ignore[assignment]  # FastAPI's sub-response
    await routes.re_embed_library(fake_session(object()), first, 'a-key-of-8')
    await routes.re_embed_library(fake_session(object()), second, 'a-key-of-8')
    assert first.status_code is None  # the route's own 202
    assert second.status_code == 200
    assert calls == [(project, 'a-key-of-8')] * 2


def test_the_routes_exist_for_a_library_only_and_the_writes_are_202() -> None:
    found = {
        (m, r.path): r
        for r in router.routes
        if isinstance(r, APIRoute)
        and r.path.endswith(('/library/encoder', '/library/encoder/re_embed'))
        for m in r.methods or ()
    }
    assert {k[0] for k in found} == {'GET', 'POST', 'PUT'}
    for method in ('POST', 'PUT'):
        write = next(r for (m, _p), r in found.items() if m == method)
        assert write.status_code == 202
    for route in found.values():
        assert any(d.call is require_library for d in route.dependant.dependencies)
