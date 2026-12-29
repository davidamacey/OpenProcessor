"""The open-vocabulary pass records its outcome on the analysis ledger and reads its work from it
(slice S8d, steps 1 and 4).

Offline, on seams: the segmenter pass of one photo is replaced, so each test reads what the pass,
the drain and the ingest hook asked of the ledger. The statements are
``tests/db/test_rerun_restores_state.py`` and ``tests/db/test_rerun_plans.py``.
"""

from __future__ import annotations

import uuid
from collections import Counter
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from sqlalchemy.exc import OperationalError

from src.db.repos.rerun_reads import StoredPhoto
from src.domain.open_vocab_status import GATE_REASON, ledger_state, ledger_states
from src.services.curation import open_vocab_ingest as ingest, reprocess_open_vocab as svc
from src.services.curation.ingest import CurationIngestService
from src.services.curation.open_vocab_run import OpenVocabImageResult, SegmentImage
from src.services.curation.reprocess_models import ReprocessScopeResult
from src.services.curation.reprocess_targets import ReprocessTargetsError
from src.services.detection import segmenter_state
from src.services.detection.open_vocab_set import decode_open_vocab_set
from src.services.detection.segmenter_http import (
    SegmenterCallError,
    SegmentPrompt,
    segment_image_prompts_http,
)
from tests._fake_args import fake_as


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
SET = decode_open_vocab_set('street', {'targets': [{'prompt': 'cone', 'class_name': 'cone'}]})


def _photo(n: int) -> StoredPhoto:
    return StoredPhoto(n, f'{n:032x}', f'source/{n}.jpg')


class _Session:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Tx:
    def __init__(self, _session: Any, _project: Any) -> None: ...

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class Ledger:
    """The ledger entries the pass writes, by photo key, and the pass's scripted outcomes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entries: dict[int, tuple[str, str | None]] = {}
        self.outcomes: dict[int, Any] = {}
        self.pending: list[StoredPhoto] = []
        for module in (svc, ingest):
            monkeypatch.setattr(module, 'async_session_factory', lambda: _Session)
            monkeypatch.setattr(module, 'project_tx', _Tx)
            monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
            monkeypatch.setattr(module, 'get_or_create_analyser', self.analyser)
            monkeypatch.setattr(module, 'record_ledger', self.record)
        monkeypatch.setattr(svc, 'run_open_vocab_image', self.run)
        monkeypatch.setattr(ingest, 'photos_in_ledger_states', self.read_pending)

    async def analyser(self, _s: Any, **kw: Any) -> int:
        assert (kw['kind'], kw['name']) == ('open_vocab', 'street')
        return 9

    async def record(self, _s: Any, _p: Any, entries: Any) -> int:
        for e in entries:
            assert (e.kind, e.analyser_id) == ('open_vocab', 9)
            self.entries[e.photo_key] = (e.state, e.reason)
        return len(entries)

    async def run(
        self, _service: Any, photo: StoredPhoto, *_a: Any, **_k: Any
    ) -> OpenVocabImageResult:
        outcome = self.outcomes.get(photo.photo_key, OpenVocabImageResult(calls=1))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def read_pending(
        self, _s: Any, _p: Any, kind: str, states: Any, *, after: int, limit: int
    ) -> list[StoredPhoto]:
        assert (kind, list(states), after) == ('open_vocab', ['pending'], 0)
        waiting = [
            p for p in self.pending if self.entries.get(p.photo_key, ('pending', 0))[0] == 'pending'
        ]
        return waiting[:limit]


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> Ledger:
    return Ledger(monkeypatch)


def _pass() -> svc.OpenVocabPass:
    return svc.OpenVocabPass(
        SET,
        None,
        cast('Any', object()),
        ReprocessScopeResult(scope='open_vocab'),
        svc.GateContext(),
    )


@pytest.mark.asyncio
async def test_a_photo_that_ran_is_done_and_one_the_gate_skipped_is_skipped_with_its_reason(
    ledger: Ledger,
) -> None:
    ledger.outcomes[2] = OpenVocabImageResult(calls=0, skipped=Counter({'tier1_parent': 1}))
    run = _pass()

    await run.run_images(fake_as(CurationIngestService, object()), [_photo(1), _photo(2)])

    assert ledger.entries == {1: ('done', None), 2: ('skipped', GATE_REASON)}
    assert run.result.queued == 2


@pytest.mark.asyncio
async def test_a_photo_that_failed_is_failed_with_the_error_and_the_run_goes_on(
    ledger: Ledger,
) -> None:
    ledger.outcomes[1] = ValueError('the stored image could not be read')
    run = _pass()

    await run.run_images(fake_as(CurationIngestService, object()), [_photo(1), _photo(2)])

    assert ledger.entries == {
        1: ('failed', 'the stored image could not be read'),
        2: ('done', None),
    }
    assert (run.result.failed, run.result.queued) == (1, 1)


@pytest.mark.asyncio
async def test_a_segmenter_outage_writes_nothing_and_trips_after_three_photos(
    ledger: Ledger,
) -> None:
    for n in range(1, 6):
        ledger.outcomes[n] = SegmenterCallError('segmenter down')
    run = _pass()

    await run.run_images(fake_as(CurationIngestService, object()), [_photo(n) for n in range(1, 6)])

    assert ledger.entries == {}
    assert run.tripped
    assert run.result.detail['not_attempted_segmenter_down'] == 2


def test_the_wire_statuses_map_to_ledger_states() -> None:
    assert ledger_state('pending') == ('pending', None)
    assert ledger_state('done') == ('done', None)
    assert ledger_state('failed') == ('failed', None)
    assert ledger_state('skipped_gate') == ('skipped', GATE_REASON)
    assert ledger_states(['pending', 'skipped_gate', 'done']) == ['done', 'pending', 'skipped']


@pytest.mark.asyncio
async def test_no_active_set_is_a_refusal_not_an_empty_run(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none() -> None:
        return None

    monkeypatch.setattr(svc, 'current_active_set', none)

    with pytest.raises(ReprocessTargetsError, match='no open-vocabulary set is active'):
        await svc.active_set_for_run()


@pytest.mark.asyncio
async def test_the_drain_takes_every_pending_photo_in_batches_and_stops_when_none_is_left(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.pending = [_photo(n) for n in range(1, 6)]
    monkeypatch.setattr(ingest, 'DRAIN_BATCH', 2)
    monkeypatch.setattr(ingest, 'current_active_set', _active)
    batches: list[int] = []

    async def done(tried: int) -> None:
        batches.append(tried)

    out = await ingest.drain_pending(_SERVICE, cast('SegmentImage', object()), on_batch=done)

    assert out == {'drained': 5, 'segmenter_down': 0}
    assert batches == [2, 4, 5]
    assert {key: state for key, (state, _r) in ledger.entries.items()} == dict.fromkeys(
        range(1, 6), 'done'
    )


async def _active() -> Any:
    return SET, 2


_SERVICE = cast('Any', SimpleNamespace(recipe=SimpleNamespace(stage=lambda stage: True)))
_STAGE_OFF = cast('Any', SimpleNamespace(recipe=SimpleNamespace(stage=lambda stage: False)))


@pytest.mark.asyncio
async def test_an_outage_leaves_the_photos_pending_and_ends_the_drain(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.pending = [_photo(n) for n in range(1, 6)]
    for n in range(1, 6):
        ledger.outcomes[n] = SegmenterCallError('down')
    monkeypatch.setattr(ingest, 'current_active_set', _active)

    out = await ingest.drain_pending(_SERVICE, cast('SegmentImage', object()))

    assert out['segmenter_down'] == 1
    assert ledger.entries == {}


@pytest.mark.asyncio
async def test_a_project_whose_choice_has_the_stage_off_is_not_drained(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.pending = [_photo(1)]
    monkeypatch.setattr(ingest, 'current_active_set', _active)

    assert await ingest.drain_pending(_STAGE_OFF, cast('SegmentImage', object())) == {
        'drained': 0,
        'segmenter_down': 0,
    }
    assert ledger.entries == {}


@pytest.mark.asyncio
async def test_the_ingest_hook_marks_the_photos_pending_and_starts_the_drain(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[bool] = []

    async def keys(_s: Any, _p: Any, ids: Any) -> dict[str, int]:
        return {i: n for n, i in enumerate(ids, start=1)}

    async def start() -> bool:
        started.append(True)
        return True

    monkeypatch.setattr(ingest, 'photo_keys_by_image_id', keys)
    monkeypatch.setattr(ingest, 'start_drain', start)
    monkeypatch.setattr(ingest, 'current_active_set', _active)

    assert await ingest.schedule_open_vocab_after_ingest(['a' * 32, 'b' * 32], stage_on=True)

    assert ledger.entries == {1: ('pending', None), 2: ('pending', None)}
    assert started == [True]


@pytest.mark.asyncio
async def test_the_ingest_hook_never_raises_and_marks_nothing_when_the_config_store_is_down(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken() -> Any:
        # the config store is rows in PostgreSQL: a store that is down is a database error
        raise OperationalError('select', {}, OSError('the config store is down'))

    assert not await ingest.schedule_open_vocab_after_ingest([], stage_on=True)
    monkeypatch.setattr(ingest, 'current_active_set', broken)
    assert not await ingest.schedule_open_vocab_after_ingest(['a' * 32], stage_on=True)
    assert ledger.entries == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('retry_after', 'answered', 'failed', 'not_attempted'),
    [('5', 5, 0, 0), (None, 0, 3, 2)],
)
async def test_a_pass_waits_for_a_loading_segmenter_and_stops_at_a_broken_one(
    ledger: Ledger,
    monkeypatch: pytest.MonkeyPatch,
    retry_after: str | None,
    answered: int,
    failed: int,
    not_attempted: int,
) -> None:
    """A pass that starts on an idle segmenter meets 503 with ``Retry-After`` for each photo until
    the model is there, and answers every photo; without the header it is an outage."""
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(segmenter_state, '_sleep', no_sleep)
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if retry_after is None or len(calls) % 2:
            headers = {} if retry_after is None else {'Retry-After': retry_after}
            return httpx.Response(503, headers=headers)
        return httpx.Response(200, json={'results': [{'prompt': 'cone', 'candidates': []}]})

    class _Segmenter(httpx.AsyncClient):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs['transport'] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, 'AsyncClient', _Segmenter)

    async def one_photo(
        _service: Any, _photo: StoredPhoto, *_a: Any, segment: SegmentImage, **_k: Any
    ) -> OpenVocabImageResult:
        await segment(b'jpeg', [SegmentPrompt('cone', 4)], return_masks=False)
        return OpenVocabImageResult(calls=1)

    monkeypatch.setattr(svc, 'run_open_vocab_image', one_photo)
    result = ReprocessScopeResult(scope='open_vocab')
    run = svc.OpenVocabPass(SET, None, segment_image_prompts_http, result, svc.GateContext())
    await run.run_images(fake_as(CurationIngestService, object()), [_photo(n) for n in range(1, 6)])

    assert (result.queued, result.failed) == (answered, failed)
    assert result.detail.get('not_attempted_segmenter_down', 0) == not_attempted
