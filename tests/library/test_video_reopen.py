"""The nightly pass that opens refused videos whose cause is gone (``services/library/video/reopen.py``): the
refusals are read a keyset page at a time, each distinct stored choice of a page is resolved once, a refusal an
engine causes waits until a ready engine runs the tasks, and a skip row goes when the re-run loses nothing. Reads and
writes are recorders (no database); the statements' plans are ``tests/db/test_video_reanalysis_plans.py``."""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import replace
from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.clients import video_engine as engine_client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.db.repos import video_reanalysis_reads as reads
from src.db.repos.video_reanalysis_reads import VideoChoiceRow
from src.domain.video_choice import VideoFacts, resolve_video_choice, stored_video_choice
from src.services.library.video import analyse_choice, reopen


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT, {DEFAULT: ('person',)}, frozenset(), pose_installed=False, segmenter_configured=False
)
_PLATES = replace(FACTS, detectors={DEFAULT: ('person',), 'plate_det': ('plate',)})
V0 = engine_client.ReplicaStatus('a:1', pb.EngineStatus(ready=True, slots_free=3))
V2 = engine_client.ReplicaStatus('b:1', pb.EngineStatus(ready=True, slots_free=3, tasks_version=2))


def _row(key: int, **kw: Any) -> VideoChoiceRow:
    base: dict[str, Any] = {
        'photo_key': key,
        'image_id': uuid.UUID(int=key),
        'requested_choice': None,
        'analysed_choice': None,
        'analysed_stages': None,
        'sample_every_s': None,
        'analysed_to_s': None,
        'reanalyse_from_zero': True,
        'confirmed_losses': None,
    }
    return VideoChoiceRow(**{**base, **kw})


class _Engines:
    def __init__(self, replicas: list[engine_client.ReplicaStatus]) -> None:
        self._replicas = replicas

    async def statuses(self) -> list[engine_client.ReplicaStatus]:
        return self._replicas

    async def close(self) -> None:
        return None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {
        'pages': {},
        'asked': [],
        'opened': [],
        'forgotten': [],
        'replicas': [V2],
        'library': stored_video_choice(None, library_faces=False, faces_allowed=False),
        'facts': FACTS,
    }

    async def inputs(_s: Any, _p: Any) -> analyse_choice.ChoiceInputs:
        return analyse_choice.ChoiceInputs(seen['library'], False, seen['facts'])

    async def page(_s: Any, _p: Any, kind: str, after: int, n: int) -> list[VideoChoiceRow]:
        seen['asked'].append((kind, after))
        return [r for r in seen['pages'].get(kind, []) if r.photo_key > after][:n]

    async def analyser(_s: Any) -> int:
        return 4

    async def ledger(_s: Any, _p: Any, entries: Any) -> int:
        seen['opened'] += [(e.photo_key, e.kind, e.state) for e in entries]
        return len(entries)

    async def forget(_s: Any, _p: Any, keys: Any, kind: str) -> int:
        seen['forgotten'].append((list(keys), kind))
        return len(keys)

    class Session(contextlib.AbstractAsyncContextManager[object]):
        async def __aexit__(self, *_a: object) -> None:
            return None

        async def __aenter__(self) -> object:
            return object()

    monkeypatch.setattr(reopen.choice_rules, 'choice_inputs', inputs)
    monkeypatch.setattr(reopen.reads, 'reopenable', page)
    monkeypatch.setattr(reopen, 'video_analyser', analyser)
    monkeypatch.setattr(reopen, 'record_ledger', ledger)
    monkeypatch.setattr(reopen, 'forget_ledger', forget)
    monkeypatch.setattr(reopen, 'analysis_enabled', lambda: True)
    monkeypatch.setattr(
        reopen.engine_client, 'VideoEngineClient', lambda _urls: _Engines(seen['replicas'])
    )
    monkeypatch.setattr(
        reopen,
        'VideoEngineSettings',
        type('S', (), {'from_env': staticmethod(lambda: type('V', (), {'urls': ('a:1',)})())}),
    )
    return seen


async def _run(world_: dict[str, Any]) -> int:
    ctx = FakeJobContext()
    return await reopen.reopen_choice_refusals(ctx, ctx.project_id, should_stop=lambda: False)


@pytest.mark.asyncio
async def test_a_refusal_whose_cause_is_gone_is_set_pending(world: dict[str, Any]) -> None:
    world['pages'][reads.ANALYSIS_KIND] = [_row(5), _row(9)]
    assert await _run(world) == 2
    assert world['opened'] == [
        (5, 'video_analysis', 'pending'),
        (9, 'video_analysis', 'pending'),
    ]


@pytest.mark.asyncio
async def test_a_refusal_that_the_person_confirmed_the_loss_of_is_opened(
    world: dict[str, Any],
) -> None:
    world['library'] = resolve_video_choice(
        preset='full', detector='plate_det', faces_allowed=False, facts=_PLATES
    )
    world['facts'] = _PLATES
    stored = {'analysed_stages': ['detect', 'ocr'], 'analysed_to_s': 90.0}
    world['pages'][reads.ANALYSIS_KIND] = [
        _row(5, **stored),
        _row(6, **stored, confirmed_losses=[['detector_replaced', 'detect']]),
    ]
    assert await _run(world) == 1
    assert world['opened'] == [(6, 'video_analysis', 'pending')]


@pytest.mark.asyncio
async def test_a_choice_no_ready_engine_runs_stays_refused(world: dict[str, Any]) -> None:
    world['library'] = resolve_video_choice(
        preset='find_in_videos', faces_allowed=False, facts=FACTS
    )
    world['replicas'] = [V0]
    world['pages'][reads.ANALYSIS_KIND] = [_row(5)]
    assert await _run(world) == 0
    world['replicas'] = [V0, V2]
    assert await _run(world) == 1, 'a version-2 engine answers now'


@pytest.mark.asyncio
async def test_a_choice_that_still_cannot_run_stays_refused(world: dict[str, Any]) -> None:
    world['facts'] = replace(FACTS, detectors={})
    world['pages'][reads.ANALYSIS_KIND] = [_row(5)]
    assert await _run(world) == 0
    assert world['opened'] == []


@pytest.mark.asyncio
async def test_a_skip_row_goes_when_the_rerun_loses_nothing(world: dict[str, Any]) -> None:
    world['pages'][reads.SKIPPED_KIND] = [
        _row(5, analysed_stages=['detect', 'ocr'], analysed_to_s=90.0, reanalyse_from_zero=False)
    ]
    assert await _run(world) == 1
    assert world['forgotten'] == [([5], reads.SKIPPED_KIND)]
    assert world['opened'] == []


@pytest.mark.asyncio
async def test_the_pages_are_walked_by_key_and_a_distinct_choice_is_resolved_once(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reopen, 'REOPEN_PAGE', 2)
    world['pages'][reads.ANALYSIS_KIND] = [_row(k) for k in (3, 5, 8)]
    calls: list[int] = []
    real = reopen.choice_rules.plan_for

    def counting(inputs: Any, row: Any) -> Any:
        calls.append(row.photo_key)
        return real(inputs, row)

    monkeypatch.setattr(reopen.choice_rules, 'plan_for', counting)
    assert await _run(world) == 3
    assert [a for a in world['asked'] if a[0] == reads.ANALYSIS_KIND] == [
        (reads.ANALYSIS_KIND, 0),
        (reads.ANALYSIS_KIND, 5),
        (reads.ANALYSIS_KIND, 8),
    ]
    assert calls == [3], 'the three rows share one stored choice'


@pytest.mark.asyncio
async def test_a_night_looks_at_no_more_than_its_share(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reopen, 'REOPEN_PER_NIGHT', 2)
    monkeypatch.setattr(reopen, 'REOPEN_PAGE', 1)
    world['pages'][reads.ANALYSIS_KIND] = [_row(k) for k in (1, 2, 3, 4)]
    assert await _run(world) == 2


@pytest.mark.asyncio
async def test_nothing_opens_while_analysis_is_off_or_the_library_choice_cannot_be_read(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['pages'][reads.ANALYSIS_KIND] = [_row(5)]

    async def broken(_s: Any, _p: Any) -> analyse_choice.ChoiceInputs:
        from src.domain.stage_choice import ChoiceError
        from src.services.curation.processing_store import StoredChoiceInvalidError

        raise StoredChoiceInvalidError(ChoiceError('stored_malformed'), 1)

    monkeypatch.setattr(reopen.choice_rules, 'choice_inputs', broken)
    assert await _run(world) == 0
    monkeypatch.setattr(reopen, 'analysis_enabled', lambda: False)
    assert await _run(world) == 0
