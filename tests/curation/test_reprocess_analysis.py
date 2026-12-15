"""The ``faces`` and ``ocr`` reprocess scopes: which photos they read, what they write, where they refuse.

Offline: the database layer and the engine are faked, so what is proved is the scope's own rule (a photo whose ledger
row is not ``pending`` is never read; a failed read writes a ``failed`` row, an outage writes nothing) and the shape
of the selection. The statements are ``tests/db/test_staged_analysis_plans.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import EngineUnavailableError
from src.db.repos.analysers import LedgerEntry
from src.domain.staged_analysis import LEDGER_KIND, AnalysisScope
from src.services.curation import reprocess_analysis as ra, reprocess_targets
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_library import (
    FaceStatus,
    LibraryAnalysers,
    LibraryAnswer,
    LibraryPhoto,
    library_rows,
)
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessScopeResult,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import ReprocessTargetsError, validate_targets
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.uuid4()


def _photos(*keys: int) -> list[Any]:
    return [SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key=f'k/{k}') for k in keys]


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    for module in (ra, reprocess_targets):
        monkeypatch.setattr(module, 'async_session_factory', lambda: Session)
        monkeypatch.setattr(module, 'project_tx', tx)
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)


def _answer(faces: FaceStatus = 'done') -> LibraryAnswer:
    return LibraryAnswer(None, None, faces)


@pytest.mark.asyncio
@pytest.mark.parametrize('scope', ['faces', 'ocr'])
async def test_a_scope_reads_only_the_photos_whose_ledger_row_is_pending(
    monkeypatch: pytest.MonkeyPatch, db: None, scope: AnalysisScope
) -> None:
    asked: list[tuple[str, list[int]]] = []

    async def waiting_among(_session: Any, _project: Any, kind: str, keys: list[int]) -> set[int]:
        asked.append((kind, keys))
        return {1, 3}

    read: list[int] = []
    written: list[dict[int, Any]] = []

    async def fake_read(_service: Any, _scope: Any, photo: Any) -> LibraryPhoto:
        read.append(photo.photo_key)
        return LibraryPhoto(photo.photo_key, photo.image_id, 10, 10, _answer())

    async def fake_write(_scope: Any, answers: dict[int, Any], _unread: Any, _res: Any) -> int:
        written.append(answers)
        return len(answers)

    monkeypatch.setattr(ra, 'waiting_among', waiting_among)
    monkeypatch.setattr(ra, '_read', fake_read)
    monkeypatch.setattr(ra, '_write', fake_write)
    res = ReprocessScopeResult(scope=scope)
    await ra.analyse_chunk(
        fake_as(CurationIngestService, object()), scope, _photos(1, 2, 3, 4), res
    )
    assert asked == [(LEDGER_KIND[scope], [1, 2, 3, 4])]
    assert read == [1, 3]
    assert list(written[0]) == [1, 3]
    assert res.detail['already_done'] == 2
    assert res.queued == 2


@pytest.mark.asyncio
async def test_a_chunk_with_nothing_pending_calls_no_engine_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(*_a: Any) -> set[int]:
        return set()

    async def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError('the engine or the record was touched')

    monkeypatch.setattr(ra, 'waiting_among', waiting_among)
    monkeypatch.setattr(ra, '_read', boom)
    monkeypatch.setattr(ra, '_write', boom)
    res = ReprocessScopeResult(scope='faces')
    await ra.analyse_chunk(fake_as(CurationIngestService, object()), 'faces', _photos(1, 2), res)
    assert res.queued == 0
    assert res.detail['already_done'] == 2


@pytest.mark.asyncio
async def test_an_engine_that_is_down_raises_and_writes_no_row(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(*_a: Any) -> set[int]:
        return {1}

    async def down(*_a: Any) -> None:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    async def never(*_a: Any) -> int:
        raise AssertionError('a row was written')

    monkeypatch.setattr(ra, 'waiting_among', waiting_among)
    monkeypatch.setattr(ra, '_read', down)
    monkeypatch.setattr(ra, '_write', never)
    res = ReprocessScopeResult(scope='ocr')
    with pytest.raises(EngineUnavailableError):
        await ra.analyse_chunk(fake_as(CurationIngestService, object()), 'ocr', _photos(1), res)
    assert res.failed == 0


@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_read_is_written_failed_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    async def waiting_among(*_a: Any) -> set[int]:
        return {1, 2}

    async def read(_service: Any, _scope: Any, photo: Any) -> Any:
        if photo.photo_key == 1:
            return 'undecodable_picture'
        return LibraryPhoto(2, 'i2', 10, 10, _answer())

    seen: dict[str, Any] = {}

    async def write(_scope: Any, answers: dict, unread: dict, _res: Any) -> int:
        seen.update(answers=sorted(answers), unread=unread)
        return 2

    monkeypatch.setattr(ra, 'waiting_among', waiting_among)
    monkeypatch.setattr(ra, '_read', read)
    monkeypatch.setattr(ra, '_write', write)
    res = ReprocessScopeResult(scope='faces')
    await ra.analyse_chunk(fake_as(CurationIngestService, object()), 'faces', _photos(1, 2), res)
    assert seen == {'answers': [2], 'unread': {1: 'undecodable_picture'}}
    assert res.failed == 1


def test_the_engine_plan_of_a_scope_holds_only_its_branches() -> None:
    assert ra.engine_plan('faces').branches == ('faces', 'face_embed')
    assert ra.engine_plan('ocr').branches == ('ocr',)


def test_a_faces_write_leaves_the_text_row_alone_and_the_reverse() -> None:
    analysers = LibraryAnalysers(face=1, text=2, grouping=3, signals=None)
    photo = LibraryPhoto(7, 'img', 100, 100, LibraryAnswer(None, None, 'done'))
    faces = library_rows([photo], analysers, text_part=False)
    assert {(e.kind, e.state) for e in faces.ledger} == {
        ('face_detector', 'done'),
        ('face_grouping', 'pending'),
    }
    text = library_rows([photo], analysers, faces_part=False)
    assert [(e.kind, e.state) for e in text.ledger] == [('text_reader', 'skipped')]
    both = library_rows([photo], analysers)
    assert {e.kind for e in both.ledger} == {'face_detector', 'face_grouping', 'text_reader'}


@pytest.mark.asyncio
async def test_the_pending_photos_of_both_scopes_are_one_list_in_photo_order(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    ledger = {'face_detector': [5, 9], 'text_reader': [2, 9]}
    calls: list[tuple[str, tuple[str, ...], int]] = []

    async def page(
        _s: Any, _p: Any, kind: str, states: list[str], *, after: int, limit: int
    ) -> list:
        calls.append((kind, tuple(states), after))
        return [
            SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key='k')
            for k in ledger[kind]
            if k > after
        ][:limit]

    monkeypatch.setattr(reprocess_targets, 'photos_in_ledger_states', page)
    photos = await reprocess_targets.photos_pending_analysis(['faces', 'ocr'])
    assert [p.photo_key for p in photos] == [2, 5, 9]
    assert {(k, s) for k, s, _a in calls} == {
        ('face_detector', ('pending',)),
        ('text_reader', ('pending',)),
    }


@pytest.mark.asyncio
async def test_a_limit_takes_the_first_photos_of_the_backlog(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    keys = list(range(1, 11))

    async def page(_s: Any, _p: Any, _kind: str, _st: list, *, after: int, limit: int) -> list:
        return [
            SimpleNamespace(photo_key=k, image_id=f'i{k}', storage_key='k')
            for k in keys
            if k > after
        ][:limit]

    monkeypatch.setattr(reprocess_targets, 'photos_in_ledger_states', page)
    photos = await reprocess_targets.photos_pending_analysis(['faces'], limit=4)
    assert [p.photo_key for p in photos] == [1, 2, 3, 4]


def test_a_filter_of_pending_analysis_is_an_image_selector_that_takes_a_limit() -> None:
    pending = ReprocessFilter(analysis_pending=['faces', 'ocr'])
    assert reprocess_targets.has_image_selector(pending)
    assert validate_targets(ReprocessTargets(filter=pending, limit=500)) == 'filter'
    with pytest.raises(ReprocessTargetsError, match='limit'):
        validate_targets(ReprocessTargets(filter=ReprocessFilter(all_images=True), limit=5))


def test_the_new_scopes_are_valid_in_a_request() -> None:
    request = ReprocessRequest(
        targets=ReprocessTargets(filter=ReprocessFilter(analysis_pending=['faces'])),
        scopes=['faces', 'ocr'],
    )
    assert request.scopes == ['faces', 'ocr']


@pytest.mark.asyncio
async def test_the_analysis_scopes_are_refused_in_a_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ra, 'is_library', lambda: False)
    with pytest.raises(ReprocessTargetsError, match='library'):
        await ra.require_library_for(['faces'])
    await ra.require_library_for(['detect', 'embed'])


@pytest.mark.asyncio
async def test_faces_are_refused_while_face_recognition_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def values(_project: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(ra, 'is_library', lambda: True)
    monkeypatch.setattr(ra, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(ra, 'library_values', values)
    monkeypatch.setattr(ra, 'off_sentence', lambda _v: 'Face recognition is off.')
    with pytest.raises(ReprocessTargetsError, match='off'):
        await ra.require_library_for(['faces'])
    await ra.require_library_for(['ocr'])


def test_a_ledger_entry_names_its_kind() -> None:
    assert LedgerEntry(1, LEDGER_KIND['faces'], 1, 'failed', 'x').kind == 'face_detector'


# --- turning a stage on later: the stage_off rows and the signals scope ---------------------------------


@pytest.mark.asyncio
async def test_analysis_skipped_reads_the_stage_off_rows_and_pending_reads_the_pending_ones(
    monkeypatch: pytest.MonkeyPatch, db: None
) -> None:
    pending: list[str] = []
    stage_off: list[str] = []

    async def pending_page(
        _s: Any, _p: Any, kind: str, states: list[str], *, after: int, limit: int
    ) -> list:
        assert list(states) == ['pending']
        pending.append(kind)
        return [SimpleNamespace(photo_key=4, image_id='i4', storage_key='k')] if after < 4 else []

    async def off_page(_s: Any, _p: Any, kind: str, *, after: int, limit: int) -> list:
        stage_off.append(kind)
        return [SimpleNamespace(photo_key=2, image_id='i2', storage_key='k')] if after < 2 else []

    monkeypatch.setattr(reprocess_targets, 'photos_in_ledger_states', pending_page)
    monkeypatch.setattr(reprocess_targets, 'photos_stage_off', off_page)
    photos = await reprocess_targets.photos_for_filter(
        ReprocessFilter(analysis_skipped=['ocr', 'signals'], analysis_pending=['faces'])
    )
    assert [p.photo_key for p in photos] == [2, 4]
    assert pending == ['face_detector']
    assert stage_off == ['text_reader', 'signals']


def test_a_filter_of_skipped_analysis_is_an_image_selector_that_takes_a_limit() -> None:
    skipped = ReprocessFilter(analysis_skipped=['ocr'])
    assert reprocess_targets.has_image_selector(skipped)
    assert validate_targets(ReprocessTargets(filter=skipped, limit=500)) == 'filter'


def test_the_signals_scope_runs_the_single_branch_signals() -> None:
    plan = ra.engine_plan('signals')
    assert plan.branches == ('signals',)
    assert LEDGER_KIND['signals'] == 'signals'
    assert ReprocessRequest(
        targets=ReprocessTargets(filter=ReprocessFilter(analysis_skipped=['signals'])),
        scopes=['signals'],
    ).scopes == ['signals']


@pytest.mark.asyncio
async def test_the_signals_scope_is_refused_in_a_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ra, 'is_library', lambda: False)
    with pytest.raises(ReprocessTargetsError, match='library'):
        await ra.require_library_for(['signals'])


@pytest.mark.asyncio
async def test_the_skipped_selection_binds_the_stage_off_reason_and_no_other() -> None:
    from src.db.repos import pending_analysis, rerun_reads

    seen: list[dict[str, Any]] = []

    class Session:
        async def execute(self, _statement: Any, params: dict[str, Any]) -> list:
            seen.append(params)
            return []

    await rerun_reads.photos_stage_off(
        fake_session(Session()), PROJECT, 'signals', after=0, limit=5
    )
    await pending_analysis.waiting_among(fake_session(Session()), PROJECT, 'signals', [1])
    assert [p['stage_off'] for p in seen] == ['stage_off', 'stage_off']
    assert "state = 'skipped'" in str(rerun_reads.STAGE_OFF_PAGE)
