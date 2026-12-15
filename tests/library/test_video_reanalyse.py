"""Analysing videos again (``services/library/video/reanalyse.py`` and ``video_frames.reset_for_analysis``): the route
flags the chosen videos and sets their ledger rows ``pending`` and deletes nothing; the reset runs in the first window
of the new run, with the confirmed faces' frames kept. The reads and writes are replaced by recorders (no database);
the real statements are in ``tests/library/test_video_window_store_db.py`` and the plan tests."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _switch_sets import faces_switch

from src.core.exceptions import RequestRejectedError
from src.db.repos import video_frames
from src.db.repos.video_reanalysis_reads import VideoChoiceRow
from src.domain.video_choice import VideoFacts, resolve_video_choice, stored_video_choice
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video import (
    VideoAnalyseRequest,
    VideoAnalyseSkipped,
    VideoAnalyseStarted,
)
from src.services.library.video import reanalyse
from src.services.library.video.analyse_choice import ChoiceInputs
from tests._fake_args import fake_session, fake_space_row


if TYPE_CHECKING:
    from src.db.repos.video_frames import WindowSpaces


PROJECT = uuid.uuid4()
SPACE_FRAME = SimpleNamespace(id=uuid.uuid4(), target='video_frame', space_key='pe')
SPACE_FACE = SimpleNamespace(id=uuid.uuid4(), target='face', space_key='arcface')


class _Rows:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)


class _Session:
    def __init__(self, log: list[str], droppable: list[int], faces: list[int]) -> None:
        self._log, self._droppable, self._faces = log, droppable, faces

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        sql = ' '.join(str(statement).split())
        self._log.append(
            sql.split(' WHERE ')[0].split(' FROM ')[0] + ' ' + sql.split(' FROM ')[-1].split()[0]
        )
        if sql.startswith('SELECT video_frame_key'):
            return _Rows([(k, f'stills/{k}.jpg') for k in self._droppable])
        if sql.startswith('SELECT face_key'):
            return _Rows([(k,) for k in self._faces])
        return _Rows([])


def test_a_frame_with_a_confirmed_face_is_the_one_frame_that_is_kept() -> None:
    sql = ' '.join(str(video_frames._DROPPABLE).split())
    assert 'NOT EXISTS' in sql
    assert "fs.person_state = 'confirmed'" in sql


def test_the_dropped_frames_take_their_faces_text_and_vectors_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[str, list[int]]] = []

    async def delete_vectors(_s: Any, _k: int, spaces: Any, keys: Any) -> int:
        deleted.append((spaces[0].target, sorted(keys)))
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)
    log: list[str] = []
    dropped = asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(_Session(log, [11, 12], [91])),
            7,
            [5, 5, 6],
            video_frames.WindowSpaces(fake_space_row(SPACE_FRAME), fake_space_row(SPACE_FACE)),
        )
    )
    assert (dropped.frames, dropped.still_keys) == (2, ['stills/11.jpg', 'stills/12.jpg'])
    assert deleted == [('video_frame', [11, 12]), ('face', [91])]
    assert [entry.split()[0] for entry in log] == [
        'SELECT',
        'SELECT',
        'DELETE',
        'DELETE',
        'DELETE',
        'DELETE',
        'UPDATE',
    ]
    assert log[-1].startswith('UPDATE library_videos')


def test_a_reset_deletes_the_still_boxes_of_every_video_including_those_of_a_kept_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame kept through a reset (a confirmed face) holds the boxes of the earlier run until the new run
    samples it again with the stills kept; the reset takes them by the video, so a send never makes items of
    boxes the new run did not find (and whose track numbers the new run renumbered)."""

    async def delete_vectors(_s: Any, _k: int, _spaces: Any, _keys: Any) -> int:
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)
    statements: list[tuple[str, Any]] = []

    class _Recording(_Session):
        async def execute(self, statement: Any, params: Any = None) -> _Rows:
            statements.append((' '.join(str(statement).split()), params))
            return await super().execute(statement, params)

    asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(_Recording([], [], [])),
            7,
            [6, 5, 5],
            video_frames.WindowSpaces(fake_space_row(SPACE_FRAME), fake_space_row(SPACE_FACE)),
        )
    )
    (boxes,) = [p for sql, p in statements if sql.startswith('DELETE FROM video_still_boxes')]
    assert boxes == {'photos': [5, 6]}


def test_a_reset_leaves_the_face_tracks_and_the_face_ledger_to_their_own_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A track of a kept frame (a confirmed face) stays: the reset touches neither ``video_face_tracks`` nor the
    ledger. The ledger is put back by ``reanalyse.start`` (``face_detector`` pending, ``face_grouping`` forgotten),
    and the people tick cannot read the kept track meanwhile because the video has no grouping row."""

    async def delete_vectors(_s: Any, _k: int, _spaces: Any, _keys: Any) -> int:
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)
    log: list[str] = []
    asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(_Session(log, [11], [91])),
            7,
            [5],
            video_frames.WindowSpaces(fake_space_row(SPACE_FRAME), fake_space_row(SPACE_FACE)),
        )
    )
    assert not [entry for entry in log if 'video_face_tracks' in entry]
    # the one ledger statement forgets the follow-up pass's kinds only (``test_video_reanalysis_ledger``)
    assert [entry for entry in log if 'analysis_ledger' in entry] == ['DELETE analysis_ledger']


def test_a_reset_of_nothing_writes_nothing() -> None:
    log: list[str] = []
    reset = asyncio.run(
        video_frames.reset_for_analysis(
            fake_session(_Session(log, [], [])), 7, [], cast('WindowSpaces', None)
        )
    )
    assert (reset.frames, reset.still_keys) == (0, [])
    assert log == []


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {
        'flagged': [],
        'requested': [],
        'ledger': [],
        'forgotten': [],
        'jobs': [],
        'live': set(),
        'rows': [],
        'keys_asked': [],
        'resets': 0,
    }

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def project_tx(_s: Any, _p: Any) -> Any:
        yield

    async def selection_scope(*_a: Any) -> Any:
        return object()

    async def resolve(_s: Any, _scope: Any, _selection: Any) -> Any:
        yield SimpleNamespace(photo_keys=[r.photo_key for r in seen['rows']])

    async def choices_of(_s: Any, _p: Any, keys: Any) -> list[Any]:
        seen['keys_asked'].append(list(keys))
        return list(seen['rows'])

    async def missing(_s: Any, _p: Any, stage: str, after: int, limit: int) -> list[Any]:
        seen['missing'] = (stage, after, limit)
        return list(seen['rows'])

    async def live_images(*_a: Any) -> set[str]:
        return set(seen['live'])

    async def flag(_s: Any, keys: Any, confirmed: Any = None) -> None:
        seen['flagged'].append(list(keys))
        seen['confirmed'] = confirmed

    async def requested(_s: Any, keys: Any, choice: Any) -> None:
        seen['requested'].append((list(keys), choice))

    async def inputs(_s: Any, _p: Any) -> ChoiceInputs:
        return seen.get('inputs') or INPUTS

    async def analyser(_s: Any) -> int:
        return 4

    async def ledger(_s: Any, _p: Any, entries: Any) -> int:
        seen['ledger'] += [(e.photo_key, e.kind, e.state, e.reason) for e in entries]
        return len(entries)

    async def forget(_s: Any, _p: Any, keys: Any, kind: str) -> int:
        seen['forgotten'].append((list(keys), kind))
        return len(keys)

    async def start_job(_s: Any, kind: str, project: Any, **kw: Any) -> Any:
        seen['jobs'].append((kind, kw['params']))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    async def reset(*_a: Any, **_k: Any) -> Any:
        seen['resets'] += 1
        return video_frames.Reset(0, [])

    class Factory:
        def __call__(self) -> Any:
            return session()

    monkeypatch.setattr(reanalyse, 'async_session_factory', lambda: Factory())
    monkeypatch.setattr(reanalyse, 'project_tx', project_tx)
    monkeypatch.setattr(reanalyse.photo_acts, 'selection_scope', selection_scope)
    monkeypatch.setattr(reanalyse.query, 'resolve_selection', resolve)
    monkeypatch.setattr(reanalyse.choice_reads, 'choices_of', choices_of)
    monkeypatch.setattr(reanalyse.choice_reads, 'videos_missing_stage', missing)
    monkeypatch.setattr(reanalyse, 'live_images', live_images)
    monkeypatch.setattr(reanalyse.video_frames, 'flag_for_reanalysis', flag)
    monkeypatch.setattr(reanalyse.video_frames, 'set_requested_choice', requested)
    monkeypatch.setattr(reanalyse.video_frames, 'reset_for_analysis', reset)
    monkeypatch.setattr(reanalyse.choice_rules, 'choice_inputs', inputs)
    monkeypatch.setattr(reanalyse, 'video_analyser', analyser)
    monkeypatch.setattr(reanalyse, 'record_ledger', ledger)
    monkeypatch.setattr(reanalyse, 'forget_ledger', forget)
    monkeypatch.setattr(reanalyse, 'start_job', start_job)
    return seen


DEFAULT = 'yolo26_small_trt'
FACTS = VideoFacts(
    DEFAULT,
    {DEFAULT: ('person', 'car'), 'plate_det': ('plate',)},
    frozenset(),
    pose_installed=False,
    segmenter_configured=False,
)
INPUTS = ChoiceInputs(
    stored_video_choice(None, allowed=faces_switch(False), on=faces_switch(False)),
    faces_switch(False),
    FACTS,
)


def _row(n: int, **kw: Any) -> VideoChoiceRow:
    base: dict[str, Any] = {
        'photo_key': n,
        'image_id': uuid.UUID(int=n),
        'requested_choice': None,
        'analysed_choice': None,
        'analysed_stages': None,
        'sample_every_s': None,
        'analysed_to_s': None,
        'reanalyse_from_zero': False,
        'confirmed_losses': None,
        'refusal_basis': None,
        'reason': None,
    }
    return VideoChoiceRow(**{**base, **kw})


def _analysed(n: int, **kw: Any) -> VideoChoiceRow:
    return _row(n, analysed_stages=['detect', 'embed_frame', 'ocr'], analysed_to_s=90.0, **kw)


def _selection() -> VideoAnalyseRequest:
    return VideoAnalyseRequest(selection={'image_ids': ['a' * 32]})


@pytest.mark.asyncio
async def test_the_chosen_videos_are_flagged_set_pending_and_nothing_is_dropped(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_row(3), _row(4)]
    ref = await reanalyse.start(PROJECT, _selection())
    assert started['flagged'] == [[3, 4]]
    assert started['resets'] == 0, (
        'the first window of the new run drops what is stored, not the route'
    )
    assert sorted(started['ledger']) == [
        (3, 'video_analysis', 'pending', None),
        (4, 'video_analysis', 'pending', None),
    ]
    assert started['jobs'] == [
        ('library_video_analyse', {'image_id': to_wire(uuid.UUID(int=3)), 'priority': 'fresh'})
    ]
    assert isinstance(ref, VideoAnalyseStarted)
    assert (ref.kind, ref.id, ref.videos, ref.skipped) == (
        'library_video_analyse',
        str(uuid.UUID(int=77)),
        2,
        [],
    )


@pytest.mark.asyncio
async def test_a_video_being_analysed_now_is_left_alone(started: dict[str, Any]) -> None:
    started['rows'] = [_row(3), _row(4)]
    started['live'] = {to_wire(uuid.UUID(int=3))}
    await reanalyse.start(PROJECT, _selection())
    assert started['flagged'] == [[4]]


@pytest.mark.asyncio
async def test_no_video_to_analyse_is_a_refusal(
    started: dict[str, Any],
) -> None:
    """Another project's image ids resolve to no key under this project's scope: nothing is read or flagged."""
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'no_video_to_analyse'
    assert raised.value.detail['message'] == 'The selection holds no video.'
    assert started['flagged'] == []
    assert started['jobs'] == []


@pytest.mark.asyncio
async def test_videos_that_all_have_a_live_analysis_say_they_are_already_waiting(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_row(3), _row(4)]
    started['live'] = {to_wire(uuid.UUID(int=3)), to_wire(uuid.UUID(int=4))}
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.status_code == 422
    assert raised.value.detail == {
        'error': 'videos_already_queued',
        'message': '2 videos are already waiting for analysis or being analyzed.',
    }
    assert started['flagged'] == []


@pytest.mark.asyncio
async def test_one_video_with_a_live_analysis_is_named_in_the_singular(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_row(3)]
    started['live'] = {to_wire(uuid.UUID(int=3))}
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(PROJECT, _selection())
    assert raised.value.detail['message'] == (
        '1 video is already waiting for analysis or being analyzed.'
    )


@pytest.mark.asyncio
async def test_a_selection_of_more_than_the_limit_is_refused(
    started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reanalyse, 'MAX_VIDEOS', 2)
    started['rows'] = [_row(1), _row(2), _row(3)]
    with pytest.raises(RequestRejectedError):
        await reanalyse.start(PROJECT, _selection())
    assert started['flagged'] == []


@pytest.mark.asyncio
async def test_a_choice_on_the_route_is_stored_as_each_videos_own_choice(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_analysed(3)]
    body = VideoAnalyseRequest(
        selection={'image_ids': ['a' * 32]},
        choice={
            'stages': {
                'detect': False,
                'faces': False,
                'embed_frame': False,
                'ocr': True,
                'plates': False,
                'pose': False,
                'open_vocab': False,
            }
        },
    )
    await reanalyse.start(PROJECT, body)
    ((keys, document),) = started['requested']
    assert keys == [3]
    assert document['stages']['ocr'] is True
    assert document['stages']['detect'] is False


@pytest.mark.asyncio
async def test_the_library_default_clears_the_videos_own_choice(started: dict[str, Any]) -> None:
    started['rows'] = [_analysed(3, requested_choice={'preset': 'full'})]
    body = VideoAnalyseRequest(
        selection={'image_ids': ['a' * 32]}, choice={'library_default': True}
    )
    await reanalyse.start(PROJECT, body)
    assert started['requested'] == [([3], None)]


@pytest.mark.asyncio
async def test_an_ask_that_replaces_the_detector_is_a_409_with_the_losses_unless_confirmed(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_analysed(3), _analysed(4)]
    ask = {'preset': 'full', 'detector': 'plate_det', 'classes': ['plate']}
    with pytest.raises(RequestRejectedError) as raised:
        await reanalyse.start(
            PROJECT,
            VideoAnalyseRequest(selection={'image_ids': ['a' * 32]}, choice=ask),
        )
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'reanalysis_drops_outputs'
    (loss,) = raised.value.detail['losses']
    assert (loss['kind'], loss['stage'], loss['videos']) == ('detector_replaced', 'detect', 2)
    assert 'Objects' in loss['sentence'] or 'objects' in loss['sentence']
    assert started['flagged'] == []
    confirmed = VideoAnalyseRequest(
        selection={'image_ids': ['a' * 32]},
        choice=ask,
        confirm_losses=True,
    )
    answer = await reanalyse.start(PROJECT, confirmed)
    assert started['flagged'] == [[3, 4]]
    assert started['confirmed'] == {
        3: [('detector_replaced', 'detect')],
        4: [('detector_replaced', 'detect')],
    }, 'the losses the person confirmed go with the flag, so the job runs them'
    assert answer.videos == 2


@pytest.mark.asyncio
async def test_ocr_asked_after_a_full_analysis_runs_the_union_so_nothing_is_lost(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_analysed(3)]
    ask = {
        'stages': {
            'detect': False,
            'faces': False,
            'embed_frame': False,
            'ocr': True,
            'plates': False,
            'pose': False,
            'open_vocab': False,
        }
    }
    answer = await reanalyse.start(
        PROJECT,
        VideoAnalyseRequest(selection={'image_ids': ['a' * 32]}, choice=ask),
    )
    assert answer.skipped == []
    assert started['flagged'] == [[3]]


@pytest.mark.asyncio
async def test_a_preview_writes_nothing_and_serves_the_losses(started: dict[str, Any]) -> None:
    started['rows'] = [_analysed(3)]
    ask = {'preset': 'full', 'detector': 'plate_det'}
    body = VideoAnalyseRequest(selection={'image_ids': ['a' * 32]}, choice=ask)
    shown = await reanalyse.preview(PROJECT, body)
    assert shown.videos == 0, 'unconfirmed: nothing would open'
    assert [(row.kind, row.videos) for row in shown.losses] == [('detector_replaced', 1)]
    assert started['flagged'] == []
    assert started['ledger'] == []
    assert started['jobs'] == []
    assert started['requested'] == []


@pytest.mark.asyncio
async def test_a_backfill_opens_the_videos_without_a_loss_and_records_the_others_as_skipped(
    started: dict[str, Any],
) -> None:
    library = resolve_video_choice(
        preset='full',
        detector='plate_det',
        classes=['plate'],
        allowed=faces_switch(False),
        facts=FACTS,
    )
    started['inputs'] = ChoiceInputs(library, faces_switch(False), FACTS)
    started['rows'] = [
        _row(
            3, analysed_stages=['embed_frame', 'ocr'], analysed_to_s=90.0
        ),  # nothing stored to replace
        _analysed(4),  # stored the default detector: the library's would replace it
    ]
    answer = await reanalyse.start(PROJECT, VideoAnalyseRequest(missing_stage='detect'))
    assert started['missing'] == ('detect', 0, reanalyse.MAX_VIDEOS + 1)
    assert started['flagged'] == [[3]]
    assert (4, 'video_reanalysis', 'skipped', 'would_drop_outputs') in started['ledger']
    assert [(row.kind, row.videos) for row in answer.skipped] == [('detector_replaced', 1)]
    assert answer.videos == 1


@pytest.mark.asyncio
async def test_a_backfill_where_every_video_would_lose_something_records_them_and_opens_nothing(
    started: dict[str, Any],
) -> None:
    library = resolve_video_choice(
        preset='full', detector='plate_det', allowed=faces_switch(False), facts=FACTS
    )
    started['inputs'] = ChoiceInputs(library, faces_switch(False), FACTS)
    started['rows'] = [_analysed(4)]
    answer = await reanalyse.start(PROJECT, VideoAnalyseRequest(missing_stage='detect'))
    assert isinstance(answer, VideoAnalyseSkipped)
    assert answer.videos == 0
    assert [(row.kind, row.videos) for row in answer.skipped] == [('detector_replaced', 1)]
    assert (4, 'video_reanalysis', 'skipped', 'would_drop_outputs') in started['ledger']
    assert started['flagged'] == []
    assert started['jobs'] == [], 'nothing opened, so no job'


@pytest.mark.asyncio
async def test_a_backfill_of_a_library_over_the_limit_reads_one_page_and_says_more_remain(
    started: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reanalyse, 'MAX_VIDEOS', 2)
    started['rows'] = [_analysed(1), _analysed(2), _analysed(3)]
    answer = await reanalyse.start(PROJECT, VideoAnalyseRequest(missing_stage='ocr'))
    assert isinstance(answer, VideoAnalyseStarted)
    assert (answer.videos, answer.more_remain) == (2, True)
    assert started['flagged'] == [[1, 2]]
    assert started['missing'] == ('ocr', 0, 3)
    preview = await reanalyse.preview(PROJECT, VideoAnalyseRequest(missing_stage='ocr'))
    assert (preview.videos, preview.more_remain) == (2, True)


@pytest.mark.asyncio
async def test_a_backfill_that_read_everything_says_nothing_remains(
    started: dict[str, Any],
) -> None:
    started['rows'] = [_analysed(1)]
    answer = await reanalyse.start(PROJECT, VideoAnalyseRequest(missing_stage='ocr'))
    assert isinstance(answer, VideoAnalyseStarted)
    assert answer.more_remain is False


def test_a_request_names_exactly_one_target_and_a_backfill_takes_no_choice() -> None:
    with pytest.raises(ValueError, match='exactly one'):
        VideoAnalyseRequest()
    with pytest.raises(ValueError, match='exactly one'):
        VideoAnalyseRequest(selection={'image_ids': ['a' * 32]}, missing_stage='ocr')
    with pytest.raises(ValueError, match='no choice'):
        VideoAnalyseRequest(missing_stage='ocr', choice={'library_default': True})
    with pytest.raises(ValueError, match='no choice'):
        VideoAnalyseRequest(missing_stage='ocr', confirm_losses=True)
