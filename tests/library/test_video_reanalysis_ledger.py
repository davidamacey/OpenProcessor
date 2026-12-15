"""A re-analysis and a rewritten window forget the follow-up pass's ledger rows (plan 15 section 4.4a): the tracks and
region rows they described are gone, so the next analysis must place and read the video again. The statements run
against recorders; the real ones in ``tests/db/test_video_places_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import video_frames, video_still_boxes
from src.db.repos.video_still_boxes import BoxAnalysers, StillBoxWrite, replace_still_boxes
from tests._fake_args import fake_session, fake_space_row


if TYPE_CHECKING:
    from src.db.repos.video_frames import WindowSpaces


class _Rows:
    def __iter__(self) -> Any:
        return iter(())


class _Session:
    def __init__(self) -> None:
        self.statements: list[tuple[str, Any]] = []

    async def execute(self, statement: Any, params: Any = None) -> _Rows:
        self.statements.append((' '.join(str(statement).split()), params))
        return _Rows()

    def ledger(self) -> list[Any]:
        return [p for sql, p in self.statements if sql.startswith('DELETE FROM analysis_ledger')]


def _spaces() -> Any:
    return video_frames.WindowSpaces(
        fake_space_row(SimpleNamespace(target='video_frame')),
        None,
    )


@pytest.fixture(autouse=True)
def _no_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def delete_vectors(*_a: Any, **_k: Any) -> int:
        return 0

    monkeypatch.setattr(video_frames, 'delete_vectors', delete_vectors)


def test_a_reset_forgets_the_places_and_the_plate_reads_of_every_video_it_resets() -> None:
    session = _Session()
    asyncio.run(video_frames.reset_for_analysis(fake_session(session), 7, [6, 5, 5], _spaces()))
    (forgotten,) = session.ledger()
    assert forgotten['keys'] == [5, 6]
    assert sorted(forgotten['kinds']) == ['video_object_reads', 'video_track_places']


def test_the_ledger_is_forgotten_before_the_video_is_rewound_in_the_same_reset() -> None:
    session = _Session()
    asyncio.run(video_frames.reset_for_analysis(fake_session(session), 7, [5], _spaces()))
    texts = [sql for sql, _p in session.statements]
    forget = next(i for i, s in enumerate(texts) if s.startswith('DELETE FROM analysis_ledger'))
    rewind = next(i for i, s in enumerate(texts) if s.startswith('UPDATE library_videos'))
    assert forget < rewind
    assert 'analysis_ledger' not in ' '.join(
        s for s in texts if 'face_detector' in s or 'face_grouping' in s
    ), 'the face rows stay with their own rules'


def test_a_reset_of_nothing_forgets_nothing() -> None:
    session = _Session()
    asyncio.run(
        video_frames.reset_for_analysis(fake_session(session), 7, [], cast('WindowSpaces', None))
    )
    assert session.statements == []


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    rows: list[Any] = []

    async def upsert_distinct(_s: Any, _model: Any, given: Any, **_kw: Any) -> int:
        rows.extend(given)
        return len(given)

    monkeypatch.setattr(video_still_boxes, 'upsert_distinct', upsert_distinct)
    return rows


def _box() -> StillBoxWrite:
    return StillBoxWrite('object', 0, 1, 'car', [0.1, 0.1, 0.4, 0.4], 0.9)


def test_a_window_that_rewrites_the_object_boxes_forgets_the_plate_read_of_the_video(
    written: list[Any],
) -> None:
    import uuid

    session = _Session()
    asyncio.run(
        replace_still_boxes(
            fake_session(session),
            uuid.uuid4(),
            41,
            BoxAnalysers({'object': 3}),
            {100: [_box()]},
        )
    )
    (forgotten,) = session.ledger()
    assert forgotten == {'keys': [41], 'kinds': ['video_object_reads']}
    assert written, 'the new boxes are still written'


def test_a_prompt_pass_that_rewrites_only_its_own_boxes_leaves_the_plate_read_alone(
    written: list[Any],
) -> None:
    import uuid

    session = _Session()
    asyncio.run(
        replace_still_boxes(
            fake_session(session),
            uuid.uuid4(),
            41,
            BoxAnalysers({'open_vocab': 4}),
            {100: [StillBoxWrite('open_vocab', 0, None, 'dog', [0.1, 0.1, 0.4, 0.4], 0.9)]},
        )
    )
    assert session.ledger() == []


def test_a_window_with_nothing_to_replace_forgets_nothing(written: list[Any]) -> None:
    import uuid

    session = _Session()
    asyncio.run(
        replace_still_boxes(
            fake_session(session), uuid.uuid4(), 41, BoxAnalysers({'object': 3}), {}
        )
    )
    assert session.statements == []
