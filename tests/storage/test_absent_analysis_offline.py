"""The selectors of the analyses a photo may never have run (plan 17 section 3.5), checked with no database: which kinds
they serve, what a photo needs before they select it, and that a kind that counts no absent photo keeps its own statement.
The plans are ``tests/db/test_absent_analysis_plans.py`` (pending the wave run)."""

from __future__ import annotations

import uuid
from typing import Any, get_args

import pytest

from src.db.repos import absent_analysis, pending_analysis
from src.domain.staged_analysis import LEDGER_KIND, AbsentScope
from tests._fake_args import fake_as, fake_session


def test_the_kinds_are_the_ledger_kinds_of_the_absent_scopes() -> None:
    assert set(absent_analysis.BASIS) == {LEDGER_KIND[s] for s in get_args(AbsentScope)}
    assert set(absent_analysis.PAGES) == set(absent_analysis.AMONG) == set(absent_analysis.BASIS)


def test_the_expressions_wait_for_a_photo_whose_faces_were_read() -> None:
    page = str(absent_analysis.PAGES['face_expressions'])
    assert "b.kind = 'face_detector' AND b.state = 'done'" in page
    assert (
        'NOT EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = p.photo_key AND l.kind = :kind)'
        in page
    )
    assert 'p.photo_key > :after' in page
    assert 'ORDER BY p.photo_key LIMIT :n' in page


def test_the_focus_grid_waits_for_a_photo_whose_sharpness_was_measured() -> None:
    page = str(absent_analysis.PAGES['focus_grid'])
    assert 'FROM photo_signals b WHERE b.photo_key = p.photo_key' in page


@pytest.mark.parametrize('kind', list(absent_analysis.BASIS))
def test_a_chunk_counts_the_absent_pending_and_stage_off_photos_and_no_other_row(kind: str) -> None:
    sql = str(absent_analysis.AMONG[kind])
    assert "NOT (l.state = 'pending' OR (l.state = 'skipped' AND l.reason = :stage_off))" in sql
    assert 'l.project_id = :project' in sql
    assert 'ORDER BY k.photo_key' in sql


def test_only_the_two_new_kinds_count_a_photo_with_no_row() -> None:
    assert absent_analysis.counts_absent('face_expressions')
    assert absent_analysis.counts_absent('focus_grid')
    for kind in ('face_detector', 'text_reader', 'signals', 'pose'):
        assert not absent_analysis.counts_absent(kind)


class _Session:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any, _params: Any) -> list[Any]:
        self.statements.append(statement)
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'statement'),
    [
        ('face_expressions', absent_analysis.AMONG['face_expressions']),
        ('focus_grid', absent_analysis.AMONG['focus_grid']),
        ('text_reader', pending_analysis.WAITING_AMONG),
        ('face_detector', pending_analysis.WAITING_AMONG),
    ],
)
async def test_waiting_among_picks_the_statement_of_its_kind(kind: str, statement: Any) -> None:
    session = _Session()
    assert (
        await pending_analysis.waiting_among(
            fake_session(session), fake_as(uuid.UUID, None), kind, [3, 1]
        )
        == set()
    )
    assert session.statements == [statement]
