"""Which source vectors a combine carries: the same space key, the subject's own revision, and the
target's revision written (no database: the two writes are replaced by recorders)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.domain.embedding_spaces import Role, Target
from src.services.projects.combine import vector_copy
from src.services.projects.combine.source import SourceVectors
from src.services.projects.combine.vector_copy import (
    BoxSubject,
    ItemSubject,
    PhotoSubject,
    copy_vectors,
    current,
    select_vectors,
    vector_plan,
)
from tests._fake_args import fake_session


def _space(target: Target, key: str, role: Role = Role.PRIMARY) -> Any:
    return SimpleNamespace(target=target, space_key=key, role=role, vector_table=f't_{key}')


def _vec(n: float) -> np.ndarray:
    return np.array([n, n + 1], dtype=np.float32)


def test_a_target_space_with_the_same_key_takes_the_vector_and_another_key_does_not() -> None:
    mine, other = _space(Target.ITEM, 'pe@1'), _space(Target.FRAME, 'clip@2')
    plan = vector_plan(
        {Target.ITEM: 'pe@1', Target.FRAME: 'clip@1', Target.BOX: 'pe@1'},
        [mine, other, _space(Target.BOX, 'pe@1', Role.OPTIONAL)],
    )
    assert plan == {Target.ITEM: mine, Target.FRAME: None, Target.BOX: None}


@pytest.mark.parametrize(('row', 'state', 'ok'), [(3, 3, True), (2, 3, False), (0, 0, True)])
def test_a_vector_is_current_only_at_the_subjects_revision(row: int, state: int, ok: bool) -> None:
    assert current(row, state) is ok


def _selection(plan: Any) -> vector_copy.Selection:
    vectors = {
        Target.ITEM: SourceVectors('pe@1', {1: (_vec(1), 4), 2: (_vec(2), 3), 3: (_vec(3), 0)}),
        Target.FRAME: SourceVectors('clip@1', {10: (_vec(10), 0)}),
        Target.BOX: SourceVectors(
            'pe@1', {70: (_vec(70), 5), 71: (_vec(71), 5), 72: (_vec(72), 9)}
        ),
    }
    return select_vectors(
        plan,
        vectors,
        items=[ItemSubject(1, 101, 4, 5), ItemSubject(2, 102, 4, 5), ItemSubject(4, 104, 0, 0)],
        photos=[PhotoSubject(10, 110)],
        boxes=[
            BoxSubject(70, 101, 'b1', 'accepted', 5),
            BoxSubject(71, 101, 'b2', 'proposed', 5),  # a box nobody settled has no vector
            BoxSubject(72, 101, 'b3', 'accepted', 5),  # computed from an older region
        ],
    )


def test_only_current_vectors_of_a_shared_space_are_selected_and_the_rest_counted() -> None:
    plan = {
        Target.ITEM: _space(Target.ITEM, 'pe@1'),
        Target.FRAME: None,
        Target.BOX: _space(Target.BOX, 'pe@1'),
    }
    picked = _selection(plan)
    assert list(picked.items) == [101]  # item 2 is stale; item 4 had no vector (not counted)
    assert picked.frames == {}  # the target's frame space is another model
    assert list(picked.boxes) == [(101, 'b1')]
    assert picked.dropped == 3  # item 2, the frame, box b3


def test_no_target_space_drops_every_source_vector() -> None:
    picked = _selection({Target.ITEM: None, Target.FRAME: None, Target.BOX: None})
    assert (picked.items, picked.frames, picked.boxes) == ({}, {}, {})
    assert picked.dropped == 5  # items 1 and 2, the frame, boxes b1 and b3 (b2 is never embedded)


@pytest.mark.asyncio
async def test_the_vectors_are_written_with_the_targets_revisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[tuple[str, list[tuple[int, int]]]] = []

    async def insert(_s: Any, _p: Any, _k: int, space: Any, rows: Any) -> int:
        written.append((space.vector_table, [(r.subject_key, r.input_rev) for r in rows]))
        return len(rows)

    async def box_keys(_s: Any, items: Any) -> dict[tuple[int, str], int]:
        assert set(items) == {101}
        return {(101, 'b1'): 900}  # b9 has no row in the target

    monkeypatch.setattr(vector_copy, 'insert_vectors', insert)
    monkeypatch.setattr(vector_copy, 'box_keys_of_items', box_keys)
    plan = {
        Target.ITEM: _space(Target.ITEM, 'pe@1'),
        Target.FRAME: _space(Target.FRAME, 'clip@1'),
        Target.BOX: _space(Target.BOX, 'pe@1'),
    }
    picked = vector_copy.Selection(
        items={101: _vec(1)},
        frames={110: _vec(2)},
        boxes={(101, 'b1'): _vec(3), (101, 'b9'): _vec(4)},
        dropped=2,
    )
    dropped = await copy_vectors(fake_session(), uuid.uuid4(), 7, plan, picked, {101: (6, 8)})
    assert written == [('t_pe@1', [(101, 6)]), ('t_clip@1', [(110, 0)]), ('t_pe@1', [(900, 8)])]
    assert dropped == 3
    assert picked.copied_spaces == {'pe@1', 'clip@1'}
