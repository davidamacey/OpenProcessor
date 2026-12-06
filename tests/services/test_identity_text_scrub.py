"""Sink S5 of text on an object, offline: which batches scrub, and what a scrub does.

``apply`` calls :func:`scrub_marked_lines` only for a batch that writes or moves a box. The scrub reads
the mode, deletes the whole-photo lines on the boxes, and rebuilds the search document of each photo that
lost a line; it does nothing while text is admitted. The SQL itself is in
``tests/db/test_identity_text_scrub.py``. Synthetic marks only.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _identity_text_library import bound_library

from src.db.repos.results import ResultWrite
from src.domain.claim_builders import ItemView
from src.domain.claim_builders_region import _box_draft
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxCreated, BoxStateSet, BoxTextSet
from src.services.curation import identity_text_scrub as scrub


PROJECT = uuid.UUID(int=1)
VIEW = ItemView(crop_id='c' * 32, photo_key=1, frame=1, bbox=(0.0, 0.0, 1.0, 1.0))
BOX = (0.2, 0.2, 0.4, 0.4)


def draft(kind: ClaimKind, payload: Any) -> Any:
    return _box_draft(VIEW, 'b1', BOX, kind, payload, None)


def test_a_batch_that_writes_a_region_box_holds_boxes() -> None:
    assert scrub.holds_boxes([ResultWrite('region_boxes', [{'box_id': 'b1'}])], [])


def test_a_drawn_box_holds_boxes() -> None:
    created = BoxCreated(item_bbox=VIEW.bbox, bbox=BOX, state='accepted', text=None, region_seq=1)
    assert scrub.holds_boxes([], [draft(ClaimKind.BOX_CREATED, created)])


@pytest.mark.parametrize(
    ('results', 'claims'),
    [
        ([], []),
        ([ResultWrite('region_boxes', [])], []),
        ([ResultWrite('box_texts', [{'text': 'x'}])], []),
        (
            [],
            [
                draft(
                    ClaimKind.BOX_STATE_SET,
                    BoxStateSet(
                        item_bbox=VIEW.bbox, state='accepted', rejection_reason=None, region_seq=1
                    ),
                ),
                draft(
                    ClaimKind.BOX_TEXT_SET, BoxTextSet(item_bbox=VIEW.bbox, text='x', region_seq=1)
                ),
            ],
        ),
    ],
)
def test_a_batch_that_leaves_every_box_where_it_is_holds_none(
    results: list[ResultWrite], claims: list[Any]
) -> None:
    assert not scrub.holds_boxes(results, claims)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'admitted': False, 'lines': [7, 7, 9], 'dropped': [], 'refreshed': []}

    async def admitted(_session: object, _project: uuid.UUID) -> bool:
        return state['admitted']

    async def drop(_session: object, project: uuid.UUID, keys: Any) -> list[int]:
        state['dropped'].append((project, list(keys)))
        return state['lines']

    async def refresh(_session: object, photos: Any) -> None:
        state['refreshed'].append(sorted(photos))

    monkeypatch.setattr(scrub, 'texts_admitted', admitted)
    monkeypatch.setattr(scrub, 'drop_overlapping_lines', drop)
    monkeypatch.setattr(scrub, 'refresh_search_copy', refresh)
    return state


@pytest.mark.asyncio
async def test_in_off_the_lines_are_dropped_and_each_photo_is_refreshed_once(
    world: dict[str, Any],
) -> None:
    removed = await scrub.scrub_marked_lines(None, PROJECT, {3, 1, 2})  # type: ignore[arg-type]
    assert removed == 3
    assert world['dropped'] == [(PROJECT, [1, 2, 3])]
    assert world['refreshed'] == [[7, 9]]


@pytest.mark.asyncio
async def test_while_text_is_admitted_nothing_is_touched(world: dict[str, Any]) -> None:
    world['admitted'] = True
    assert await scrub.scrub_marked_lines(None, PROJECT, [1]) == 0  # type: ignore[arg-type]
    assert world['dropped'] == []
    assert world['refreshed'] == []


@pytest.mark.asyncio
async def test_no_item_reads_nothing(world: dict[str, Any]) -> None:
    assert await scrub.scrub_marked_lines(None, PROJECT, []) == 0  # type: ignore[arg-type]
    assert world['dropped'] == []


@pytest.mark.asyncio
async def test_a_photo_with_no_line_on_a_box_is_not_refreshed(world: dict[str, Any]) -> None:
    world['lines'] = []
    assert await scrub.scrub_marked_lines(None, PROJECT, [1]) == 0  # type: ignore[arg-type]
    assert world['refreshed'] == []


@pytest.mark.asyncio
async def test_a_library_with_policy_row_off_scrubs_the_lines_on_its_boxes(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation.identity_text_gate import texts_admitted

    monkeypatch.setattr(scrub, 'texts_admitted', texts_admitted)
    with bound_library(monkeypatch, PROJECT) as state:
        state['row'] = 'off'
        assert await scrub.scrub_marked_lines(None, PROJECT, [2, 1]) == 3  # type: ignore[arg-type]
        state['row'] = 'raw'
        assert await scrub.scrub_marked_lines(None, PROJECT, [4]) == 0  # type: ignore[arg-type]
        state['row'] = None  # no row: on by default, nothing to scrub
        assert await scrub.scrub_marked_lines(None, PROJECT, [5]) == 0  # type: ignore[arg-type]
    assert world['dropped'] == [(PROJECT, [1, 2])]
    assert state['profile_reads'] == 0
