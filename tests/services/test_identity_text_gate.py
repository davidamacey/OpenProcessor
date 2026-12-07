"""The write gate of text on an object (sink S1 to S3), offline.

``admit`` is called once per batch by ``apply``. While the project's effective mode is ``off`` and its
regions are text on an object (a library always, a workspace whose active profile marks them), the
readings of the batch are held back; in ``raw`` and for a workspace profile that does not mark text,
the batch passes unchanged. The mode and the profile
are read once and only when the batch holds a reading. Synthetic marks only.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _identity_text_library import bound_library

from src.db.repos.results import ResultWrite
from src.domain.claim_builders import ItemView
from src.domain.claim_builders_region import _box_draft
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import BoxCreated, BoxMoved, BoxStateSet, BoxTextSet
from src.services.curation import identity_text_gate as gate
from src.services.curation.identity_text_mode import IdentityTextOffError


CANARY = 'ZZ99QQ88CANARY'
PROJECT = uuid.UUID(int=1)
VIEW = ItemView(crop_id='c' * 32, photo_key=1, frame=1, bbox=(0.0, 0.0, 1.0, 1.0))
BOX = (0.2, 0.2, 0.4, 0.4)
TEXT_ROWS = ResultWrite('box_texts', [{'item_key': 1, 'box_id': 'b1', 'text': CANARY}])
OTHER_ROWS = ResultWrite('region_boxes', [{'item_key': 1, 'box_id': 'b1'}])


def typed() -> Any:
    payload = BoxTextSet(item_bbox=VIEW.bbox, text=CANARY, region_seq=1)
    return _box_draft(VIEW, 'b1', BOX, ClaimKind.BOX_TEXT_SET, payload, None)


def drawn(text: str | None) -> Any:
    payload = BoxCreated(item_bbox=VIEW.bbox, bbox=BOX, state='accepted', text=text, region_seq=1)
    return _box_draft(VIEW, 'b1', BOX, ClaimKind.BOX_CREATED, payload, None)


def moved_state() -> Any:
    payload = BoxStateSet(
        item_bbox=VIEW.bbox, state='accepted', rejection_reason=None, region_seq=1
    )
    return _box_draft(VIEW, 'b1', BOX, ClaimKind.BOX_STATE_SET, payload, None)


def moved_box() -> Any:
    payload = BoxMoved(item_bbox=VIEW.bbox, bbox=BOX, region_seq=1)
    return _box_draft(VIEW, 'b1', BOX, ClaimKind.BOX_MOVED, payload, None)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'mode': 'off', 'marked': True, 'mode_reads': 0}

    async def mode(_session: object, _project: uuid.UUID) -> str:
        state['mode_reads'] += 1
        return state['mode']

    class Profile:
        identity_text = True

    async def profile(_session: object, _project: uuid.UUID) -> Any:
        return Profile() if state['marked'] else None

    async def workspace(_session: object, _project: uuid.UUID) -> bool:
        return False

    monkeypatch.setattr(gate, 'project_mode', mode)
    monkeypatch.setattr('src.services.record.context.active_region_profile', profile)
    monkeypatch.setattr('src.services.curation.identity_text_mode.is_library', workspace)
    return state


async def admit(results: list[ResultWrite], claims: list[Any]) -> tuple[Any, Any]:
    return await gate.admit(None, PROJECT, results, claims)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_in_off_the_readings_of_a_worker_are_not_passed_to_the_repository(
    world: dict[str, Any],
) -> None:
    results, claims = await admit([OTHER_ROWS, TEXT_ROWS], [moved_state()])
    assert [r.table for r in results] == ['region_boxes']
    assert len(claims) == 1


@pytest.mark.asyncio
async def test_in_raw_the_readings_pass_unchanged(world: dict[str, Any]) -> None:
    world['mode'] = 'raw'
    results, claims = await admit([TEXT_ROWS], [typed(), drawn(CANARY)])
    assert [r.table for r in results] == ['box_texts']
    assert [c.kind for c in claims] == [ClaimKind.BOX_TEXT_SET, ClaimKind.BOX_CREATED]
    assert claims[1].payload.text == CANARY


@pytest.mark.asyncio
async def test_a_typed_reading_is_refused_in_off(world: dict[str, Any]) -> None:
    with pytest.raises(IdentityTextOffError):
        await admit([], [typed()])


@pytest.mark.asyncio
async def test_a_drawn_box_keeps_its_box_and_loses_its_text_in_off(world: dict[str, Any]) -> None:
    _results, claims = await admit([], [drawn(CANARY)])
    (claim,) = claims
    assert claim.kind is ClaimKind.BOX_CREATED
    assert claim.payload.text is None
    assert claim.payload.bbox == BOX


@pytest.mark.asyncio
async def test_a_profile_that_does_not_mark_text_is_not_gated(world: dict[str, Any]) -> None:
    world['marked'] = False
    results, claims = await admit([TEXT_ROWS], [typed()])
    assert [r.table for r in results] == ['box_texts']
    assert len(claims) == 1


@pytest.mark.asyncio
async def test_a_batch_with_no_reading_reads_nothing(world: dict[str, Any]) -> None:
    results, claims = await admit([OTHER_ROWS], [moved_state(), drawn(None)])
    assert (len(results), len(claims)) == (1, 2)
    assert world['mode_reads'] == 0


@pytest.mark.asyncio
async def test_the_mode_is_read_once_per_batch(world: dict[str, Any]) -> None:
    await admit([TEXT_ROWS, TEXT_ROWS], [drawn(CANARY), drawn(CANARY)])
    assert world['mode_reads'] == 1


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    with bound_library(monkeypatch, PROJECT) as state:
        yield state


@pytest.mark.asyncio
async def test_a_library_with_no_policy_row_stores_the_readings_of_a_worker_and_a_typed_one(
    library: dict[str, Any],
) -> None:
    results, claims = await admit([TEXT_ROWS], [typed(), drawn(CANARY)])
    assert [r.table for r in results] == ['box_texts']
    assert [c.kind for c in claims] == [ClaimKind.BOX_TEXT_SET, ClaimKind.BOX_CREATED]
    assert claims[1].payload.text == CANARY


@pytest.mark.asyncio
async def test_a_library_with_policy_row_off_stores_no_reading_of_a_worker(
    library: dict[str, Any],
) -> None:
    library['row'] = 'off'
    results, claims = await admit([OTHER_ROWS, TEXT_ROWS], [drawn(CANARY)])
    assert [r.table for r in results] == ['region_boxes']
    (claim,) = claims
    assert claim.payload.text is None
    assert claim.payload.bbox == BOX


@pytest.mark.asyncio
async def test_a_library_with_policy_row_off_refuses_a_typed_reading(
    library: dict[str, Any],
) -> None:
    library['row'] = 'off'
    with pytest.raises(IdentityTextOffError) as refused:
        await admit([], [typed()])
    assert refused.value.code == 'identity_text_off'
    assert library['profile_reads'] == 0


@pytest.mark.asyncio
async def test_a_library_in_raw_stores_its_readings(library: dict[str, Any]) -> None:
    library['row'] = 'raw'
    results, claims = await admit([TEXT_ROWS], [typed(), drawn(CANARY)])
    assert [r.table for r in results] == ['box_texts']
    assert [c.kind for c in claims] == [ClaimKind.BOX_TEXT_SET, ClaimKind.BOX_CREATED]
    assert claims[1].payload.text == CANARY


@pytest.mark.asyncio
async def test_a_library_under_an_off_ceiling_stores_nothing_whatever_its_row(
    library: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    library['row'] = 'raw'
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    results, _claims = await admit([TEXT_ROWS], [])
    assert results == []


@pytest.mark.asyncio
async def test_a_library_with_no_row_under_an_off_ceiling_stores_nothing(
    library: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_IDENTITY_TEXT_MAX_MODE', 'off')
    results, claims = await admit([OTHER_ROWS, TEXT_ROWS], [drawn(CANARY)])
    assert [r.table for r in results] == ['region_boxes']
    assert claims[0].payload.text is None
    with pytest.raises(IdentityTextOffError):
        await admit([], [typed()])


def test_a_batch_that_can_change_a_boxs_text_asks_for_the_search_copy_to_be_rebuilt() -> None:
    assert gate.changes_box_text([TEXT_ROWS], [])
    assert gate.changes_box_text([OTHER_ROWS], [])
    assert gate.changes_box_text([], [typed()])
    assert gate.changes_box_text([], [drawn(None)])
    assert gate.changes_box_text([], [moved_state()])
    assert gate.changes_box_text([], [moved_box()])  # a line lies on the box it is moved onto


def test_a_batch_that_leaves_every_boxs_text_alone_does_not() -> None:
    assert not gate.changes_box_text([], [])
    assert not gate.changes_box_text([ResultWrite('region_boxes', [])], [])
    assert not gate.changes_box_text([ResultWrite('item_scores', [{'x': 1}])], [])
