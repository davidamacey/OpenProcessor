"""A VLM answer racing a person's label: the label decides, the opinion is stored (pending the wave run).

The batch reads the crops, calls the model for seconds, then writes. A person labels the item in
between. The writer stores the opinion row and folds; the fold ranks a person's claim above any
machine opinion (15a 4.2), so the class stays the person's and the answer is kept as the VLM's
opinion. The lock rule is the shape of the data: no writer here checks a lock.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
import test_label_writes as labels
from test_label_writes import CARS, TRUCKS, Seeded, _label

from src.services.curation import vlm_record_write as writer
from src.services.curation.label_ops import undo
from src.services.curation.vlm_rows import opinion_row


pytest_plugins = ['_records_world']
seeded = (
    labels.seeded
)  # the fixture of the labelling tests: a project, a registry, four folded items
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _ctx() -> Any:
    return SimpleNamespace(
        labeler=SimpleNamespace(
            identity=SimpleNamespace(model='race-vlm', endpoint_ref='race-endpoint@1')
        ),
        pack_stamp='race@1',
    )


def _opinion_of(seeded: Seeded, n: int) -> tuple[Any, ...] | None:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            "SELECT outcome, class_name FROM class_opinions WHERE item_key = %s AND source = 'vlm'",
            (seeded.items[n],),
        ).fetchone()


def _answer(seeded: Seeded, monkeypatch: pytest.MonkeyPatch, *, label_during_call: bool) -> None:
    async def publish(_updates: Any) -> None:
        return None

    monkeypatch.setattr(writer, 'publish_classified', publish)

    async def read() -> Any:
        return await writer.read_crops([seeded.crops[0]])

    crops = asyncio.run(read())
    assert set(crops) == {seeded.crops[0]}
    if label_during_call:
        _label(CARS, seeded.crops[:1])
    row = opinion_row(outcome='matched', class_name='truck', class_id_hint=1, confidence_cat='high')
    written = asyncio.run(writer.write_vlm_opinions(_ctx(), {seeded.crops[0]: row}, crops))
    assert written == 1


def test_a_label_made_during_the_call_decides_and_the_answer_is_stored_as_an_opinion(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(seeded, monkeypatch, label_during_call=True)
    state = seeded.state(0)
    assert (state['class_id'], state['class_source'], state['class_validated']) == (
        CARS['class_id'],
        'human',
        True,
    )
    assert _opinion_of(seeded, 0) == ('matched', TRUCKS['class_name'])


def test_without_a_label_the_answer_is_the_machine_class(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(seeded, monkeypatch, label_during_call=False)
    state = seeded.state(0)
    assert (state['class_id'], state['class_source'], state['class_validated']) == (
        TRUCKS['class_id'],
        'vlm',
        False,
    )


def test_an_answer_for_an_item_whose_box_moved_during_the_call_is_dropped(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def publish(_updates: Any) -> None:
        return None

    monkeypatch.setattr(writer, 'publish_classified', publish)
    crops = asyncio.run(writer.read_crops([seeded.crops[0]]))
    shown = crops[seeded.crops[0]]
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE item_state SET bbox = '{0.2,0.2,0.6,0.6}' WHERE item_key = %s",
            (shown.item_key,),
        )
    row = opinion_row(outcome='matched', class_name='truck', class_id_hint=1, confidence_cat='high')
    assert asyncio.run(writer.write_vlm_opinions(_ctx(), {seeded.crops[0]: row}, crops)) == 0
    assert _opinion_of(seeded, 0) is None


def test_an_item_frozen_during_the_call_keeps_the_answer_it_had(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(seeded, monkeypatch, label_during_call=False)
    crops = asyncio.run(writer.read_crops([seeded.crops[0]]))
    seeded.set_holdout(0)
    row = opinion_row(
        outcome='matched',
        class_name=CARS['class_name'],
        class_id_hint=CARS['class_id'],
        confidence_cat='high',
    )
    assert asyncio.run(writer.write_vlm_opinions(_ctx(), {seeded.crops[0]: row}, crops)) == 0
    assert _opinion_of(seeded, 0) == ('matched', TRUCKS['class_name'])


def test_undo_of_a_label_restores_the_vlm_class_validation_and_source_exactly(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(seeded, monkeypatch, label_during_call=False)
    before = seeded.state(0)
    assert (before['class_id'], before['class_source'], before['class_validated']) == (
        1,
        'vlm',
        False,
    )
    out = _label(CARS, seeded.crops[:1])
    assert seeded.state(0)['class_source'] == 'human'
    result = asyncio.run(undo.restore_op(out['op_id']))
    assert result is not None
    assert (result['restored'], result['kept_changed']) == (1, 0)
    assert seeded.state(0) == before


def test_undo_exposes_the_vlm_answer_that_landed_after_the_label(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The background VLM worker answers unlabelled crops: an answer stored after a person's
    label is a machine opinion the undo shows once the person's claim is withdrawn."""
    before = seeded.state(0)
    out = _label(CARS, seeded.crops[:1])
    _answer(seeded, monkeypatch, label_during_call=False)
    assert seeded.state(0)['class_source'] == 'human'
    result = asyncio.run(undo.restore_op(out['op_id']))
    assert result is not None
    assert (result['restored'], result['kept_changed']) == (1, 0)
    after = seeded.state(0)
    assert (after['class_id'], after['class_source'], after['class_validated']) == (1, 'vlm', False)
    assert after != before
