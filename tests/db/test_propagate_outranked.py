"""A loop's propagation counts as written only the items its label really labels (pending the wave
run: needs PostgreSQL 18).

The live red this reproduces: a second loop over the same clusters reported two propagated items
while one item showed ``assist_propagated``. The first loop's sampled items keep their own VLM
answer, a ``vlm`` opinion row, which ranks above ``assist_propagated`` in the machine precedence
(15a section 4.2: "an item's own VLM answer is kept"). Writing the propagated opinion onto such an
item changes nothing anyone sees, so the record must not count it: the item is skipped and counted
as ``outranked``, and no row is left for a rollback to "restore".
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
import test_label_writes as labels
from _fakes import as_root_reader
from _research_seed import make_job
from _storage_seed import analyser
from test_label_writes import CARS, TRUCKS, Seeded

from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.services.curation.assist_loop.propagate import propagate_node
from src.services.curation.class_label import ItemLabel
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

pytest_plugins = ['_records_world']
seeded = labels.seeded
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROOT = 'r1'
LABEL = ItemLabel.propagated(
    class_id=TRUCKS['class_id'],
    class_name=TRUCKS['class_name'],
    run_id='loop-2',
    writer='assist_loop:loop-2',
)


class _OneRoot:
    """Every member is still in the root the snapshot saw: no drift."""

    async def root_of(self, ids: Sequence[str]) -> dict[str, str]:
        return dict.fromkeys(ids, ROOT)


def _give_vlm_answer(seeded: Seeded, n: int) -> None:
    """Item ``n`` keeps its own VLM answer, as an earlier loop's sampled item does."""
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        vlm = analyser(conn, kind='vlm', name='fake-vlm')
    row = {
        'item_key': seeded.items[n],
        'source': 'vlm',
        'analyser_id': vlm,
        'class_name': CARS['class_name'],
        'class_id_hint': CARS['class_id'],
        'outcome': 'matched',
    }

    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                results=[ResultWrite('class_opinions', [row])],
                item_keys=[seeded.items[n]],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(write())
    assert seeded.state(n)['class_source'] == 'vlm'


def _propagated_rows(seeded: Seeded) -> int:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT count(*) FROM class_opinions WHERE source = 'assist_propagated' "
            'AND item_key = ANY(%s)',
            (seeded.items,),
        ).fetchone()
    assert row is not None
    return int(row[0])


def test_an_item_that_keeps_its_own_vlm_answer_is_not_counted_as_propagated(
    seeded: Seeded,
) -> None:
    _give_vlm_answer(seeded, 1)
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        job = make_job(conn, seeded.project)

    result = asyncio.run(
        propagate_node(
            as_root_reader(_OneRoot()),
            root_key=ROOT,
            eligible=seeded.crops[:3],
            answers={},
            label=LABEL,
            job_id=job,
        )
    )

    shown = [
        crop
        for n, crop in enumerate(seeded.crops[:3])
        if seeded.state(n)['class_source'] == 'assist_propagated'
    ]
    assert result.written_ids == shown, 'the record counts exactly the items the label shows on'
    assert shown == [seeded.crops[0], seeded.crops[2]]
    assert seeded.state(1)['class_source'] == 'vlm', "the item's own answer is kept"
    assert result.skipped['outranked'] == 1
    assert result.skipped['locked'] == 0
    assert _propagated_rows(seeded) == 2, 'no invisible row is left for a rollback to count'
    assert uuid.UUID(str(result.label_op_id))
