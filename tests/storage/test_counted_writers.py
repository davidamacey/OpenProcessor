"""Ratchet: only the state writer writes the counted tables, only the compactor writes the base summaries
(15b section 6.2).

A count follows every write exactly because every change of a counted fact goes through
``state.store_states``, which emits the deltas in the same transaction. A module that wrote
``item_state``, ``box_state``, ``photo_capture`` or ``sum_deltas`` on its own would change a counted
fact with no delta, and the summary would drift until the next rebuild. The scan reads source text,
so it needs no database and fails on the day someone adds the second writer.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
STATE = 'src/db/repos/state.py'
COMPACT = 'src/db/repos/sum_compact.py'

# table -> (the SQL name, the ORM classes), and who may write it
COUNTED = {
    'item_state': ('item_state', ('ItemStateRow',), {STATE}),
    'box_state': ('box_state', ('BoxStateRow',), {STATE}),
    'photo_capture': ('photo_capture', ('PhotoCapture',), {STATE}),
    'sum_deltas': ('sum_deltas', ('SumDelta',), {STATE, COMPACT}),
}
# the zero photo_counts row of a new photo is the one base-row write outside the compactor (6.2 item 6)
BASE = {
    'sum_items': ('SumItems',), 'sum_review': ('SumReview',), 'sum_region': ('SumRegion',),
    'sum_box': ('SumBox',), 'sum_photos': ('SumPhotos',), 'photo_counts': ('PhotoCounts',),
}  # fmt: skip
BASE_WRITERS = {COMPACT}
ZERO_ROW_WRITERS = {STATE: {'photo_counts'}}

_SKIP = ('src/db/migrations/',)
_ORM_WRITE = r'\b(?:insert|pg_insert|update|delete|upsert_distinct|upsert_returning)\(\s*(?:session,\s*)?{names}\b'


def _sources() -> dict[str, str]:
    out = {}
    for folder in ('src', 'scripts'):
        for path in sorted((ROOT / folder).rglob('*.py')):
            relative = path.relative_to(ROOT).as_posix()
            if not relative.startswith(_SKIP):
                out[relative] = path.read_text(encoding='utf-8')
    return out


def writes_of(text: str, table: str, classes: tuple[str, ...]) -> bool:
    """Whether ``text`` writes ``table``: raw SQL or one of its ORM classes in a write call."""
    sql = rf'\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+{table}\b'
    orm = _ORM_WRITE.format(names='(?:' + '|'.join(classes) + ')')
    return bool(re.search(sql, text, flags=re.I) or re.search(orm, text))


@pytest.fixture(scope='module')
def sources() -> dict[str, str]:
    return _sources()


@pytest.mark.parametrize('table', sorted(COUNTED))
def test_only_the_state_writer_writes_a_counted_table(table: str, sources: dict[str, str]) -> None:
    name, classes, allowed = COUNTED[table]
    writers = {p for p, text in sources.items() if writes_of(text, name, classes)}
    assert writers <= allowed, (
        f'{table} is written outside {sorted(allowed)}: {sorted(writers - allowed)}'
    )
    assert writers, f'no writer of {table} found: the scan would pass on a renamed module'


@pytest.mark.parametrize('table', sorted(BASE))
def test_only_the_compactor_writes_a_base_summary_table(
    table: str, sources: dict[str, str]
) -> None:
    writers = {p for p, text in sources.items() if writes_of(text, table, BASE[table])}
    allowed = BASE_WRITERS | {p for p, tables in ZERO_ROW_WRITERS.items() if table in tables}
    assert writers <= allowed, (
        f'{table} is written outside {sorted(allowed)}: {sorted(writers - allowed)}'
    )
    assert (
        f"'{table}'" in sources[COMPACT]
    )  # the compactor's spec table builds its SQL, so it names the table


def test_the_scan_sees_a_second_writer_when_there_is_one() -> None:
    assert writes_of(
        'await session.execute("UPDATE item_state SET class_id = 1")', 'item_state', ()
    )
    assert writes_of(
        'await session.execute(delete(BoxStateRow).where(x))', 'box_state', ('BoxStateRow',)
    )
    assert writes_of(
        'await upsert_distinct(session, PhotoCapture, rows)', 'photo_capture', ('PhotoCapture',)
    )
    assert writes_of('INSERT INTO sum_deltas (a) SELECT 1', 'sum_deltas', ('SumDelta',))
    assert not writes_of('select(ItemStateRow.item_key)', 'item_state', ('ItemStateRow',))


def test_photo_capture_is_no_result_table() -> None:
    from src.db.repos.results import RESULT_SPECS

    assert 'photo_capture' not in RESULT_SPECS
