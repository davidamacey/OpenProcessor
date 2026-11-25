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
PHOTO_STATE = (
    'src/db/repos/photo_state.py'  # the one writer of photo_state and of delta kind 11 (lane GF)
)
COMPACT = 'src/db/repos/sum_compact.py'
CLUSTER_SQL = 'src/db/repos/sum_cluster_sql.py'  # the compactor's SQL builder for kinds 7 to 10

# table -> (the SQL name, the ORM classes), and who may write it
COUNTED = {
    'item_state': ('item_state', ('ItemStateRow',), {STATE}),
    'box_state': ('box_state', ('BoxStateRow',), {STATE}),
    'photo_capture': ('photo_capture', ('PhotoCapture',), {STATE}),
    'photo_state': ('photo_state', ('PhotoState',), {PHOTO_STATE}),
    'sum_deltas': ('sum_deltas', ('SumDelta',), {STATE, COMPACT, CLUSTER_SQL, PHOTO_STATE}),
}
# the zero photo_counts row of a new photo is the one base-row write outside the compactor (6.2 item 6)
BASE = {
    'sum_items': ('SumItems',), 'sum_review': ('SumReview',), 'sum_region': ('SumRegion',),
    'sum_box': ('SumBox',), 'sum_photos': ('SumPhotos',), 'photo_counts': ('PhotoCounts',),
    'sum_cluster': ('SumCluster',), 'sum_cluster_class': ('SumClusterClass',),
    'sum_cluster_review': ('SumClusterReview',), 'sum_cluster_dup': ('SumClusterDup',),
    'sum_cluster_card': ('SumClusterCard',), 'sum_timeline': ('SumTimeline',),
}  # fmt: skip
BASE_WRITERS = {COMPACT, CLUSTER_SQL}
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
    # a writer module that does not exist yet (photo_state's, lane GF) has nothing to find
    if all((ROOT / p).exists() for p in allowed):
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
    # the compactor's spec table, or the cluster builder, builds its SQL, so one of them names the table
    assert f"'{table}'" in sources[COMPACT] or f'INTO {table} ' in sources[CLUSTER_SQL]


def test_only_the_photo_state_writer_and_the_compactor_name_delta_kind_11(
    sources: dict[str, str],
) -> None:
    """Delta kind 11 (the month counts) is emitted by the one function that writes ``photo_state`` and
    folded by the compactor; ``tallies.py`` defines it. A second emitter would drift the scrubber."""
    allowed = {'src/domain/tallies.py', COMPACT, PHOTO_STATE}
    named = {p for p, text in sources.items() if re.search(r'\bKIND_TIMELINE\b', text)}
    assert named <= allowed, (
        f'kind 11 is named outside {sorted(allowed)}: {sorted(named - allowed)}'
    )
    assert {'src/domain/tallies.py', COMPACT} <= named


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
    assert writes_of('INSERT INTO photo_state (a) SELECT 1', 'photo_state', ('PhotoState',))
    assert writes_of(
        'await session.execute(update(PhotoState).values(x=1))', 'photo_state', ('PhotoState',)
    )
    assert not writes_of('select(ItemStateRow.item_key)', 'item_state', ('ItemStateRow',))


# The owner-read text copies (15b section 8, "Who writes the copies"): written only through the
# repository's two put functions; ``store_states`` is the one caller of the box-text copy.
TEXT_SEARCH = 'src/db/repos/text_search.py'
# the identity-text purge deletes the crop OCR lines and must drop their word copy in the same
# transaction (a copy row left behind would keep the text findable), so it passes ``None`` per item
PURGE = 'src/db/repos/identity_text_purge.py'
COPY_WRITERS = {
    # the Python function -> the modules that call it (besides its own definition)
    'put_box_text': {STATE},
    'put_line_text': {TEXT_SEARCH, PURGE},
}
_COPY_CALL = r'(?<!def )\b{}\(\s*session\b'
_TXT_COPY_WRITE = r'\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+txt\.item_(?:box|line)_text\b'


@pytest.mark.parametrize('function', sorted(COPY_WRITERS))
def test_only_the_named_modules_call_a_text_copy_writer(
    function: str, sources: dict[str, str]
) -> None:
    call = re.compile(_COPY_CALL.format(function))  # not the grant signature in roles.py
    callers = {p for p, text in sources.items() if call.search(text)}
    assert callers == COPY_WRITERS[function], (
        f'{function} is called from {sorted(callers)}, expected {sorted(COPY_WRITERS[function])}'
    )


def test_no_module_writes_a_text_copy_table_directly(sources: dict[str, str]) -> None:
    """The copies are owned by ``op_text_owner``; ``op_app`` has no privilege on them, so a direct
    write would fail at run time. The scan fails it at review time."""
    writers = {p for p, text in sources.items() if re.search(_TXT_COPY_WRITE, text, flags=re.I)}
    assert not writers, f'txt copy tables written outside the put functions: {sorted(writers)}'


def test_the_copy_scan_sees_a_direct_write() -> None:
    assert re.search(_TXT_COPY_WRITE, 'INSERT INTO txt.item_line_text (a) VALUES (1)', flags=re.I)
    call = re.compile(_COPY_CALL.format('put_line_text'))
    assert call.search('await text_search.put_line_text(session, words)')
    assert not call.search('async def put_line_text(session: AsyncSession, words):')
    assert not call.search("'put_line_text(bigint[], text[])',")


def test_photo_capture_is_no_result_table() -> None:
    from src.db.repos.results import RESULT_SPECS

    assert 'photo_capture' not in RESULT_SPECS
