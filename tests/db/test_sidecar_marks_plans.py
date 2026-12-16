"""Plans of the sidecar import's ledger statements (pending the wave run: PostgreSQL 18, 300,000 faces).

Each case explains the statement ``src/db/repos/analysers.py`` sends (read from the module, so a
changed query is the one planned) against the library ``_library_people_seed`` builds: a ledger row on
every photo, one in a hundred ``pending``, among more than a million ``done`` rows. The seed has no
sidecar rows, so the cases run on its ``face_grouping`` kind; the statement is the same for any kind.
The planner is told to avoid sequential scans (``SET enable_seqscan = off``) so the plan shows the
index it would use at any size; no plan holds a sequential scan of ``analysis_ledger`` or ``photos``.
"""

from __future__ import annotations

import _library_people_seed as seed
import pytest
from _people_handle import PEOPLE_SEED, people_from_handle
from _site_plan import connect, plan_of
from fixtures.seed_cache import seed_handle

from src.db.repos import analysers as repo


pytestmark = [pytest.mark.db, pytest.mark.timeout(seed.SEED_TIMEOUT_S)]

PG_SEED = PEOPLE_SEED

KIND = 'face_grouping'


@pytest.fixture(scope='module')
def planner(pg):
    people = people_from_handle(seed_handle(pg, PG_SEED))
    with connect(pg) as conn:
        conn.execute('SET enable_seqscan = off')
        keys = people.photo_keys[:200]
        ids = [
            str(r[0])
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE photo_key = ANY(%s)', (keys,)
            ).fetchall()
        ]
        yield conn, {'project': people.project, 'kind': KIND, 'keys': keys, 'ids': ids}


# (case, index that must appear, tables never scanned, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'open marks of images',
        'uq_photos_image_id',
        ('analysis_ledger', 'photos'),
        str(repo._OPEN_OF_IMAGES),
    ),
    # the settle touches only open rows (state <> 'done'), so the partial index of open rows serves it
    ('settle open marks', 'ix_analysis_ledger_open', ('analysis_ledger',), str(repo._SETTLE)),
)


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = plan_of(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
