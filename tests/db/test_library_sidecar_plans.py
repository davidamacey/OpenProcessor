"""The two statements of the sidecar export, at library size (pending the wave run: needs PostgreSQL 18
and a library of about 100,000 photos).

``edited_photo_keys`` pages the photos a person edited by the photo key and ``sidecar_rows`` reads the
served values of one list. Each statement is captured from the code that runs it, then explained as the
owner role with the planner at its defaults: the plan must name the index of the statement and hold no
sequential scan of a large table. The seed adds, to ``_library_seed.seed_library``, a live capture claim
on one photo in five, a text claim on one in seven, a withdrawn claim on one in fifty, and (the seed's
own) human keyword memberships on every photo. The paging is also checked against the set computed
another way, so the keyset cursor loses and repeats nothing.
"""

from __future__ import annotations

import json
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import library_sidecars
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_state', 'photo_capture', 'claims', 'membership_state'}
PAGE = 512


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        with seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, '
                "photo_key, payload) SELECT project_id, 'human', 'api', gen_random_uuid(), "
                "CASE WHEN n %% 5 = 0 THEN 'capture_corrected' ELSE 'text_set' END, 'media', "
                "photo_key, '{}' FROM (SELECT photo_key, project_id, row_number() OVER "
                '(ORDER BY photo_key) AS n FROM photos WHERE project_id = %s) p '
                'WHERE n %% 5 = 0 OR n %% 7 = 0 ORDER BY photo_key',
                (project,),
            )
            conn.execute(
                'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, '
                "withdraws_claim_id) SELECT project_id, 'human', 'api', 'withdraw', 'claim', "
                'claim_id FROM claims WHERE project_id = %s AND claim_id %% 50 = 0 '
                "AND kind <> 'withdraw' ORDER BY claim_id",
                (project,),
            )
        seed.analyse(conn, 'claims')
        yield conn, project


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _problems(conn: Any, name: str, indexes: set[str], statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = [f'{name}: the plan does not use {i}' for i in sorted(indexes - used)]
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


def _expected(conn: Any, project: Any) -> list[int]:
    """The edited photos, found by a join instead of the statement's two index walks."""
    rows = conn.execute(
        'SELECT photo_key FROM photos p WHERE p.project_id = %(p)s AND ('
        'EXISTS (SELECT 1 FROM claims c WHERE c.photo_key = p.photo_key '
        "AND c.kind IN ('capture_corrected', 'text_set') AND c.op_id IS NOT NULL "
        'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)) '
        'OR EXISTS (SELECT 1 FROM membership_state m WHERE m.project_id = %(p)s '
        "AND m.subject_kind = 'photo' AND m.subject_key = p.photo_key AND m.source = 'human')) "
        'ORDER BY photo_key',
        {'p': project},
    ).fetchall()
    return [r[0] for r in rows]


async def test_the_paging_finds_every_edited_photo_once_and_each_statement_uses_its_index(
    library,
) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith(('SELECT', 'WITH')) and not binds_settings(
            statement
        ):
            captured.append((label['name'], statement, parameters))

    found: list[int] = []
    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            after = 0
            while True:
                label['name'] = 'edited photos'
                page = await library_sidecars.edited_photo_keys(session, project, after, PAGE)
                if not page:
                    break
                found += page
                after = page[-1]
            label['name'] = 'rows of a list'
            rows = await library_sidecars.sidecar_rows(session, found[:PAGE])
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    assert found == _expected(conn, project)
    assert found == sorted(set(found))
    assert 0 < len(rows) <= PAGE

    wanted = {
        'edited photos': {'ix_claims_photo', 'ix_membership_state_subject'},
        'rows of a list': set(),  # photos, photo_state and photo_capture by their primary keys
    }
    problems: list[str] = []
    seen = {name for name, _, _ in captured}
    problems += [f'{name}: no statement was captured' for name in wanted if name not in seen]
    for name, statement, parameters in captured:
        if name in wanted:
            problems += _problems(conn, name, wanted[name], statement, parameters)
    assert problems == []
