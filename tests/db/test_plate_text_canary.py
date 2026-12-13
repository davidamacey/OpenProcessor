"""The canary of plate text (pending the wave run; needs PostgreSQL 18).

A marker is planted through the paths production uses, in a library in ``raw``: the region stage's
write of a worker's reading, a drawn box with text, a typed reading (one of them undone), a vote's rows
(``vote_rows`` then ``write_votes``), a person's text edit through ``run_one`` and ``patch_builder``
(the route's own writer, which opens an operation row); beside them a whole-photo copy-text line on a
box, which carries a marker of its own and is the control that a purge keeps copy text. The failing-write
path runs with the marker too: a statement that violates a constraint with the marker in its row, its
text logged with its traceback, and the request line of a search by the marker.

Before the purge the test asserts the marker is present in exactly the sinks ``INTERFACE.md`` section 4
names as storing text (S1 to S4), and nowhere else in the two schemas. A constraint violation in
``box_texts`` carries no row in its error (the table has forced row security, so PostgreSQL leaves
the row out of ``DETAIL``): the test proves that. The log and job-message controls use a handler's
text in the shape of ``psql`` (``DETAIL:  Failing row contains (...)``) built with the marker, so the
absence below proves something. After the purge a scan of every
text, JSON, text-array and text-search column of the schemas ``public`` and ``txt`` finds the plate
markers nowhere (the copy-text line's marker is still where it was),
the export manifest line built from the stored boxes never held it, and no rendered log line or job
message holds it. The scan covers the ``character varying``, ``text``, ``json``, ``jsonb``, ``tsvector``
and ``text[]`` columns (``TEXT_COLUMNS``): the schemas hold no ``bytea``, ``character`` or user-defined
text column, and a new one is added to the list with its table. Combine, clone and send are covered by
their own tests (``tests/projects/combine/test_combine_item_copy.py``, ``test_clone_settings``): each
needs a second bound project. Synthetic marker only.
"""

from __future__ import annotations

import asyncio
import io
import logging
import uuid
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import psycopg
import pytest
import structlog
from _plate_text_world import holders, marked_profile, marks, planted, switch_mode
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.core import logging as app_logging
from src.db.repos import vote_results
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.erasure import set_guard
from src.db.repos.export_reads import _line
from src.db.repos.region_text import open_run
from src.db.session import async_session_factory, project_tx
from src.domain.region_text import VoteReading, lookalike_key
from src.services.curation import plate_text_purge as purge
from src.services.curation.crop_listing import crop_records_by_ids
from src.services.curation.plate_text_mode import (
    PlateTextOffError,
    project_mode,
    require_text_admitted,
)
from src.services.curation.region_box_edits import patch_builder
from src.services.curation.region_text_vote import Frame, VotePlan, vote_rows
from src.services.record import human
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.tasks.runtime.job_error import failure_message


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'marked_profile')]
__all__ = ['marked_profile', 'planted']

SCHEMAS = ('public', 'txt')
TEXT_COLUMNS = (
    "(c.data_type IN ('text', 'character varying', 'jsonb', 'json', 'tsvector') "
    "OR c.udt_name = '_text')"
)
STORING = {
    'public.box_texts',
    'public.box_state',
    'public.claims',
    'public.photo_search',
    'txt.item_box_text',
}
"""The sinks S1 to S4 of the table in ``INTERFACE.md`` section 4: where plate text may be. The whole-photo
line on a box is copy text and not one of them (plan 15b)."""
COPY_TEXT_HOMES = {'public.text_lines', 'public.photo_search'}
"""Where the copy-text line's own marker (``marks(project).line``) is stored."""


def tables_holding(conn: Any, stem: str, *, copy_text: bool = False) -> set[str]:
    """Every base table of the schemas with a text-bearing column that holds a plate marker of ``stem``
    (the world's own marker prefix, see ``marks``; the copy-text line's marker, the fourth, is left out), or
    with ``copy_text`` only that marker (:func:`tables_matching`; the superuser sees every row, those
    of every other test's project too, which is why each world has a stem of its own)."""
    # the fragment copy holds the look-alike key of a reading, which is plate text too
    pattern = f'{stem}4' if copy_text else f'({stem}|{lookalike_key(stem)})[^4]'
    return tables_matching(conn, pattern)


def tables_matching(conn: Any, pattern: str) -> set[str]:
    """Every base table of the schemas with a text-bearing column whose upper-cased text matches the regular
    expression ``pattern``, by a scan of each such column."""
    columns: dict[str, list[str]] = {}
    listing = (
        'SELECT c.table_schema, c.table_name, c.column_name FROM information_schema.columns c '
        'JOIN information_schema.tables t ON t.table_schema = c.table_schema '
        "AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE' "
        f'WHERE c.table_schema = ANY(%s) AND {TEXT_COLUMNS}'  # nosec B608
    )
    for schema, table, column in conn.execute(listing, (list(SCHEMAS),)):
        columns.setdefault(f'{schema}.{table}', []).append(column)
    found: set[str] = set()
    for qualified, names in columns.items():
        schema, table = qualified.split('.')
        test = sql.SQL(' OR ').join(
            sql.SQL('upper({}::text) ~ {}').format(sql.Identifier(n), sql.Placeholder())
            for n in names
        )
        query = sql.SQL('SELECT 1 FROM {} WHERE {} LIMIT 1').format(
            sql.Identifier(schema, table), test
        )
        if conn.execute(query, [pattern] * len(names)).fetchone() is not None:
            found.add(qualified)
    return found


class Taps:
    """The application's own rendering of every log line, and the raw text of the same records."""

    def __init__(self) -> None:
        self.app = io.StringIO()
        self.raw = io.StringIO()


@pytest.fixture
def logs() -> Any:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    access_filters = list(logging.getLogger(app_logging.ACCESS_LOGGER).filters)
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    taps = Taps()
    app_tap = logging.StreamHandler(taps.app)
    app_tap.setFormatter(root.handlers[0].formatter)
    raw_tap = logging.StreamHandler(taps.raw)
    root.addHandler(app_tap)
    root.addHandler(raw_tap)
    yield taps
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.getLogger(app_logging.ACCESS_LOGGER).filters[:] = access_filters
    structlog.reset_defaults()


async def _ids(project: uuid.UUID) -> SimpleNamespace:
    async with async_session_factory()() as session, project_tx(session, project):
        row = (
            await session.execute(
                text(
                    'SELECT i.item_key, i.crop_id, i.photo_key, rb.box_key FROM items i '
                    'JOIN region_boxes rb ON rb.item_key = i.item_key LIMIT 1'
                )
            )
        ).one()
        return SimpleNamespace(
            item=row.item_key, crop=row.crop_id, photo=row.photo_key, box=row.box_key
        )


async def vote_in(project: uuid.UUID, ids: SimpleNamespace) -> None:
    """The rows of a vote (``vote_rows``: the vote's own row builder) written by ``write_votes``."""
    plan = VotePlan('best_frame', 'capture_window', 5.0, 2, 0.0)
    voted = marks(project).voted
    machine = Frame(ids.item, ids.box, None, voted, False, VoteReading(voted, 0.9, 0.9), None)
    typed = Frame(ids.item, ids.box + 10_000, None, voted, True, None, None)
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await get_or_create_analyser(
            session, kind='text_vote', name=plan.method, version='vote-1', params=plan.params
        )
        run = await open_run(
            session,
            project,
            trigger='vote',
            reader=plan.method,
            reader_version='vote-1',
            created_by='job',
            params=plan.params,
        )
        rows, _outcome = vote_rows([machine, typed], plan, analyser, run, project)
        assert rows, 'the vote built no row: the canary planted nothing'
        await vote_results.write_votes(session, project, rows)
        await apply(
            session,
            project,
            item_keys=[ids.item],
            context=await fold_context(session, project),
        )


async def route_edit(project: uuid.UUID, ids: SimpleNamespace) -> None:
    """A person's text edit of the drawn box through the writer of ``PATCH /crops/{id}/regions/{box}``:
    it opens an operation row and writes the claim."""

    routed = marks(project).routed

    async def build_for(_session: Any, op_id: str) -> Any:
        return patch_builder('b8', state=None, text=routed, expected_revision=None, op_id=op_id)

    done = await human.run_one(
        project,
        ids.crop.hex,
        kind='region_edit',
        created_by='canary',
        params={'selected': 1, 'box_id': 'b8'},
        build_for=build_for,
    )
    assert done.status == 'written', done


async def export_line(project: uuid.UUID, ids: SimpleNamespace) -> tuple[str, bool]:
    """The manifest line of the item and whether the stored record it was built from holds the marker."""
    async with async_session_factory()() as session, project_tx(session, project):
        [record] = await crop_records_by_ids(session, project, [ids.crop])
    row = SimpleNamespace(
        photo_key=ids.photo,
        item_key=ids.item,
        image_id=uuid.uuid4(),
        crop_id=ids.crop,
        storage_key='k/1.jpg',
        bbox=[0.1, 0.1, 0.9, 0.9],
        class_id=None,
        class_name=None,
        holdout=False,
        dataset_split=None,
        source_stem=None,
        stratum='s',
        hard_negative=False,
        photo_items=1,
        region_status='detected',
    )
    held = any(marks(project).stem in str(vars(b)) for b in record.boxes)
    return _line(row, record), held


async def failing_write(project: uuid.UUID, ids: SimpleNamespace) -> IntegrityError:
    """A write of a reading that violates a constraint (a missing reader), so the database's error
    text names the whole row, marker included: what a failed job's worker would raise."""
    async with async_session_factory()() as session, project_tx(session, project):
        try:
            await session.execute(
                text(
                    'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text) '
                    'VALUES (:box, :project, NULL, 1, :marker)'
                ),
                {'box': ids.box, 'project': project, 'marker': marks(project).failed},
            )
        except IntegrityError as exc:
            return exc
    msg = 'the failing write did not fail'
    raise AssertionError(msg)


def plant_real_paths(project: uuid.UUID) -> SimpleNamespace:
    """The vote and the route edit run while the library is in ``raw``, as they would in life (in
    ``off`` the write gate refuses a reading); the mode goes back to ``off`` afterwards."""
    asyncio.run(switch_mode(project, 'raw'))
    ids = asyncio.run(_ids(project))
    asyncio.run(vote_in(project, ids))
    asyncio.run(route_edit(project, ids))
    asyncio.run(switch_mode(project, 'off'))
    return ids


async def search_refused(project: uuid.UUID) -> None:
    """In ``off`` the library's mode reads ``off`` and a search of plate text is refused."""
    async with async_session_factory()() as session, project_tx(session, project):
        mode = await project_mode(session, project)
    assert mode == 'off'
    with pytest.raises(PlateTextOffError):
        require_text_admitted(mode, marked=True)


async def run_chunk(project: uuid.UUID, photo_key: int, row: uuid.UUID) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await set_guard(session, row)
        await purge.purge_chunk(session, project, [photo_key], ())


def reported_detail(error: IntegrityError) -> str | None:
    """The ``DETAIL`` PostgreSQL sent with the error (``Error.diag.message_detail``, psycopg 3 keeps it
    apart from ``str(error)``; https://www.psycopg.org/psycopg3/docs/api/errors.html), or ``None`` when
    the server withheld it."""
    return cast('psycopg.Error', error.orig).diag.message_detail


def handler_text(error: IntegrityError, project: uuid.UUID, ids: SimpleNamespace) -> str:
    """The text a handler would write if the database did send the row, in the shape of ``psql`` and the
    server log (``message``, then ``DETAIL:  Failing row contains (...)``). The server withholds it
    here (row security, see the first test), so this is built from the real primary message and the
    row that was written: it is the shape the redaction of ``DETAIL`` exists for, and the vehicle that
    carries the marker into the raw log and a job message."""
    row = f'({ids.box}, {project}, null, 1, {marks(project).failed})'
    return f'{error.orig}\nDETAIL:  Failing row contains {row}.'


class Paths(NamedTuple):
    """What the read and failure paths produced: the export line, the job message of the failed
    statement, the job message of a handler that re-raised the detail, and that text."""

    line: str
    message: str
    wrapped: str
    detail: str


def read_paths(project: uuid.UUID, ids: SimpleNamespace) -> Paths:
    """Drive the read and failure paths: the export line, a failing write, its log with a traceback
    and a log of the detail (what a handler that prints the row would write), the job messages, a
    request line of a search by the marker."""
    line, _held = asyncio.run(export_line(project, ids))
    error = asyncio.run(failing_write(project, ids))
    detail = handler_text(error, project, ids)
    journal = logging.getLogger('canary.job')
    try:
        raise error
    except IntegrityError:
        journal.exception('job_handler_failed job_id=%s', uuid.uuid4())
    journal.error('job_handler_failed with the detail of the database: %s', detail)
    access = logging.getLogger(app_logging.ACCESS_LOGGER)
    path = f'/curation/projects/p/crops?region_text={marks(project).searched}&limit=5'
    access.info('%s - "%s %s HTTP/%s" %d', '10.0.0.1:5000', 'GET', path, '1.1', 200)
    return Paths(
        line=line,
        message=failure_message(error),
        wrapped=failure_message(RuntimeError(detail)),
        detail=detail,
    )


def test_before_the_purge_the_marker_is_in_the_storing_sinks_and_the_error_withholds_the_row(
    planted: Any, pg_env: Any, logs: Taps
) -> None:
    """``box_texts`` has forced row-level security, and PostgreSQL leaves the failing row out of an
    error's ``DETAIL`` for such a relation (``ExecBuildSlotValueDescription``,
    https://www.postgresql.org/docs/current/ddl-rowsecurity.html): a violation that has the marker in
    its row reports neither the row nor the marker, whatever a handler prints."""
    project, _photo, _row = planted
    stem = marks(project).stem
    ids = plant_real_paths(project)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        found = tables_holding(conn, stem)
        secured = conn.execute(
            'SELECT relrowsecurity AND relforcerowsecurity FROM pg_class '
            "WHERE oid = 'box_texts'::regclass"
        ).fetchone()
    assert found == STORING, f'a sink the table does not name holds text: {sorted(found - STORING)}'
    _line_text, held = asyncio.run(export_line(project, ids))
    assert held, 'the stored record holds no reading: the export check proved nothing'
    assert secured == (True,), 'box_texts has no forced row security: the detail may hold the row'
    error = asyncio.run(failing_write(project, ids))
    detail = reported_detail(error)
    assert 'Failing row contains' not in f'{error.orig} {detail}'
    assert stem not in f'{error.orig} {detail}'


def test_after_the_purge_no_table_no_log_line_no_job_message_and_no_export_holds_the_marker(
    planted: Any, pg_env: Any, logs: Taps
) -> None:
    project, photo_key, row = planted
    own = marks(project)
    stem = own.stem
    ids = plant_real_paths(project)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        assert tables_holding(conn, stem) == STORING, 'the marker is not planted: nothing to purge'
        copy_before = tables_holding(conn, stem, copy_text=True)
    assert copy_before >= COPY_TEXT_HOMES, 'the copy-text control is not planted'
    paths = read_paths(project, ids)
    # The controls: a handler's text with the row reaches a tap that does not scrub (the raw one) with
    # the marker, and re-raised it would carry the marker into a job message. The database itself
    # sends no row (the first test), the engine hides the statement's parameters and the logger cuts
    # the query string: the traceback and the access line never held the marker.
    assert stem in logs.raw.getvalue(), 'the control: the unscrubbed log holds the marker'
    assert stem in paths.detail, 'the control: the text a handler could re-raise holds the marker'
    assert own.searched not in logs.raw.getvalue(), 'the access log kept the query string'
    asyncio.run(run_chunk(project, photo_key, row))
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        assert tables_holding(conn, stem) == set()
        assert tables_holding(conn, stem, copy_text=True) == copy_before, (
            'the purge removed copy text'
        )
    assert set(asyncio.run(holders(project)).values()) == {0}
    asyncio.run(search_refused(project))
    rendered = logs.app.getvalue()
    assert rendered.strip(), 'nothing was rendered: the log check proved nothing'
    assert stem not in rendered
    assert 'DETAIL:' in rendered, 'the detail line was not logged: the scrub proved nothing'
    assert stem not in paths.line
    assert stem not in paths.message
    assert stem not in paths.wrapped
    assert paths.message.startswith('IntegrityError: ')
    assert 'SQLSTATE' in paths.message
    assert paths.wrapped.startswith('RuntimeError: ')
