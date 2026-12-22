"""Plans of lane L-C2b's calendar reads (pending the wave run: needs PostgreSQL 18).

Each statement is the one ``src/db/repos/calendar_matches.py`` (or the changed tick statement of
``library_calendar.py``) sends, bound the way psycopg takes it; the plan must name the index of the statement and hold no
sequential scan of its table, for a project beside a neighbour of the same size (30,000 events, 30,000 entries, 20,000
matches). The statement that counts an event's photos (``shares``) reads ``membership_state`` and ``photo_state`` through
the library filter and is planned with the library's own world in ``tests/db/test_meanings_plans.py``'s fixture at the gate.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from typing import Any

import pytest
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import connect, plan_of
from _storage_seed import analyser

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import calendar
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import calendar_matches as repo, library_calendar
from src.domain import calendar_matching as cm


pytestmark = pytest.mark.db

ROWS = 30_000
PEOPLE = 5_000
ASK = 3
"""Entries or events asked for in one statement: a chunk of a sync is a few hundred, the plan is the same."""


def _sql(statement: Any) -> str:
    """A ``text()`` statement with its ``:name`` placeholders as psycopg's ``%(name)s``."""
    return re.sub(r'(?<!:):([a-z_][a-z_0-9]*)', r'%(\1)s', str(statement))


def _join(*parts: str) -> str:
    return ' '.join(parts)


def _first(conn: Any, sql: str, project: uuid.UUID) -> int:
    row = conn.execute(sql, (project,)).fetchone()
    assert row is not None
    return int(row[0])


CASES: tuple[tuple[str, str, Any], ...] = (
    ('ix_event_details_range', 'event_details', _sql(repo._CANDIDATE_EVENTS)),
    ('ix_calendar_events_start', 'calendar_events', _sql(repo._CANDIDATE_ENTRIES)),
    ('ix_calendar_events_date', 'calendar_events', _sql(repo._CANDIDATE_ENTRIES)),
    (
        'uq_calendar_events_source_external',
        'calendar_events',
        _join(
            'SELECT calendar_event_key FROM calendar_events WHERE project_id = %(p)s',
            "AND source_key = %(source)s AND external_id = ANY(ARRAY['e-5', 'e-6'])",
        ),
    ),
    (
        'pk_event_details',
        'event_details',
        _join(
            'SELECT entity_key, start_local, end_local, place_label FROM event_details',
            'WHERE project_id = %(p)s AND entity_key = ANY(%(events)s)',
        ),
    ),
    ('ix_calendar_matches_event_entity_key', 'calendar_matches', _sql(repo._REFS)),
    (
        # the count of an event's photos in an entry's window, over the library filter's conjuncts
        # the weight index shares the primary key's leading column, entity_key, and covers the read
        'pk_membership_state|membership_state_pkey|ix_membership_state_weight',
        'membership_state',
        _sql(repo.shares_statement(['s.project_id = CAST(:p AS uuid)', 's.trashed_at IS NULL'])),
    ),
    (
        'pk_photo_state|photo_state_pkey',
        'photo_state',
        _sql(repo.shares_statement(['s.project_id = CAST(:p AS uuid)', 's.trashed_at IS NULL'])),
    ),
    (
        # the smart-album rule field calendar_event: the photos of the events of accepted matches
        # the probe is by subject (project, kind, photo), so the subject index serves it, not the key
        'pk_membership_state|membership_state_pkey|ix_membership_state_subject',
        'membership_state',
        _join(
            'SELECT 1 FROM membership_state m WHERE m.project_id = %(p)s',
            "AND m.subject_kind = 'photo' AND m.subject_key = %(photo)s AND m.entity_key = ANY(%(events)s)",
        ),
    ),
    (
        # the tick's accounts: from the project's prefix of the account id index, or (as the planner takes it
        # for the project's few enabled calendars) from those calendars to their accounts by the primary key
        'uq_calendar_accounts_account_id|pk_calendar_accounts',
        'calendar_accounts',
        '__tick__',
    ),
    (
        'uq_calendar_matches_match_id',
        'calendar_matches',
        _join(
            "SELECT match_id FROM calendar_matches WHERE project_id = %(p)s AND state = 'suggested'",
            'AND match_id < %(after)s ORDER BY match_id DESC LIMIT 51',
        ),
    ),
    (
        'uq_calendar_matches_pair',
        'calendar_matches',
        _join(
            "DELETE FROM calendar_matches WHERE project_id = %(p)s AND state = 'suggested'",
            'AND calendar_event_key = ANY(%(entries)s)',
            'AND (calendar_event_key, event_entity_key)',
            'NOT IN (SELECT * FROM unnest(%(entries)s, %(events)s))',
        ),
    ),
    (
        'ix_calendar_matches_event_entity_key',
        'calendar_matches',
        _join(
            "DELETE FROM calendar_matches WHERE project_id = %(p)s AND state = 'suggested'",
            'AND event_entity_key = ANY(%(events)s)',
        ),
    ),
    # the recut under a tightened location policy: a page of the matches holding a place reason, and its rewrite
    ('uq_calendar_matches_match_id', 'calendar_matches', _sql(repo._PLACE_REASONS)),
    ('uq_calendar_matches_match_id', 'calendar_matches', repo._SET_REASONS),
    # L-K2: the named people an entry's title is read against, most photos first
    ('ix_entity_state_list', 'entity_state', _sql(repo._NAMED_PEOPLE)),
    # L-K2: the automatic accept of the entries of a run, by their pairs, and their calendars' album limits
    ('uq_calendar_matches_pair', 'calendar_matches', _sql(repo._AUTO_ACCEPT)),
    # L-K2: the matches a person decided, per calendar of an account (trust)
    ('uq_calendar_sources_account_external', 'calendar_sources', _sql(repo._TRUST_COUNTS)),
    ('uq_calendar_matches_pair', 'calendar_matches', _sql(repo._TRUST_COUNTS)),
    ('uq_calendar_events_source_external', 'calendar_events', _sql(repo._TRUST_COUNTS)),
    ('pk_calendar_events|calendar_events_pkey', 'calendar_events', _sql(repo._ALBUM_LIMITS)),
)  # fmt: skip

PEOPLE_PRESENT = _sql(
    repo.people_present_statement(['s.project_id = CAST(:p AS uuid)', 's.trashed_at IS NULL'])
)
"""Statement P-K2: a named person on a photo of an event inside an entry's window, by keys."""


def _load(conn: Any, project: uuid.UUID, base: int, det: int) -> None:
    p = {'p': project, 'base': base, 'n': ROWS, 'det': det, 'people': PEOPLE}
    for sql in (
        (
            'INSERT INTO entities (entity_key, project_id, kind) OVERRIDING SYSTEM VALUE '
            "SELECT %(base)s + g, %(p)s, 'event' FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
            'away_from_home, segmenter_version, analyser_id, place_label) SELECT %(base)s + g, %(p)s, '
            "TIMESTAMP '2019-01-01' + g * interval '1 hour', TIMESTAMP '2019-01-01' + g * interval '1 hour' "
            "+ interval '40 minutes', 3, false, 'v1', %(det)s, 'Sintra, Portugal' FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status, secret_ciphertext, '
            "secret_key_id) SELECT %(p)s, 'ics_url', 'a' || g, 'active', '\\x01'::bytea, 'k1' FROM generate_series(1, 20) g"
        ),
        (
            'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone, enabled) '
            'SELECT %(p)s, (SELECT min(account_key) FROM calendar_accounts WHERE project_id = %(p)s) + mod(g, 20), '
            "'c-' || g, 't', 'UTC', true FROM generate_series(1, 200) g"
        ),
        (
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_at, start_date, '
            'time_zone, event_type, status, visibility, updated_at) SELECT %(p)s, '
            '(SELECT min(source_key) FROM calendar_sources WHERE project_id = %(p)s) + mod(g, 200), '
            "'e-' || g, 's', CASE WHEN mod(g, 5) <> 0 THEN TIMESTAMPTZ '2019-01-01' + g * interval '1 hour' END, "
            "CASE WHEN mod(g, 5) = 0 THEN DATE '2019-01-01' + (g / 24) END, 'UTC', 'default', 'confirmed', "
            "'default', now() FROM generate_series(1, %(n)s) g"
        ),
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, provider_subject, status, '
            "secret_ciphertext, secret_key_id) SELECT %(p)s, 'google', 'g-' || g, 'sub-' || g || '-' || %(base)s, "
            "'active', '\\x01'::bytea, 'k1' "
            'FROM generate_series(1, 5000) g'
        ),
        (
            'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
            "SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '1 hour', 1, now() "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, weight) '
            "SELECT %(base)s + 1 + mod(g, %(n)s), %(p)s, 'photo', %(base)s + g, 'machine', 0.5 "
            'FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO entities (entity_key, project_id, kind) OVERRIDING SYSTEM VALUE '
            "SELECT %(base)s + 40000 + g, %(p)s, 'person' FROM generate_series(1, %(people)s) g"
        ),
        (
            'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, member_count, '
            "revision, updated_at) SELECT %(base)s + 40000 + g, %(p)s, 'person', "
            "CASE WHEN mod(g, 3) = 0 THEN NULL ELSE 'person ' || g END, 'p' || g, 'active', mod(g, 1000), 1, now() "
            'FROM generate_series(1, %(people)s) g'
        ),
        (
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
            "SELECT %(p)s, %(base)s + g, gen_random_uuid(), %(det)s, '{0.1,0.1,0.3,0.3}', "
            'array_fill(0.5::real, ARRAY[10]), 0.9 FROM generate_series(1, %(n)s) g'
        ),
        (
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
            "SELECT face_key, project_id, %(base)s + 40000 + 1 + mod(photo_key, %(people)s), 'assigned' "
            'FROM faces WHERE project_id = %(p)s'
        ),
        (
            'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, reasons, state) '
            "SELECT %(p)s, e.calendar_event_key, %(base)s + 1 + mod(e.calendar_event_key, %(n)s), 0.8, '[]', "
            "CASE WHEN mod(e.calendar_event_key, 10) = 0 THEN 'suggested' ELSE 'accepted' END "
            'FROM (SELECT calendar_event_key FROM calendar_events WHERE project_id = %(p)s LIMIT 20000) e'
        ),
    ):
        conn.execute(sql, p)


@pytest.fixture(scope='module')
def planner(pg):
    with connect(pg) as conn:
        det = analyser(conn)
        project = make_project(conn, f'cal-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'cal-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        _load(conn, project, 0, det)
        _load(conn, other, 1_000_000, det)
        conn.execute('RESET session_replication_role')
        analyse(
            conn,
            'event_details',
            'calendar_accounts',
            'calendar_events',
            'calendar_matches',
            'calendar_sources',
            'entity_state',
            'faces',
            'face_state',
        )
        source = _first(
            conn, 'SELECT min(source_key) FROM calendar_sources WHERE project_id = %s', project
        )
        account = _first(
            conn, 'SELECT min(account_key) FROM calendar_accounts WHERE project_id = %s', project
        )
        low = _first(
            conn,
            'SELECT min(calendar_event_key) FROM calendar_events WHERE project_id = %s',
            project,
        )
        start = dt.datetime.fromisoformat('2022-06-13T10:00:00')
        entries = list(range(low + 5000, low + 5000 + ASK))
        events = list(range(5000, 5000 + ASK))
        base_photo = 0
        entry_ids = [
            r[0]
            for r in conn.execute(
                'SELECT calendar_event_id FROM calendar_events WHERE calendar_event_key = ANY(%s)',
                (entries,),
            ).fetchall()
        ]
        yield (
            conn,
            {
                'p': project,
                'source': source,
                'keys': entries,
                'entries': entries,
                'events': events,
                'los': [start + dt.timedelta(days=i) for i in range(ASK)],
                'his': [start + dt.timedelta(days=i, hours=8) for i in range(ASK)],
                **repo.entry_bounds(
                    [(start + dt.timedelta(days=i), start + dt.timedelta(days=i, hours=8))
                     for i in range(ASK)]
                ),
                'skipped': ['focusTime', 'outOfOffice', 'workingLocation'],
                'span': repo.MAX_EVENT_DAYS,
                'slack': repo.SLACK_HOURS,
                'after': uuid.UUID(int=(1 << 127)),
                'ks': entries,
                'evs': events,
                'photo': base_photo + 5000,
                'entry_ids': entry_ids,
                'account': account,
                'exclude': [-1],
                'held': json.dumps([{'label': cm.PLACE_LABEL}]),
                'ids': [uuid.UUID(int=i + 1) for i in range(ASK)],
                'reasons': ['[]'] * ASK,
                'limit': repo.NAMED_PEOPLE_LIMIT,
                'persons': [40_001 + i for i in range(ASK)],
                'owning': ['assigned', 'confirmed'],
            },
        )  # fmt: skip


@pytest.mark.parametrize(
    ('index', 'table', 'statement'), CASES, ids=[c[0] + str(i) for i, c in enumerate(CASES)]
)
def test_each_calendar_matching_statement_uses_its_index_and_never_scans_its_table(
    planner, index: str, table: str, statement: Any
) -> None:
    conn, params = planner
    if isinstance(statement, str) and statement == '__tick__':
        found = plan_of(conn, library_calendar.syncable_statement(params['p']))
    else:
        found = plan_of(conn, statement, params)
    assert any(name in found for name in index.split('|')) or (
        index == 'pk_event_details' and 'event_details_pkey' in found
    ), found
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


def test_the_candidate_events_floor_is_an_index_condition_not_a_filter(planner) -> None:
    """``start_local >= lo - make_interval(..)`` is not leakproof, so under row-level security it was a filter
    after the range scan; computed beside the window it is a plain comparison and part of the index condition."""
    conn, params = planner
    found = plan_of(conn, _sql(repo._CANDIDATE_EVENTS), params)
    cond = next(
        line for line in found.splitlines() if 'Index Cond' in line and 'start_local <' in line
    )
    assert 'start_local >=' in cond, found


def test_the_calendar_event_rule_reads_the_accepted_matches_by_the_entry_id(planner) -> None:
    """The keys subquery of the ``calendar_event`` rule field, built by the family itself: the entries by
    ``uq_calendar_events_event_id`` and their matches by ``uq_calendar_matches_pair``, no scan of either."""
    conn, params = planner
    binder = Binder()
    keys = calendar._accepted_events(
        'in', [str(i) for i in params['entry_ids']], LibraryScope(project_id=params['p']), binder
    )
    found = plan_of(conn, f'SELECT {_sql(keys)}', {**binder.params})
    assert 'uq_calendar_events_event_id' in found, found
    assert 'Seq Scan on calendar_events' not in found, found
    assert 'Seq Scan on calendar_matches' not in found, found


def test_the_people_on_a_pairs_photos_are_read_by_keys_with_no_scan_of_the_large_tables(
    planner,
) -> None:
    """The statement that says which named person is on a photo of the event inside the window: the event's
    photos by the primary key of ``membership_state``, their photo rows and faces by their keys
    (the weight index leads with the same ``entity_key`` and covers the read, as in the ``shares`` case above)."""
    conn, params = planner
    found = plan_of(conn, PEOPLE_PRESENT, params)
    for table in ('membership_state', 'photo_state', 'faces', 'face_state'):
        assert f'Seq Scan on {table}' not in found, found
        assert f'Parallel Seq Scan on {table}' not in found, found
    members = ('membership_state_pkey', 'pk_membership_state', 'ix_membership_state_weight')
    assert any(n in found for n in members), found
    assert 'ix_faces_photo_key' in found, found
