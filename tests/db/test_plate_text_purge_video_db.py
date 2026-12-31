"""The purge and retention of the plate text of videos against PostgreSQL (pending the wave run).

A library holds, beside its photos, plate readings of video still boxes (``still_box_texts``) folded onto ``region`` boxes
of ``video_still_boxes``, alerts found by plate text (``identity_kind = 'text'``), an alert found by look, and the person's
known vehicles (``following_known``). A purge chunk empties every plate-text store and keeps the boxes, the look alert and
the neighbour project's rows; a retention chunk takes only the boxes whose readings are all older than the bound and the
text alerts last touched before it, and keeps a box with one newer reading and every known vehicle. A second chunk finds
nothing. The plans of the statements are explained as the application role with sequential scans off, because the tables
of this world are too small for the planner to prefer an index: the question is whether the index can serve the statement.
Synthetic marks.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import new_project
from _site_plan import plan_of

from src.db.repos import erasure_text, plate_text_purge as rows
from src.db.session import async_session_factory, project_tx
from src.services.curation import plate_text_purge as purge


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

OLD, NEW = 60, 1
"""Days since a reading was made; the retention bound of the tests is 30."""


class World:
    def __init__(self, project: uuid.UUID) -> None:
        self.project = project
        self.old_boxes: list[int] = []
        self.new_box = 0
        self.mixed_box = 0
        self.alerts: dict[str, int] = {}
        self.photo = 0
        self.analyser = 0


def _reading(
    conn: Any, project: uuid.UUID, box: int, reader: str, days: int, analyser: int
) -> None:
    conn.execute(
        'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, tier, read_at) '
        "VALUES (%s, %s, %s, %s, 'AB1234', 'confident', now() - make_interval(days => %s))",
        (box, reader, project, analyser, days),
    )


def _alert(conn: Any, project: uuid.UUID, kind: str, days: int) -> int:
    return seed.scalar(
        conn,
        'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, n_sightings, '
        'n_episodes, n_places, n_turns, rule_digest, updated_at) VALUES (%s, %s, now(), now(), 0, 0, 1, 1, 1, 0, '
        "'d', now() - make_interval(days => %s)) RETURNING alert_key",
        (project, kind, days),
    )


def _world(conn: Any, project: uuid.UUID) -> World:
    w = World(project)
    photo = seed.photo(conn, project, 'clip')
    analyser = seed.analyser(conn, 'video_objects', 'pv1.objects', '1')
    w.photo, w.analyser = photo, analyser
    frame = seed.scalar(
        conn,
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 1, 0) '
        'RETURNING video_frame_key',
        (project, photo),
    )
    parent = seed.scalar(
        conn,
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9) RETURNING still_box_key",
        (project, photo, frame, analyser),
    )
    boxes = [
        seed.scalar(
            conn,
            'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
            'class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) VALUES (%s, %s, '
            "%s, 'region', %s, 1, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, %s, 'AB1234', 'AB1234', 'confident') "
            'RETURNING still_box_key',
            (project, photo, frame, ordinal, analyser, parent),
        )
        for ordinal in range(1, 5)
    ]
    w.old_boxes, w.new_box, w.mixed_box = boxes[:2], boxes[2], boxes[3]
    for box in w.old_boxes:
        _reading(conn, project, box, 'ocr', OLD, analyser)
        _reading(conn, project, box, 'line_reader', OLD, analyser)
    _reading(conn, project, w.new_box, 'ocr', NEW, analyser)
    _reading(conn, project, w.mixed_box, 'ocr', OLD, analyser)
    _reading(conn, project, w.mixed_box, 'line_reader', NEW, analyser)
    w.alerts = {
        'text_old': _alert(conn, project, 'text', OLD),
        'text_new': _alert(conn, project, 'text', NEW),
        'look': _alert(conn, project, 'look', OLD),
    }
    conn.execute(
        'INSERT INTO following_known (project_id, text_fold) VALUES (%s, %s), (%s, %s)',
        (project, 'KNOWN1', project, 'KNOWN2'),
    )
    return w


@pytest.fixture
def worlds(pg_env: Any) -> tuple[World, World]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        return _world(conn, new_project(conn)), _world(conn, new_project(conn))


PAD_FRAMES, PAD_PER_FRAME, PAD_TEXTS = 1_000, 10, 40


def _pad(conn: Any, w: World) -> None:
    """Many object boxes with a reading each, and some region boxes with a text: against a table of a dozen rows the planner may prefer
    any index, against these only the index the statement is written for is the cheap way in."""
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) '
        'SELECT %s, %s, g, 0 FROM generate_series(2, %s) g',
        (w.project, w.photo, PAD_FRAMES + 1),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) SELECT %s, %s, f.video_frame_key, 'object', o, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9 FROM video_frames f, generate_series(0, %s) o "
        'WHERE f.project_id = %s AND f.t_s > 1',
        (w.project, w.photo, w.analyser, PAD_PER_FRAME - 1, w.project),
    )
    # more region boxes with a text: with the four of the world alone the index of the texts is as cheap a way to them as
    # the primary key, and the planner took either (a text costs 16 ms to index, so no more than decide it)
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        'class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) '
        "SELECT b.project_id, b.photo_key, b.video_frame_key, 'region', 0, 1, 'plate', b.analyser_id, "
        "'{0.2,0.2,0.3,0.25}', 0.8, b.still_box_key, 'CD5678', 'CD5678', 'confident' "
        'FROM video_still_boxes b JOIN video_frames f USING (video_frame_key) '
        "WHERE b.project_id = %s AND b.source = 'object' AND b.ordinal = 0 AND f.t_s BETWEEN 2 AND %s",
        (w.project, PAD_TEXTS + 1),
    )
    conn.execute(
        'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, tier, read_at) '
        "SELECT b.still_box_key, 'ocr', b.project_id, %s, 'AB1234', 'confident', now() "
        'FROM video_still_boxes b JOIN video_frames f USING (video_frame_key) WHERE b.project_id = %s AND f.t_s > 1',
        (w.analyser, w.project),
    )
    for table in ('video_frames', 'video_still_boxes', 'still_box_texts'):
        conn.execute(f'ANALYZE {table}')  # nosec B608  fixed names


@pytest.fixture
def planned_worlds(pg_env: Any) -> tuple[World, World]:
    """The two worlds with the padding, for the tests that read a plan."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        pair = _world(conn, new_project(conn)), _world(conn, new_project(conn))
        for w in pair:
            _pad(conn, w)
        return pair


def _chunk(project: uuid.UUID, retention_days: int | None = None) -> dict[str, int]:
    async def run() -> dict[str, int]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await purge.purge_video_chunk(session, project, retention_days)

    return asyncio.run(run())


def _held(pg_env: Any, w: World) -> dict[str, Any]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:

        def n(sql: str) -> int:
            return seed.scalar(conn, sql, (w.project,))

        return {
            'readings': n('SELECT count(*) FROM still_box_texts WHERE project_id = %s'),
            'region_boxes': n(
                "SELECT count(*) FROM video_still_boxes WHERE project_id = %s AND source = 'region'"
            ),
            'texted_boxes': n(
                'SELECT count(*) FROM video_still_boxes WHERE project_id = %s AND text_fold IS NOT NULL'
            ),
            'text_alerts': n(
                "SELECT count(*) FROM following_alerts WHERE project_id = %s AND identity_kind = 'text'"
            ),
            'look_alerts': n(
                "SELECT count(*) FROM following_alerts WHERE project_id = %s AND identity_kind = 'look'"
            ),
            'known': n('SELECT count(*) FROM following_known WHERE project_id = %s'),
        }


def test_a_purge_chunk_empties_every_plate_text_store_and_keeps_the_boxes_and_the_neighbour(
    pg_env: Any, worlds: tuple[World, World]
) -> None:
    mine, other = worlds
    before = _held(pg_env, other)
    moves = _chunk(mine.project)
    assert moves == {
        'video_readings_deleted': 7,
        'video_boxes_cleared': 4,
        'text_alerts_deleted': 2,
        'known_deleted': 2,
    }
    assert _held(pg_env, mine) == {
        'readings': 0,
        'region_boxes': 4,
        'texted_boxes': 0,
        'text_alerts': 0,
        'look_alerts': 1,
        'known': 0,
    }
    assert _held(pg_env, other) == before
    assert not any(_chunk(mine.project).values())


def test_a_retention_chunk_takes_old_boxes_and_alerts_and_keeps_the_rest(
    pg_env: Any, worlds: tuple[World, World]
) -> None:
    mine, other = worlds
    before = _held(pg_env, other)
    moves = _chunk(mine.project, 30)
    assert moves == {
        'video_readings_deleted': 4,
        'video_boxes_cleared': 2,
        'text_alerts_deleted': 1,
        'known_deleted': 0,
    }
    held = _held(pg_env, mine)
    assert held['readings'] == 3  # the new box's reading and the mixed box's two stay
    assert held['texted_boxes'] == 2  # the new box and the mixed box
    assert (held['text_alerts'], held['look_alerts'], held['known']) == (1, 1, 2)
    assert _held(pg_env, other) == before
    assert not any(_chunk(mine.project, 30).values())


def test_the_counts_and_the_left_probe_see_the_video_stores(
    pg_env: Any, worlds: tuple[World, World]
) -> None:
    mine, _other = worlds

    async def read() -> tuple[dict[str, int], dict[str, int], bool, bool]:
        async with async_session_factory()() as session, project_tx(session, mine.project):
            return (
                await rows.video_counts(session, mine.project),
                await rows.video_left(session, mine.project),
                await rows.video_before(session, mine.project, 30),
                await rows.video_before(session, mine.project, 90),
            )

    counts, left, before_30, before_90 = asyncio.run(read())
    assert counts == {
        'still_box_texts': 7,
        'video_box_text': 4,
        'text_alerts': 2,
        'known_vehicles': 2,
    }
    assert left == dict.fromkeys(rows.VIDEO_SINKS, 1)
    assert before_30 is True
    assert before_90 is False


def _super(pg_env: Any) -> Any:
    return psycopg.connect(pg_env.conninfo('super'), autocommit=True)


@pytest.mark.parametrize(
    ('statement', 'index', 'params'),
    [
        (rows.DELETE_VIDEO_READINGS, 'ix_still_box_texts_project_id', {'limit': 1000}),
        (rows.VIDEO_BOXES_READ_BEFORE, 'ix_still_box_texts_read', {'days': 30, 'limit': 1000}),
        (rows.CLEAR_TEXT_BOXES, 'ix_video_still_boxes_text', {'limit': 1000}),
        (rows.DELETE_TEXT_ALERTS, 'ix_following_alerts_text', {'limit': 1000}),
        (rows.DELETE_TEXT_ALERTS_BEFORE, 'ix_following_alerts_text', {'days': 30, 'limit': 1000}),
        (rows.DELETE_KNOWN, 'pk_following_known', {'limit': 1000}),
        (rows.VIDEO_BEFORE, 'ix_still_box_texts_read', {'days': 30}),
        (rows.VIDEO_LEFT, 'ix_following_alerts_text', {}),
        (rows.VIDEO_COUNTS, 'ix_following_alerts_text', {}),
    ],
    ids=lambda v: v if isinstance(v, str) else '',
)
def test_each_statement_is_served_by_an_index_that_starts_with_the_project(
    pg_env: Any,
    planned_worlds: tuple[World, World],
    statement: Any,
    index: str,
    params: dict[str, Any],
) -> None:
    mine, _other = planned_worlds
    with _super(pg_env) as conn:
        plan = plan_of(
            conn,
            statement.text,
            {'project': mine.project, **params},
            project=mine.project,
            small=True,
        )
    assert index in plan, plan


def test_the_statements_that_take_keys_use_the_primary_keys(
    pg_env: Any, planned_worlds: tuple[World, World]
) -> None:
    mine, _other = planned_worlds
    for statement, index in (
        (rows.DELETE_READINGS_OF, 'pk_still_box_texts'),
        (rows.CLEAR_BOX_TEXT, 'pk_video_still_boxes'),
    ):
        with _super(pg_env) as conn:
            plan = plan_of(
                conn,
                statement.text,
                {'project': mine.project, 'keys': mine.old_boxes},
                project=mine.project,
                small=True,
            )
        assert index in plan, plan


def test_the_erasure_of_region_boxes_reads_the_partial_index_of_boxes_with_a_parent(
    pg_env: Any, planned_worlds: tuple[World, World]
) -> None:
    mine, _other = planned_worlds
    with _super(pg_env) as conn:
        plan = plan_of(
            conn,
            erasure_text.DELETE_REGION_BOXES.text,
            {'project': mine.project, 'limit': 1000},
            project=mine.project,
            small=True,
        )
    assert 'ix_video_still_boxes_parent' in plan, plan
