"""``0058_identity_text_library`` on an install at ``0057_vector_key_cover``, up and down, and the two-edit search
it adds (pending the wave run: needs PostgreSQL 18).

The installed state is the head with ``0058`` taken away by Alembic's downgrade: the text copies hold folds and no
keys, the old writer is in place, the share tables have no switch and the three closed lists are the old ones.
Upgraded again the keys of every stored fold are filled (by the chunked backfill), the index is valid, the new
values pass the checks and ``txt.near_folds`` finds a variant two wrong characters away and no further, for every
token of a seeded set (checked against a Levenshtein of our own).
"""

from __future__ import annotations

import random
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _plan_seed import library
from _research_seed import make_project
from alembic import command
from alembic.script import ScriptDirectory
from psycopg import errors

from scripts.db import migrate
from src.db.migrations.schema_0058 import changes
from src.domain.region_text import lookalike_key as key_of


if TYPE_CHECKING:
    from collections.abc import Sequence

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PREVIOUS = '0057_vector_key_cover'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()
SHARE_TABLES = ('album_shares', 'share_links', 'partner_shares')


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        cfg.attributes['settings'] = pg.settings
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = row
    return previous[-1]


@pytest.fixture(scope='module')
def world(pg: PgDatabase) -> dict[str, Any]:
    """Two projects; ``a`` has one item per folded text below, ``b`` one item holding a near twin of one of them."""
    texts = {
        'plain': 'ABC123',
        'two_boxes': 'XYZ789 QRS456',
        'long': 'ABCDEFGHIJKLM',  # 13 characters: not keyed
        'twin': 'ABC123',
    }
    out: dict[str, Any] = {'texts': texts, 'items': {}}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for tag in ('a', 'b'):
            out[tag] = make_project(conn, f'near-{tag}')
        for name in texts:
            photo = _photo(conn, out['a'], name)
            out['items'][name] = seed.item(conn, out['a'], photo, f'i-{name}')
        other = _photo(conn, out['b'], 'other')
        out['other'] = seed.item(conn, out['b'], other, 'i-other')
    _put(pg, out['a'], list(out['items'].values()), list(texts.values()))
    return out


def _photo(conn: Any, project: uuid.UUID, name: str) -> int:
    return conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
        'RETURNING photo_key',
        (project, seed.wire(project, name), uuid.uuid4().bytes, f'source/{name}.jpg'),
    ).fetchone()[0]


def _app(pg: PgDatabase, project: uuid.UUID | None) -> psycopg.Connection:
    conn = psycopg.connect(pg.conninfo('app'))
    conn.execute("SELECT set_config('op.scope', 'project', true)")
    conn.execute("SELECT set_config('op.project_id', %s, true)", (str(project or ''),))
    return conn


def _put(pg: PgDatabase, project: uuid.UUID, items: list[int], folds: Sequence[str | None]) -> None:
    """The writer of the library: the copy holds the look-alike keys of the folds (``_PUT_BOX_TEXT``)."""
    keys = [None if f is None else key_of(f) for f in folds]
    with _app(pg, project) as conn:
        conn.execute('SELECT txt.put_box_text(%s, %s)', (items, keys))
        conn.commit()


def _near(
    pg: PgDatabase, project: uuid.UUID | None, key: str, edits: int = 2, cap: int = 10001
) -> list[str]:
    with _app(pg, project) as conn:
        rows = conn.execute(
            'SELECT * FROM txt.near_folds(%s, %s, %s)', (key_of(key), edits, cap)
        ).fetchall()
    return sorted(r[0] for r in rows)


def _columns(conn: psycopg.Connection[Any], schema: str, table: str) -> set[str]:
    rows = conn.execute(
        'SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s',
        (schema, table),
    ).fetchall()
    return {r[0] for r in rows}


def _check_definition(conn: psycopg.Connection[Any], name: str) -> tuple[str, bool]:
    row = conn.execute(
        'SELECT pg_get_constraintdef(oid), convalidated FROM pg_constraint WHERE conname = %s',
        (name,),
    ).fetchone()
    assert row is not None, name
    return row[0], row[1]


def test_the_downgrade_takes_the_keys_the_switch_and_the_new_values_away_and_the_upgrade_returns_them(
    pg: PgDatabase, world: dict[str, Any]
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert 'del_keys' in _columns(conn, 'txt', 'item_box_text')

    _downgrade_to(pg, PREVIOUS)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert 'del_keys' not in _columns(conn, 'txt', 'item_box_text')
        for table in SHARE_TABLES:
            assert 'include_plate_text' not in _columns(conn, 'public', table)
        names = {
            r[0]
            for r in conn.execute(
                "SELECT proname FROM pg_proc WHERE pronamespace = 'txt'::regnamespace"
            )
        }
        assert not names & {'near_folds', 'deletion_keys'}
        assert 'put_box_text' in names
        for name, value in (
            ('ck_analysers_kind', 'identity_text_boxes'),
            ('ck_box_texts_reader', 'line_reader'),
            ('ck_region_text_runs_trigger', 'library_pass'),
        ):
            assert value not in _check_definition(conn, name)[0], name
        assert conn.execute('SELECT count(*) FROM txt.item_box_text').fetchone() == (4,)

    migrate.upgrade(pg.settings, super_user=pg.server.super_user)

    assert migrate.current(pg.settings) == HEAD
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT count(*) FILTER (WHERE del_keys IS NULL), count(*) FROM txt.item_box_text'
        ).fetchone() == (0, 4), 'every stored row has its keys, in a chunk that committed'
        keys: dict[int, list[str]] = dict(
            conn.execute('SELECT item_key, del_keys FROM txt.item_box_text').fetchall()
        )
        assert len(keys[world['items']['plain']]) == 1 + 6 + 15
        assert key_of('ABC123') in keys[world['items']['plain']]
        assert key_of('AB12') in keys[world['items']['plain']]
        assert keys[world['items']['long']] == [], 'a token over twelve characters is not keyed'
        assert {key_of('XYZ789'), key_of('QRS456')} <= set(keys[world['items']['two_boxes']])
        for table in SHARE_TABLES:
            row = conn.execute(
                'SELECT is_nullable, column_default FROM information_schema.columns WHERE table_name = %s '
                "AND column_name = 'include_plate_text'",
                (table,),
            ).fetchone()
            assert row == ('NO', 'false'), table
        for name, value in (
            ('ck_analysers_kind', 'plate_boxes'),  # revision 0076 renamed the two kinds
            ('ck_analysers_kind', 'plate_read'),
            ('ck_box_texts_reader', 'line_reader'),
            ('ck_region_text_runs_trigger', 'library_pass'),
        ):
            definition, validated = _check_definition(conn, name)
            assert value in definition
            assert validated, name
        assert conn.execute(
            "SELECT i.indisvalid FROM pg_index i WHERE i.indexrelid = 'txt.ix_item_box_text_del_keys'::regclass"
        ).fetchone() == (True,)


def test_a_rerun_over_a_finished_upgrade_changes_nothing(
    pg: PgDatabase, world: dict[str, Any]
) -> None:
    """A failed upgrade is re-run: with the version set back the revision runs again over what it made."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        before = conn.execute(
            'SELECT item_key, del_keys FROM txt.item_box_text ORDER BY 1'
        ).fetchall()
        conn.execute('UPDATE alembic_version SET version_num = %s', (PREVIOUS,))
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert (
            conn.execute('SELECT item_key, del_keys FROM txt.item_box_text ORDER BY 1').fetchall()
            == before
        )


def test_the_backfill_fills_more_rows_than_one_chunk(
    pg: PgDatabase, world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """120 stored folds with no keys, a chunk of 40: all are keyed by one re-run of the revision, in three
    transactions at least (a chunk commits alone, so the rows of one chunk share the transaction that wrote them)."""
    monkeypatch.setattr(changes, 'BACKFILL_CHUNK', 40)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'near-chunks-{uuid.uuid4().hex[:6]}')
        library(conn, project, 120)
        conn.execute(
            'INSERT INTO txt.item_box_text (item_key, project_id, folds) '
            'SELECT item_key, project_id, upper(substr(md5(item_key::text), 1, 8)) '
            'FROM items WHERE project_id = %s',
            (project,),
        )
        conn.execute('UPDATE alembic_version SET version_num = %s', (PREVIOUS,))
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT count(*), count(*) FILTER (WHERE del_keys IS NULL), '
            'count(*) FILTER (WHERE del_keys = txt.deletion_keys(folds, 2)), '
            'count(DISTINCT xmin::text) FROM txt.item_box_text WHERE project_id = %s',
            (project,),
        ).fetchone()
        assert row is not None
        assert row[:3] == (120, 0, 120)
        # the chunks run over the keys of the whole table, so the project's rows fall in three or more
        assert row[3] >= 3, f'the rows were written in {row[3]} transaction(s)'


def test_the_writer_keeps_the_keys_of_a_changed_fold(pg: PgDatabase, world: dict[str, Any]) -> None:
    item = world['items']['plain']
    _put(pg, world['a'], [item], ['ABC123'])
    _put(pg, world['a'], [item], ['PLATE99'])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        keys = conn.execute(
            'SELECT del_keys FROM txt.item_box_text WHERE item_key = %s', (item,)
        ).fetchone()
    assert keys is not None
    assert 'PLATE99' in keys[0]
    assert 'ABC123' not in keys[0]
    _put(pg, world['a'], [item], ['ABC123'])


def test_the_keys_of_a_token_are_the_strings_left_by_removing_up_to_two_characters(
    pg: PgDatabase, world: dict[str, Any]
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:

        def keys(text: str, edits: int) -> list[str]:
            row = conn.execute('SELECT txt.deletion_keys(%s, %s)', (text, edits)).fetchone()
            assert row is not None
            return row[0]

        assert keys('ab', 2) == ['a', 'ab', 'b'], 'the empty string is never a key'
        assert keys('abc', 1) == ['ab', 'abc', 'ac', 'bc']
        assert len(keys('ABCDEFG', 2)) == 1 + 7 + 21
        assert keys('ABCDEFGHIJKLM', 2) == []
        assert keys('AB12CD XY34', 0) == ['AB12CD', 'XY34']
        with pytest.raises(errors.InvalidParameterValue, match='text_deletion_invalid'):
            keys('abc', 3)


def test_a_two_error_variant_is_found_and_a_three_error_one_is_not(
    pg: PgDatabase, world: dict[str, Any]
) -> None:
    assert _near(pg, world['a'], 'ABC123') == [key_of('ABC123')]
    assert _near(pg, world['a'], 'ABD123') == [key_of('ABC123')], 'one substitution'
    assert _near(pg, world['a'], 'ABD124') == [key_of('ABC123')], 'two substitutions'
    assert _near(pg, world['a'], 'AC123') == [key_of('ABC123')], 'one missing character'
    assert _near(pg, world['a'], 'ABXC1234') == [key_of('ABC123')], 'two extra characters'
    assert _near(pg, world['a'], 'ABD124Q') == [], 'three errors'
    assert _near(pg, world['a'], 'ABD123', edits=1) == [key_of('ABC123')]
    assert _near(pg, world['a'], 'ABD124', edits=1) == []
    assert _near(pg, world['a'], 'QRS456') == [key_of('QRS456')], 'a token of a row of two boxes'


def test_the_search_answers_the_bound_project_only(pg: PgDatabase, world: dict[str, Any]) -> None:
    _put(pg, world['b'], [world['other']], ['ABC124'])
    assert _near(pg, world['a'], 'ABC124') == [key_of('ABC123')]
    assert _near(pg, world['b'], 'ABC123') == [key_of('ABC124')]
    _put(pg, world['b'], [world['other']], [None])
    assert _near(pg, world['b'], 'ABC123') == []


def test_the_cap_limits_the_answer(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'near-cap-{uuid.uuid4().hex[:6]}')
        items = [
            seed.item(conn, project, _photo(conn, project, f'c{i}'), f'ci{i}') for i in range(5)
        ]
    _put(pg, project, items, [f'ABC12{i}' for i in range(5)])
    assert len(_near(pg, project, 'ABC123')) == 5
    assert len(_near(pg, project, 'ABC123', cap=3)) == 3
    assert len(_near(pg, project, 'ABC123', cap=1)) == 1


@pytest.mark.parametrize(
    ('key', 'edits', 'cap'),
    [
        ('AB', 2, 10),
        ('ABCDEFGHIJKLM', 2, 10),
        ('AB C', 2, 10),
        ('ABC123', 3, 10),
        ('ABC123', 0, 10),
        ('ABC123', 2, 0),
        ('ABC123', 2, 10002),
    ],
)
def test_a_key_or_a_bound_that_is_out_of_range_is_refused(
    pg: PgDatabase, world: dict[str, Any], key: str, edits: int, cap: int
) -> None:
    with pytest.raises(errors.InvalidParameterValue, match='text_near_invalid'):
        _near(pg, world['a'], key, edits, cap)


def test_no_project_bound_is_refused(pg: PgDatabase, world: dict[str, Any]) -> None:
    with pytest.raises(errors.InsufficientPrivilege, match='project_not_bound'):
        _near(pg, None, 'ABC123')


def test_the_search_agrees_with_a_levenshtein_over_a_seeded_set(
    pg: PgDatabase, world: dict[str, Any]
) -> None:
    """The deletion keys over-select and ``levenshtein_less_equal`` rules out: the answer is exactly the stored
    tokens within two edits, for queries drawn from the stored ones with up to four random edits."""
    rng = random.Random(58)
    letters = 'ABCDE12'
    stored = sorted(
        {''.join(rng.choice(letters) for _ in range(rng.randint(5, 8))) for _ in range(160)}
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'near-ref-{uuid.uuid4().hex[:6]}')
        items = [
            seed.item(conn, project, _photo(conn, project, f'r{i}'), f'ri{i}')
            for i in range(len(stored))
        ]
    _put(pg, project, items, stored)
    stored_keys = sorted({key_of(t) for t in stored})  # the copy holds look-alike keys
    for token in rng.sample(stored, 12):
        for edits in range(5):
            query = list(token)
            for _ in range(edits):
                query[rng.randrange(len(query))] = rng.choice(letters)
            key = ''.join(query)
            expected = [t for t in stored_keys if _levenshtein(t, key_of(key)) <= 2]
            assert _near(pg, project, key) == expected, (token, key)
