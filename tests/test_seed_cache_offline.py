"""The seed cache's offline behaviour: the recipe run with its foreign keys deferred, the choice of the
server, the handle a module reads and the size log. What needs a server is in ``tests/db/test_seed_cache.py``."""

from __future__ import annotations

import json
import types
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from fixtures import seed_cache
from fixtures.seed_cache import CacheChoice, Seed, SeedBuildError, run_recipe
from fixtures.seed_policy import SeedHandleError


if TYPE_CHECKING:
    from pathlib import Path


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _Conn:
    """A recording stand-in for the recipe's connection: foreign keys listed, counted, dropped and added."""

    KEYS = [
        (
            'public',
            'items',
            'fk_items_photo',
            'FOREIGN KEY (photo_key) REFERENCES photos(photo_key)',
        ),
        (
            'public',
            'detections',
            'fk_det_item',
            'FOREIGN KEY (item_key) REFERENCES items(item_key) DEFERRABLE',
        ),
    ]

    def __init__(self, counts: tuple[int, int] = (2, 2)) -> None:
        self.statements: list[str] = []
        self._counts = list(counts)

    def execute(self, query: Any, _params: Any = None) -> _Result:
        text = query if isinstance(query, str) else query.as_string()
        self.statements.append(text)
        if 'pg_get_constraintdef' in text:
            return _Result(list(self.KEYS))
        if 'count(*)' in text:
            return _Result([(self._counts.pop(0),)])
        return _Result([])


def _recipe(conn: Any) -> dict[str, Any]:
    conn.execute('INSERT INTO items VALUES (1)')
    return {'project': 'p'}


def test_the_foreign_keys_are_dropped_before_the_recipe_and_added_again_after_it() -> None:
    conn = _Conn()
    handle, files = run_recipe(conn, Seed(_recipe, defer_foreign_keys=('items', 'detections')))
    assert handle == {'project': 'p'}
    assert files  # the recipe's own file at least
    kinds = [
        'drop'
        if 'DROP CONSTRAINT' in s
        else 'add'
        if 'ADD CONSTRAINT' in s
        else 'recipe'
        if 'INSERT' in s
        else None
        for s in conn.statements
    ]
    assert [k for k in kinds if k] == ['drop', 'drop', 'recipe', 'add', 'add']
    added = [s for s in conn.statements if 'ADD CONSTRAINT' in s]
    assert '"fk_det_item" FOREIGN KEY (item_key) REFERENCES items(item_key) DEFERRABLE' in added[1]
    assert '"public"."items"' in added[0]


def test_a_different_number_of_foreign_keys_after_the_recipe_is_an_error() -> None:
    conn = _Conn(counts=(2, 1))
    with pytest.raises(SeedBuildError, match='2 foreign keys before the recipe, 1 after'):
        run_recipe(conn, Seed(_recipe, defer_foreign_keys=('items',)))


def test_a_recipe_without_deferred_tables_touches_no_constraint() -> None:
    conn = _Conn()
    run_recipe(conn, Seed(_recipe))
    assert conn.statements == ['INSERT INTO items VALUES (1)']


def test_a_recipe_that_returns_what_json_cannot_hold_fails_the_build() -> None:
    def bad(_conn: Any) -> dict[str, Any]:
        return {'project': object()}

    with pytest.raises(SeedHandleError):
        run_recipe(_Conn(), Seed(bad))


def test_a_recipe_that_raises_adds_nothing_back_and_the_error_comes_through() -> None:
    def broken(_conn: Any) -> dict[str, Any]:
        msg = 'insert violates a foreign key'
        raise RuntimeError(msg)

    conn = _Conn()
    with pytest.raises(RuntimeError, match='foreign key'):
        run_recipe(conn, Seed(broken, defer_foreign_keys=('items',)))
    assert not any('ADD CONSTRAINT' in s for s in conn.statements)


def _layer(conn: Any, parent: Any) -> dict[str, Any]:
    conn.execute(f'INSERT INTO items VALUES (2) -- after {parent["project"]}')
    return {**parent, 'child': True}


def test_a_layered_recipe_gets_the_connection_and_its_parents_handle() -> None:
    conn = _Conn()
    parent = Seed(_recipe)
    handle, _files = run_recipe(conn, Seed(_layer, on=parent), {'project': 'p'})
    assert handle == {'project': 'p', 'child': True}
    assert conn.statements == ['INSERT INTO items VALUES (2) -- after p']


def test_a_layered_seeds_foreign_keys_are_its_own_tables_only() -> None:
    conn = _Conn()
    run_recipe(
        conn, Seed(_layer, defer_foreign_keys=('items',), on=Seed(_recipe)), {'project': 'p'}
    )
    dropped = [s for s in conn.statements if 'DROP CONSTRAINT' in s]
    assert len(dropped) == 2  # the keys of the child's own tables, as for any seed
    assert conn.statements.index(dropped[0]) < conn.statements.index(
        'INSERT INTO items VALUES (2) -- after p'
    )


def test_a_layered_recipe_without_the_parents_handle_is_refused() -> None:
    with pytest.raises(TypeError, match='parent_handle'):
        run_recipe(_Conn(), Seed(_layer, on=Seed(_recipe)))


def test_a_recipe_that_does_not_fit_its_declaration_is_refused_when_it_is_declared() -> None:
    with pytest.raises(TypeError, match='a layered recipe takes'):
        Seed(_recipe, on=Seed(_recipe))
    with pytest.raises(TypeError, match='a recipe takes'):
        Seed(_layer)


def test_the_chain_of_a_layered_seed_is_its_ancestors_root_first_then_itself() -> None:
    root = Seed(_recipe)
    middle = Seed(_layer, on=root)
    leaf = Seed(_layer, on=middle)
    assert root.chain() == (root,)
    assert leaf.chain() == (root, middle, leaf)


def test_the_gates_database_gets_the_whole_chain_run_on_it_when_the_cache_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_CH2_SEED_DATABASE', 'openprocessor')
    ran: list[str] = []

    def root(conn: Any) -> dict[str, Any]:
        ran.append('root')
        return {'project': 'p'}

    def leaf(conn: Any, parent: Any) -> dict[str, Any]:
        ran.append(f'leaf after {parent["project"]}')
        return {**parent, 'leaf': 1}

    class _Connection:
        def __enter__(self) -> _Connection:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr(psycopg, 'connect', lambda *_a, **_k: _Connection())

    class _Database:
        seed: dict[str, Any] = {}

        def conninfo(self, _role: str = 'app') -> str:
            return 'dbname=x'

    assert seed_cache.seed_handle(_Database(), Seed(leaf, on=Seed(root))) == {
        'project': 'p',
        'leaf': 1,
    }
    assert ran == ['root', 'leaf after p']


def test_the_recipe_id_names_the_module_and_the_function() -> None:
    assert Seed(_recipe).recipe_id == f'{__name__}:_recipe'


def test_a_declaration_that_is_not_a_seed_is_refused() -> None:
    module = types.ModuleType('m')
    vars(module)['PG_SEED'] = {'x': 1}
    with pytest.raises(TypeError, match='must be a Seed'):
        seed_cache.declared_seed(module, 'PG_SEED')
    assert seed_cache.declared_seed(module, 'PG_MODULE_OWN_SEED') is None
    vars(module)['PG_SEED'] = Seed(_recipe)
    assert seed_cache.declared_seed(module, 'PG_SEED') == Seed(_recipe)


def test_an_unknown_copy_strategy_is_refused() -> None:
    setup = seed_cache.CacheSetup(
        conninfo=lambda _db: '',
        build_base=lambda _name: None,
        template_parts=dict,
        image_id='i',
        server_command=[],
        run_id='r',
        worker='main',
        strategy='RSYNC',
    )
    with pytest.raises(ValueError, match='copy strategy'):
        seed_cache.SeedCache(setup)


# --- the server a run caches on -----------------------------------------------------------------------

URL = 'postgresql://op_super:secret@127.0.0.1:4620/postgres'


def _choose(
    url: str | None, *, up: bool = True, ids: tuple[str, str] = ('sha:a', 'sha:a')
) -> CacheChoice:
    return seed_cache.choose_cache_server(url, reachable=lambda _u: up, image_ids=lambda: ids)


def test_without_the_variable_the_cache_is_per_run() -> None:
    choice = _choose(None)
    assert choice.url is None
    assert choice.header() == f'db seed cache: per run ({seed_cache.SERVER_URL_ENV} unset)'


def test_a_seed_server_that_is_up_and_runs_the_current_image_is_used() -> None:
    choice = _choose(URL)
    assert choice.url == URL
    assert choice.header() == 'db seed cache: persistent 127.0.0.1:4620, image sha:a'
    assert 'secret' not in choice.header()


def test_a_seed_server_that_is_down_is_replaced_by_the_run_cache_and_the_header_says_so() -> None:
    choice = _choose(URL, up=False)
    assert choice.url is None
    assert 'unreachable' in choice.header()
    assert 'secret' not in choice.header()


def test_a_seed_server_on_another_image_is_refused_for_the_run() -> None:
    choice = _choose(URL, ids=('sha:old', 'sha:new'))
    assert choice.url is None
    assert 'sha:old' in choice.header()
    assert 'sha:new' in choice.header()


def _image(**change: Any) -> dict[str, Any]:
    config = {
        'Env': ['PG_MAJOR=18'], 'Cmd': ['postgres'],
        'Labels': {'org.opencontainers.image.revision': change.pop('revision', 'aaa')},
    }  # fmt: skip
    config.update(change.pop('config', {}))
    return {'Id': change.pop('id', 'sha256:1'), 'Os': 'linux', 'Architecture': 'amd64',
            'RootFS': {'Layers': change.pop('layers', ['sha256:l1', 'sha256:l2'])}, 'Config': config}  # fmt: skip


def test_an_image_built_again_for_another_commit_keeps_its_content_id() -> None:
    again = _image(id='sha256:2', revision='bbb')
    assert seed_cache.image_content_id(again) == seed_cache.image_content_id(_image())


@pytest.mark.parametrize(
    'change',
    [
        {'layers': ['sha256:l1', 'sha256:other']},
        {'layers': ['sha256:l2', 'sha256:l1']},
        {'config': {'Env': ['PG_MAJOR=19']}},
        {'config': {'Cmd': ['postgres', '-c', 'jit=off']}},
    ],
    ids=['layer', 'layer order', 'environment', 'command'],
)
def test_an_image_that_runs_something_else_has_another_content_id(change: dict[str, Any]) -> None:
    assert seed_cache.image_content_id(_image(**change)) != seed_cache.image_content_id(_image())


def test_an_image_record_without_layers_is_refused() -> None:
    with pytest.raises(ValueError, match='no layers'):
        seed_cache.image_content_id(_image(layers=[]))


def _docker(monkeypatch: pytest.MonkeyPatch, images: dict[str, dict[str, Any]]) -> None:
    """``docker`` with one container ``seed`` of image ``sha256:1`` and the images named."""

    def run(argv: list[str], **_kw: Any) -> types.SimpleNamespace:
        if argv[1] == 'inspect':
            out = 'sha256:1' if images else ''
        else:
            out = json.dumps([images[argv[-1]]]) if argv[-1] in images else ''
        return types.SimpleNamespace(
            returncode=0 if out else 1, stdout=out, stderr='' if out else 'no daemon'
        )

    monkeypatch.setattr(seed_cache.subprocess, 'run', run)


def test_the_container_and_the_tag_match_across_a_rebuild_for_another_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _docker(monkeypatch, {'sha256:1': _image(), 'pg:test': _image(id='sha256:2', revision='bbb')})
    running, current = seed_cache.docker_image_ids('seed', 'pg:test')
    assert running == current
    assert running.startswith('content:')


def test_images_that_cannot_be_read_never_match(monkeypatch: pytest.MonkeyPatch) -> None:
    _docker(monkeypatch, {})
    ids = seed_cache.docker_image_ids('seed', 'pg:test')
    assert all(i.startswith('unavailable: ') and 'no daemon' in i for i in ids)
    assert _choose(URL, ids=ids).url is None


# --- what a module reads ------------------------------------------------------------------------------


class _Database:
    def __init__(self, handle: dict[str, Any]) -> None:
        self.seed = handle

    def conninfo(self, _role: str = 'app') -> str:
        return 'dbname=x'


def test_a_cached_database_hands_its_handle_over_and_runs_nothing() -> None:
    ran: list[int] = []

    def recipe(_conn: Any) -> dict[str, Any]:
        ran.append(1)
        return {'a': 1}

    assert seed_cache.seed_handle(_Database({'project': 'p'}), Seed(recipe)) == {'project': 'p'}
    assert ran == []


def test_a_module_that_borrows_a_seeded_fixture_without_its_seed_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It would build the world again in its own database: eight modules did, for up to 200 s each."""
    for name in seed_cache.GATE_ENVS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(TypeError, match='must declare it'):
        seed_cache.seed_handle(_Database({}), Seed(_recipe))


def test_a_database_the_cache_did_not_build_has_the_recipe_run_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chapter 2 gate's database: the recipe runs there as it always did."""
    monkeypatch.setenv('OP_CH2_SEED_DATABASE', 'openprocessor')
    connections: list[Any] = []

    class _Connection:
        def __enter__(self) -> _Connection:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def connect(conninfo: str, **kwargs: Any) -> _Connection:
        connections.append((conninfo, kwargs))
        return _Connection()

    monkeypatch.setattr(psycopg, 'connect', connect)

    def recipe(conn: Any) -> dict[str, Any]:
        assert isinstance(conn, _Connection)
        return {'project': 'p'}

    assert seed_cache.seed_handle(_Database({}), Seed(recipe)) == {'project': 'p'}
    [(conninfo, kwargs)] = connections
    assert conninfo == 'dbname=x'
    assert kwargs['autocommit'] is True
    assert kwargs['cursor_factory'] is psycopg.ClientCursor


# --- the size log -------------------------------------------------------------------------------------


def test_each_database_adds_one_json_line_to_the_size_log(tmp_path: Path) -> None:
    log = tmp_path / 'sizes.jsonl'
    seed_cache.append_size_line(str(log), 'test_a', 'op_seed_copy_x_gw0_1', 1234)
    seed_cache.append_size_line(str(log), 'test_b', 'op_t_x_gw1_2', 99)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert lines == [
        {'module': 'test_a', 'database': 'op_seed_copy_x_gw0_1', 'bytes': 1234},
        {'module': 'test_b', 'database': 'op_t_x_gw1_2', 'bytes': 99},
    ]


def test_a_seeded_module_adds_whether_it_hit_and_where_the_seconds_went(tmp_path: Path) -> None:
    log = tmp_path / 'sizes.jsonl'
    seed_cache.append_size_line(
        str(log), 'test_a', 'op_seed_copy_x_gw0_1', 1234, seed_cache.CopyTiming(True, 0.0, 0.4321)
    )
    seed_cache.append_size_line(
        str(log), 'test_b', 'op_seed_copy_x_gw1_1', 99, seed_cache.CopyTiming(False, 71.234, 2.0)
    )
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert lines == [
        {
            'module': 'test_a',
            'database': 'op_seed_copy_x_gw0_1',
            'bytes': 1234,
            'result': 'hit',
            'build_s': 0.0,
            'copy_s': 0.43,
        },
        {
            'module': 'test_b',
            'database': 'op_seed_copy_x_gw1_1',
            'bytes': 99,
            'result': 'miss',
            'build_s': 71.23,
            'copy_s': 2.0,
        },
    ]
