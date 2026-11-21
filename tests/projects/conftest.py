"""Fixtures shared by tests/projects/*.

Tests here that exercise binding itself opt out of tests/conftest.py's
autouse default-project bind with ``@pytest.mark.unbound``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from opensearchpy.exceptions import NotFoundError


class _FakeIndices:
    def __init__(self, owner: FakeRegistryOpenSearch | None = None) -> None:
        self.created: dict[str, dict[str, Any]] = {}
        self._owner = owner

    async def exists(self, *, index: str) -> bool:
        return index in self.created

    async def create(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        self.created[index] = body
        return {'acknowledged': True}

    async def refresh(self, *, index: str | None = None) -> dict[str, Any]:
        if self._owner is not None:
            self._owner._refresh_all()
        return {'_shards': {'total': 0, 'successful': 0, 'failed': 0}}


class FakeRegistryOpenSearch:
    """Just enough of AsyncOpenSearch for ``ProjectRegistry``/
    ``bootstrap_default_project``: ``get``/``index``/``search`` on one
    flat doc store, keyed by id, with seq_no OCC like the real thing.

    B2: models near-real-time search visibility -- a doc written without
    ``refresh='wait_for'``/``'true'`` is gettable by id immediately (like
    real OpenSearch) but invisible to ``search()`` until an explicit
    ``indices.refresh()`` or a subsequent ``wait_for``/``true`` write.
    Without this, a test using the fake could never have caught B2's live
    bug: ``ensure_fresh()``'s ``_search`` seeing the pre-write registry
    snapshot even though the write it's racing already returned."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.seq: dict[str, int] = {}
        self._visible: set[str] = set()
        self.indices = _FakeIndices(self)

    def _refresh_all(self) -> None:
        self._visible = set(self.docs.keys())

    async def get(self, *, index: str, id: str, **_kw: Any) -> dict[str, Any]:
        await asyncio.sleep(0)  # a real read yields; lets concurrent writers interleave
        if id not in self.docs:
            return {'found': False, '_id': id}
        return {
            'found': True,
            '_id': id,
            '_source': self.docs[id],
            '_seq_no': self.seq[id],
            '_primary_term': 1,
        }

    async def index(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        op_type: str | None = None,
        if_seq_no: int | None = None,
        if_primary_term: int | None = None,
        refresh: str | bool | None = None,
    ) -> dict[str, Any]:
        from opensearchpy.exceptions import ConflictError

        if op_type == 'create' and id in self.docs:
            raise ConflictError(409, 'version_conflict_engine_exception', {})
        if if_seq_no is not None and self.seq.get(id) != if_seq_no:
            raise ConflictError(409, 'version_conflict_engine_exception', {})
        self.docs[id] = body
        self.seq[id] = self.seq.get(id, 0) + 1
        if refresh in ('wait_for', 'true', True):
            self._visible.add(id)
        else:
            self._visible.discard(id)
        return {'_id': id, 'result': 'created'}

    async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        from opensearchpy.exceptions import RequestError

        query = body.get('query') or {}
        if '_id' in (query.get('prefix') or {}):
            # Real OpenSearch refuses prefix queries on _id
            # (query_shard_exception); the fake must too, or the registry's
            # refresh query passes here and fails on a live cluster.
            raise RequestError(400, 'query_shard_exception', {})
        exists_field = (query.get('exists') or {}).get('field')
        hits: list[dict[str, Any]] = [
            {'_id': doc_id, '_source': doc}
            for doc_id, doc in sorted(self.docs.items())
            if doc_id in self._visible and (exists_field is None or exists_field in doc)
        ]
        after = body.get('search_after')
        if after:
            hits = [h for h in hits if h['_source']['slug'] > after[0]]
        hits = hits[: body.get('size', 10)]
        for hit in hits:
            hit['sort'] = [hit['_source']['slug']]
        return {'hits': {'hits': hits}}


@pytest.fixture(autouse=True)
def _clone_target_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clone check counts the target's items from its summary in the database, which the
    offline tests have none of: the target is empty unless a test says otherwise."""

    async def empty(_record: Any) -> int:
        return 0

    monkeypatch.setattr('src.services.projects.clone_validate._target_item_count', empty)


@pytest.fixture
def projects_state_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A private state dir and projects data root, with the config, capacity and registry caches reset."""
    import src.config.curation_accessors as curation_mod
    from src.services.projects import capacity as capacity_mod
    from src.services.projects.registry import set_project_registry

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'projects_data'))
    curation_mod._default_curation_config = None
    capacity_mod._cache = None
    set_project_registry(None)
    yield
    curation_mod._default_curation_config = None
    capacity_mod._cache = None
    set_project_registry(None)


@pytest.fixture(autouse=True)
def _reset_ensure_indexes_bootstrap_cache() -> Any:
    """``index_bootstrap._INDEXES_BOOTSTRAPPED`` is a process-wide cache keyed
    only by slug. Two test functions in this package that happen to
    reuse the same slug (``cars``, ``zeta``, ...) in the same
    pytest-xdist worker would otherwise have the second call skip real
    index creation against ITS OWN brand-new fake client, silently
    leaving it with zero indexes -- invisible until P3F item 3's
    post-create existence check made it observable. Reset it around
    every test here, the same way ``tests/curation``'s ``leak_env``
    already does."""
    from src.services.curation import index_bootstrap

    index_bootstrap._INDEXES_BOOTSTRAPPED.clear()
    yield
    index_bootstrap._INDEXES_BOOTSTRAPPED.clear()


@pytest.fixture
def fake_registry_client() -> FakeRegistryOpenSearch:
    return FakeRegistryOpenSearch()


class _FakeLifecycleIndices:
    def __init__(self, outer: FakeLifecycleOpenSearch) -> None:
        self._outer = outer

    async def delete(self, *, index: str, ignore: Any = None) -> dict[str, Any]:
        self._outer.deleted_indexes.append(index)
        self._outer.indexes.pop(index, None)
        return {'acknowledged': True}

    async def create(self, *, index: str, body: Any = None) -> dict[str, Any]:
        self._outer.indexes[index] = self._outer.indexes.get(index, [])
        return {'acknowledged': True}

    async def exists(self, *, index: str) -> bool:
        return index in self._outer.indexes

    async def get(self, *, index: str, **_kw: Any) -> dict[str, Any]:
        # no schema marker recorded: the bootstrap shortcut reads "not current"
        return {}

    async def refresh(self, *, index: str) -> dict[str, Any]:
        self._outer._refresh_all()
        return {'_shards': {'total': 0, 'successful': 0, 'failed': 0}}


class _FakeTransport:
    """Faked ``/_cluster/health`` etc. so :func:`capacity_status` always
    reports ``ok`` (plenty of headroom) unless a test overrides it."""

    async def perform_request(
        self,
        method: str,
        url: str,
        params: Any = None,
        **kwargs: Any,
    ) -> Any:
        if url == '/_cluster/health':
            return {'active_shards': 5, 'number_of_data_nodes': 1}
        if url == '/_cluster/settings':
            return {'persistent': {'cluster.max_shards_per_node': 1000}, 'transient': {}}
        if url == '/_nodes/stats/jvm':
            return {'nodes': {'n1': {'jvm': {'mem': {'heap_max_in_bytes': 8 * 1024**3}}}}}
        if url.startswith('/_cat/indices'):
            return []
        raise NotImplementedError(url)


class VersionConflictError(Exception):
    """Shaped enough like opensearchpy's ``ConflictError`` for
    ``write_record``'s OCC callers -- they never inspect the type, only
    that *something* raised."""


class FakeLifecycleOpenSearch(FakeRegistryOpenSearch):
    """A richer fake covering everything ``lifecycle.py`` and
    ``stats.py`` touch: OCC-guarded ``index``/``get`` (with
    ``_seq_no``/``_primary_term``), ``count``, ``update`` (partial-doc
    merge, for the settings doc), ``indices.delete/create``, and a
    capacity-friendly ``transport``."""

    def __init__(self) -> None:
        super().__init__()
        self._seq: dict[str, int] = {}
        self.indexes: dict[str, list[dict[str, Any]]] = {}
        self.deleted_indexes: list[str] = []
        self.indices: Any = _FakeLifecycleIndices(self)
        self.transport = _FakeTransport()

    async def get(self, *, index: str, id: str, **_kw: Any) -> dict[str, Any]:
        # a real ``client.get()`` with no ``id`` raises
        # ``NotFoundError`` -- it never returns a ``found: False`` body.
        # Every production caller (``registry.get_record_with_seq``,
        # ``bootstrap._get_or_none``/``bump_revision``) already handles
        # BOTH shapes defensively, so matching the real client here needed
        # no caller changes; it only let ``clone.py`` drop its
        # test-double-only ``except ... KeyError`` (the fake used to
        # answer with a shape that made ``get_activation``'s
        # ``doc['_source']`` raise ``KeyError`` instead of the real
        # ``NotFoundError`` its ``except`` was written for).
        if id not in self.docs:
            raise NotFoundError(404, f'[404] not found: {index}/{id}', {})
        return {
            'found': True,
            '_id': id,
            '_source': self.docs[id],
            '_seq_no': self._seq.get(id, 0),
            '_primary_term': 1,
        }

    async def index(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        op_type: str | None = None,
        if_seq_no: int | None = None,
        if_primary_term: int | None = None,
        refresh: str | bool | None = None,
    ) -> dict[str, Any]:
        if op_type == 'create' and id in self.docs:
            raise VersionConflictError(f'doc already exists for {id}')
        if if_seq_no is not None and self._seq.get(id, 0) != if_seq_no:
            raise VersionConflictError(f'seq_no mismatch for {id}')
        self.docs[id] = body
        self._seq[id] = self._seq.get(id, 0) + 1
        if refresh in ('wait_for', 'true', True):
            self._visible.add(id)
        else:
            self._visible.discard(id)
        return {'_id': id, 'result': 'updated', '_seq_no': self._seq[id]}

    async def update(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        retry_on_conflict: int = 0,
        refresh: str | bool | None = None,
    ) -> dict[str, Any]:
        # Model the real create-vs-bump distinction of a painless script with
        # an ``upsert``: a brand-new doc gets the ``upsert`` body verbatim
        # (real OpenSearch never runs the script on the insert path); an
        # existing doc gets the script's increment applied. The config store
        # itself lives in PostgreSQL now (``src/db/repos/config.py``, covered
        # by ``tests/db/test_config_repo.py``); this only keeps the remaining
        # OpenSearch-shaped callers honest.
        current = self.docs.get(id)
        script_source = (body.get('script') or {}).get('source', '')
        if current is None and 'config_revision' in script_source:
            self.docs[id] = dict(body.get('upsert') or {})
            self._seq[id] = self._seq.get(id, 0) + 1
            return {'_id': id, 'result': 'created'}
        if current is not None and 'config_revision += 1' in script_source:
            bumped = dict(current)
            bumped['config_revision'] = int(bumped.get('config_revision', 0)) + 1
            self.docs[id] = bumped
            self._seq[id] = self._seq.get(id, 0) + 1
            return {'_id': id, 'result': 'updated'}
        doc = body.get('doc') or {}
        if current is None:
            if not body.get('doc_as_upsert'):
                raise KeyError(id)
            current = {}
        merged = {**current, **doc}
        self.docs[id] = merged
        self._seq[id] = self._seq.get(id, 0) + 1
        return {'_id': id, 'result': 'updated'}

    async def count(self, *, index: str, body: Any = None) -> dict[str, Any]:
        return {'count': len(self.indexes.get(index, []))}

    async def bulk(self, *, body: list[Any], refresh: bool = False) -> dict[str, Any]:
        """Just enough of ``_bulk`` for a mirror write:
        every other-odd item is an action header, every even item its doc."""
        for action, doc in zip(body[0::2], body[1::2], strict=True):
            index = next(iter(action.values()))['_index']
            doc_id = next(iter(action.values())).get('_id')
            self.indexes.setdefault(index, [])
            if doc_id is not None:
                self.docs[f'{index}:{doc_id}'] = doc
            self.indexes[index].append(doc)
        return {'errors': False, 'items': []}


@pytest.fixture
def fake_lifecycle_client() -> FakeLifecycleOpenSearch:
    return FakeLifecycleOpenSearch()


async def fake_ensure_indexes(opensearch: Any) -> None:
    """A lightweight stand-in for the real (heavy, already covered
    elsewhere) index bootstrap: creates just the bound project's own
    index names in the fake client, so ``create_project``'s post-create
    index-existence check (P3F item 3, the B2(a) residual) finds real
    entries to verify -- without pulling in every ``ensure_items_*``
    mapping migration the tests that stub this out intentionally skip.
    Use as ``AsyncMock(side_effect=fake_ensure_indexes)`` in place of a
    bare ``AsyncMock()``."""
    from src.config.curation_accessors import get_curation_config
    from src.config.curation_roles import IndexRole, index_name

    cfg = get_curation_config()
    for role in IndexRole:
        await opensearch.indices.create(index=index_name(cfg, role))


async def seed_default_project(_client: Any = None) -> Any:
    """``default`` is now an ordinary project record (no env-synthesis
    fallback in ``lifecycle._get_mutable_record``); tests that need to
    archive/delete/protect it must first bootstrap it exactly like
    ``src.main``'s startup lifespan does."""
    from src.services.projects.bootstrap import bootstrap_default_project

    return await bootstrap_default_project()


@pytest.fixture
def not_stale_registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    """M2 made a stale registry refuse every non-GET route at bind time
    (``project_read_only``, defence for file-backed writes the guard
    never saw). The process-wide default test registry
    (``tests/conftest.py::_requests_start_unbound``) never successfully
    refreshes on purpose, so it is always ``stale`` -- fine for tests
    that only read, but any write-route test now needs one that
    actually succeeds. Opt in with this fixture."""
    from src.services.projects import registry as registry_mod
    from src.services.projects.registry import ProjectRegistry

    registry = ProjectRegistry()
    registry._by_slug = dict(registry_mod.get_project_registry().snapshot())

    async def _fresh(self: ProjectRegistry) -> None:
        return None

    monkeypatch.setattr(ProjectRegistry, 'ensure_fresh', _fresh)
    registry_mod.set_project_registry(registry)
    return registry


async def aseed_project(
    slug: str, *, status: str = 'active', vector_tables: bool = False, **columns: Any
) -> Any:
    """A project row in the test database (not its indexes), optionally with columns set raw.

    ``vector_tables``: the project is made as a real one is (its three default spaces in the create
    transaction, then their vector tables), so ingest and vector writes into it do not refuse as
    ``project_predates_record``."""
    from sqlalchemy import update

    from src.db.models.projects import Project
    from src.db.repos import projects as repo
    from src.services.projects.lifecycle import create_vector_tables
    from src.services.projects.records import new_project_for, record_from_row
    from src.services.projects.store import create_with_default_spaces, run_repo

    row = await run_repo(
        'seed a test project',
        create_with_default_spaces if vector_tables else repo.create_project,
        new_project_for(slug, display_name=slug.title(), status='active'),
    )
    if vector_tables:
        await create_vector_tables(record_from_row(row))

    async def _set(session: Any) -> Any:
        values = {'status': status, **columns}
        if values['status'] == 'deleting':
            values.setdefault('pre_delete_status', 'active')
        await session.execute(update(Project).where(Project.slug == slug).values(**values))
        await repo.bump_projects_revision(session)
        return await repo.get_by_slug(session, slug)

    return (
        record_from_row(await run_repo('seed a test project', _set))
        if (status != 'active' or columns)
        else record_from_row(row)
    )


async def amutate_project(slug: str, **columns: Any) -> None:
    """Change columns of a stored project behind the repository's back, and bump the counter."""
    from sqlalchemy import update

    from src.db.models.projects import Project
    from src.db.repos import projects as repo
    from src.services.projects.store import run_repo

    values = dict(columns)
    if 'status' in values:  # the table ties a prior status to 'deleting'
        values.setdefault('pre_delete_status', 'active' if values['status'] == 'deleting' else None)

    async def _set(session: Any) -> None:
        await session.execute(update(Project).where(Project.slug == slug).values(**values))
        await repo.bump_projects_revision(session)

    await run_repo('mutate a test project', _set)


def stored_status(slug: str) -> str | None:
    """The status stored for ``slug`` in the test database, or None when there is no such row."""
    import asyncio

    from src.db.repos import projects as repo
    from src.services.projects.store import run_repo

    async def _read(session: Any) -> str | None:
        row = await repo.get_by_slug(session, slug)
        return row.status if row is not None else None

    return asyncio.run(run_repo('read a stored status', _read))


@pytest.fixture(autouse=True)
def _no_job_inventory_database(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jobs side of the busy check is a database query: tests with no database see no jobs.

    A test that marks itself ``db`` (``test_busy_from_jobs.py``) gets the real query.
    """
    if request.node.get_closest_marker('db') is not None:
        return
    from src.services.projects import busy

    monkeypatch.setattr(busy, '_active_job_rows', lambda _record: [])
