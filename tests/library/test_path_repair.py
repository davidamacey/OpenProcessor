"""The same-path repair (``docs/design/changed_file_same_photo_plan.md``, section 8).

The first half is offline: the plan of one group, the keyset survey and the job body over fakes of the erase and of
the ingest route. The second half needs PostgreSQL and is pending the wave run
(``.venv/bin/python -m pytest -m db tests/library/test_path_repair.py -q --no-cov``): a dry run lists the groups, the
erase keeps the user's file and writes no tombstone, a group with a combine copy is left alone and a group with a
claim is refused without ``include_claimed``. That the kept photo is then refreshed from its file is the ingest
service's own test (``tests/library/test_changed_file_same_photo.py``) and the wave's live row.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config.engine_client import REFUSED_MESSAGE
from src.db.repos import path_repair as repo
from src.domain.job_failure import JobFailedError
from src.services.curation.bulk_ingest.sender import BatchSignInRefusedError
from src.services.erasure import files, runner
from src.services.library import path_repair as pr
from src.services.library.settings import LibraryValues
from src.services.models.model_wait import ModelsState
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')
T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def _image_id(photo_key: int) -> str:
    return uuid.UUID(int=photo_key).hex


def _group(*claims: int, combined: bool = False, key: str = 'source/photos/a.jpg') -> pr.Group:
    """Present photos 10, 11, ... of one key, oldest first, with the given count of live human claims each."""
    members = tuple(
        pr.Member(10 + i, T0 + dt.timedelta(days=i), n, _image_id(10 + i))
        for i, n in enumerate(claims)
    )
    return pr.Group(key, members, combined)


# --- the plan of one group ------------------------------------------------------------------------------------


def test_the_oldest_photo_is_kept_and_the_newer_ones_go() -> None:
    plan = pr.plan_group(_group(0, 0, 0), include_claimed=False)

    assert (plan.action, plan.keep, plan.drop) == (pr.Action.REPAIR, 10, (11, 12))


def test_a_group_with_a_combine_copy_is_left_alone_even_with_claims_allowed() -> None:
    plan = pr.plan_group(_group(0, 0, combined=True), include_claimed=True)

    assert plan.action is pr.Action.COMBINE_LEFT_ALONE


def test_a_newer_photo_with_a_claim_is_refused_unless_claims_are_included() -> None:
    group = _group(0, 2)

    assert pr.plan_group(group, include_claimed=False).action is pr.Action.CLAIMS_REFUSED
    assert pr.plan_group(group, include_claimed=True).action is pr.Action.REPAIR


def test_the_claims_of_the_kept_photo_do_not_block_the_repair() -> None:
    assert pr.plan_group(_group(5, 0), include_claimed=False).action is pr.Action.REPAIR


# --- the survey -------------------------------------------------------------------------------------------------


def _found(key: str, *photos: int) -> repo.SamePathGroup:
    return repo.SamePathGroup(
        key,
        photos,
        tuple(T0 + dt.timedelta(days=i) for i, _ in enumerate(photos)),
        tuple(uuid.UUID(int=k) for k in photos),
    )


class Pages:
    """The repository's reads over a fixed list of groups: keyset pages in key order, and the facts by photo."""

    def __init__(self, groups: list[repo.SamePathGroup], facts: dict[int, repo.PhotoFacts]) -> None:
        self.groups = sorted(groups, key=lambda g: g.storage_key)
        self.facts = facts
        self.afters: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def page(
            _s: Any, _p: Any, after: str, limit: int, *, source_prefix: str, state_prefix: str
        ) -> list[repo.SamePathGroup]:
            assert (source_prefix, state_prefix) == ('source/', 'source/project_state/')
            self.afters.append(after)
            return [g for g in self.groups if g.storage_key > after][:limit]

        async def facts(_s: Any, _p: Any, keys: Any) -> dict[int, repo.PhotoFacts]:
            return {k: self.facts[k] for k in keys if k in self.facts}

        monkeypatch.setattr(repo, 'same_path_groups_page', page)
        monkeypatch.setattr(repo, 'photo_facts', facts)


@asynccontextmanager
async def _session() -> AsyncIterator[Any]:
    yield object()


async def _plans(include_claimed: bool = False) -> list[pr.GroupPlan]:
    return [
        p
        async for page in pr.survey_pages(_session, PROJECT, include_claimed=include_claimed)
        for p in page
    ]


@pytest.mark.asyncio
async def test_the_survey_pages_by_the_last_key_and_stops_at_an_empty_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pr, 'GROUP_PAGE', 2)
    keys = [f'source/photos/{c}.jpg' for c in 'abcde']
    pages = Pages([_found(k, i * 2 + 1, i * 2 + 2) for i, k in enumerate(keys)], {})
    pages.install(monkeypatch)

    plans = await _plans()

    assert [p.group.storage_key for p in plans] == keys
    assert pages.afters == ['', keys[1], keys[3], keys[4]], (
        'each page starts after the last key of the one before'
    )


@pytest.mark.asyncio
async def test_the_survey_reads_the_facts_and_leaves_out_what_is_no_watched_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = Pages(
        [
            _found('source/photos/plain.jpg', 1, 2),
            _found('source/photos/combined.jpg', 3, 4),
            _found('source/photos/claimed.jpg', 5, 6),
            _found('source/photos/.op-quarantine/2026/gone.jpg', 7, 8),
        ],
        {
            4: repo.PhotoFacts(combined=True, human_claims=0),
            6: repo.PhotoFacts(combined=False, human_claims=3),
        },
    )
    pages.install(monkeypatch)

    plans = {p.group.storage_key.rsplit('/', 1)[-1]: p.action for p in await _plans()}

    assert plans == {
        'plain.jpg': pr.Action.REPAIR,
        'combined.jpg': pr.Action.COMBINE_LEFT_ALONE,
        'claimed.jpg': pr.Action.CLAIMS_REFUSED,
    }


@pytest.mark.asyncio
async def test_the_survey_carries_the_wire_image_id_of_each_photo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Pages([_found('source/photos/a.jpg', 7, 9)], {}).install(monkeypatch)

    (plan,) = await _plans()

    assert [(m.photo_key, m.image_id) for m in plan.group.members] == [
        (7, '00000000000000000000000000000007'),
        (9, '00000000000000000000000000000009'),
    ]


# --- the job body -----------------------------------------------------------------------------------------------


class Ctx:
    def __init__(self, params: dict[str, Any] | None = None, *, cancelled: bool = False) -> None:
        self.params = params or {}
        self.job_id = uuid.uuid4()
        self.project_slug = 'lib'
        self._cancelled = cancelled

    def cancelled(self) -> bool:
        return self._cancelled

    async def progress(self, *_: Any, **__: Any) -> None:
        return None

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        yield object()


class Sender:
    """The ingest route: answers each path as the refresh of its kept photo, or as the failure a test asks for."""

    def __init__(self, failing: frozenset[str] = frozenset()) -> None:
        self.batches: list[list[str]] = []
        self.failing = failing
        self.closed = False

    async def post_batch(
        self, paths: list[str], *, source: str, run_id: str, stages: Any = None
    ) -> dict[str, Any]:
        assert source == pr.SOURCE_TAG
        self.batches.append(list(paths))
        results = [
            {'status': 'failed', 'image_path': p, 'error': 'path_held_twice'}
            if p in self.failing
            else {'status': 'success', 'image_path': p, 'refreshed': True}
            for p in paths
        ]
        return {'results': results}

    async def aclose(self) -> None:
        self.closed = True


def _wire_job(
    monkeypatch: pytest.MonkeyPatch,
    pages: Pages,
    sender: Sender,
    engine: ModelsState | None = None,
) -> list[tuple[int, ...]]:
    """The job over the fakes; the keys each erase was asked for are returned."""

    async def read_engine() -> ModelsState:
        return engine or ModelsState(required=1)

    monkeypatch.setattr(pr, 'read_models_state', read_engine)
    pages.install(monkeypatch)
    erased: list[tuple[int, ...]] = []

    async def erase(
        _job: Any, _project: Any, subject: Any, *, reach_copies: bool
    ) -> runner.ErasureResult:
        assert isinstance(subject, runner.SupersededPhotos)
        assert reach_copies is False
        erased.append(subject.keys)
        return cast('runner.ErasureResult', SimpleNamespace(n_photos=len(subject.keys)))

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    monkeypatch.setattr(pr, 'erase_photos', erase)
    monkeypatch.setattr(pr, 'bound_job_project', bound)
    monkeypatch.setattr(pr, 'url_sender', lambda *_a, **_k: sender)
    monkeypatch.setattr(pr, 'loopback_url', lambda: 'http://api')
    monkeypatch.setattr(pr, 'key_path', lambda key: Path('/data') / key)
    return erased


@pytest.mark.asyncio
async def test_the_job_removes_the_newer_photos_then_sends_the_path_once_and_leaves_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = Pages(
        [
            _found('source/photos/plain.jpg', 1, 2, 3),
            _found('source/photos/combined.jpg', 4, 5),
            _found('source/photos/claimed.jpg', 6, 7),
        ],
        {5: repo.PhotoFacts(combined=True, human_claims=0), 7: repo.PhotoFacts(False, 1)},
    )
    sender = Sender()
    erased = _wire_job(monkeypatch, pages, sender)

    result = await pr.run(fake_job_context(Ctx()))

    assert erased == [(2, 3)], 'only the plain group goes, and never its oldest photo'
    assert sender.batches == [['/data/source/photos/plain.jpg']]
    assert sender.closed
    assert result.with_errors is False
    assert result.result is not None
    assert {k: result.result[k] for k in (
        'groups', 'repaired', 'photos_removed', 'refreshed',
        'combine_copies_left_alone', 'refused_for_claims',
    )} == {
        'groups': 3, 'repaired': 1, 'photos_removed': 2, 'refreshed': 1,
        'combine_copies_left_alone': 1, 'refused_for_claims': 1,
    }  # fmt: skip


@pytest.mark.asyncio
async def test_include_claimed_repairs_the_group_with_a_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = Pages([_found('source/photos/claimed.jpg', 6, 7)], {7: repo.PhotoFacts(False, 1)})
    erased = _wire_job(monkeypatch, pages, Sender())

    await pr.run(fake_job_context(Ctx({'include_claimed': True})))

    assert erased == [(7,)]


@pytest.mark.asyncio
async def test_a_path_the_route_refuses_is_counted_and_ends_the_job_with_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = Pages([_found('source/photos/a.jpg', 1, 2), _found('source/photos/b.jpg', 3, 4)], {})
    sender = Sender(failing=frozenset({'/data/source/photos/b.jpg'}))
    _wire_job(monkeypatch, pages, sender)

    result = await pr.run(fake_job_context(Ctx()))

    assert result.with_errors is True
    assert result.result is not None
    assert (result.result['refreshed'], result.result['send_failed']) == (1, 1)
    assert 'path_held_twice' in result.result['failures'][0]


@pytest.mark.asyncio
async def test_a_refused_engine_sign_in_stops_the_repair_before_it_removes_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Refused(Sender):
        async def post_batch(
            self, paths: list[str], *, source: str, run_id: str, stages: Any = None
        ) -> dict[str, Any]:
            raise BatchSignInRefusedError(REFUSED_MESSAGE)

    pages = Pages([_found('source/photos/a.jpg', 1, 2), _found('source/photos/b.jpg', 3, 4)], {})
    monkeypatch.setattr(pr, 'GROUP_PAGE', 1)
    sender = Refused()
    erased = _wire_job(monkeypatch, pages, sender)

    with pytest.raises(JobFailedError) as failed:
        await pr.run(fake_job_context(Ctx()))

    assert failed.value.code == 'engine_credentials_refused'
    assert erased == [(2,)]
    assert sender.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('engine', 'code'),
    [
        (
            ModelsState(required=1, unreadable='UpstreamError', refused=True),
            'engine_credentials_refused',
        ),
        (ModelsState(required=1, unreadable='TimeoutError'), 'engine_unavailable'),
        (
            ModelsState(required=1, waiting=({'name': 'm', 'state': 'LOADING', 'reason': ''},)),
            'engine_unavailable',
        ),
    ],
    ids=['refused', 'down', 'loading'],
)
async def test_nothing_is_removed_while_the_engine_cannot_refresh_the_kept_photo(
    monkeypatch: pytest.MonkeyPatch, engine: ModelsState, code: str
) -> None:
    sender = Sender()
    erased = _wire_job(
        monkeypatch, Pages([_found('source/photos/a.jpg', 1, 2)], {}), sender, engine
    )

    with pytest.raises(JobFailedError) as failed:
        await pr.run(fake_job_context(Ctx()))

    assert failed.value.code == code
    assert erased == []
    assert sender.batches == []


@pytest.mark.asyncio
async def test_a_cancelled_job_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = Pages([_found('source/photos/a.jpg', 1, 2)], {})
    sender = Sender()
    erased = _wire_job(monkeypatch, pages, sender)

    result = await pr.run(fake_job_context(Ctx(cancelled=True)))

    assert erased == []
    assert sender.batches == []
    assert result.result is not None
    assert result.result['cancelled'] is True


# --- against PostgreSQL: pending the wave run ---------------------------------------------------------------------


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Rust front the erase file step calls, and the object store: what they were asked to remove."""
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    store = MagicMock()
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: store)
    monkeypatch.setattr(files, 'storage_root_paths', list)
    client.store = store
    return client


class World:
    """A library with photos at chosen keys; ``rows`` reads as the superuser."""

    def __init__(self, pg: Any) -> None:
        from _library_gf_seed import library_project

        self.pg = pg
        self.project = library_project(pg, 'repair')

    def rows(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        import psycopg

        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            cur = conn.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def photos(self, n: int) -> list[int]:
        from _library_gf_seed import library_photos

        return asyncio.run(library_photos(self.project, n))

    def place(self, keys: list[int], storage_key: str) -> None:
        """Put the photos at one key, the first oldest."""
        for age, key in enumerate(keys):
            self.rows(
                "UPDATE photos SET storage_key = %s, created_at = now() - %s * interval '1 day' "
                'WHERE photo_key = %s',
                storage_key, len(keys) - age, key,
            )  # fmt: skip

    def job(self) -> uuid.UUID:
        job = uuid.uuid4()
        self.rows(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_path_repair', 'library', 'queued', interval '1 hour', 'test')",
            job, self.project,
        )  # fmt: skip
        return job

    def claim(self, photo_key: int) -> None:
        self.rows(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
            "VALUES (%s, 'human', 'api', 'favourite_set', 'photo', %s, '{\"value\": true}'::jsonb)",
            self.project, photo_key,
        )  # fmt: skip

    def combine_copy(self, photo_key: int) -> None:
        self.rows(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, origin_image_id) '
            "VALUES (%s, %s, 'combine', 'other', gen_random_uuid())",
            photo_key, self.project,
        )  # fmt: skip


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> World:
    return World(pg)


async def _survey(world: World, *, include_claimed: bool = False) -> dict[str, pr.GroupPlan]:
    from src.db.session import async_session_factory, project_tx

    @asynccontextmanager
    async def opener() -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, world.project):
            yield session

    return {
        p.group.storage_key: p
        async for page in pr.survey_pages(opener, world.project, include_claimed=include_claimed)
        for p in page
    }


@pytest.mark.db
def test_a_dry_run_lists_the_groups_with_what_the_job_would_do(world: World) -> None:
    one, two, three, lone, up_a, up_b, hidden_a, hidden_b = world.photos(8)
    world.place([one, two, three], 'source/lib/a.jpg')
    world.place([lone], 'source/lib/lone.jpg')
    world.place([up_a, up_b], 'source/project_state/lib/uploads/x.jpg')
    world.place([hidden_a, hidden_b], 'source/lib/.op-quarantine/2026/y.jpg')

    plans = asyncio.run(_survey(world))

    assert set(plans) == {'source/lib/a.jpg'}, (
        'one photo, an upload and the quarantine are no groups'
    )
    plan = plans['source/lib/a.jpg']
    assert (plan.action, plan.keep, plan.drop) == (pr.Action.REPAIR, one, (two, three))


@pytest.mark.db
def test_a_group_with_a_combine_copy_is_left_alone_and_a_group_with_a_claim_is_refused(
    world: World,
) -> None:
    c1, c2, k1, k2 = world.photos(4)
    world.place([c1, c2], 'source/lib/combined.jpg')
    world.combine_copy(c2)
    world.place([k1, k2], 'source/lib/claimed.jpg')
    world.claim(k2)

    plans = asyncio.run(_survey(world))
    allowed = asyncio.run(_survey(world, include_claimed=True))

    assert plans['source/lib/combined.jpg'].action is pr.Action.COMBINE_LEFT_ALONE
    assert plans['source/lib/claimed.jpg'].action is pr.Action.CLAIMS_REFUSED
    assert allowed['source/lib/claimed.jpg'].action is pr.Action.REPAIR
    assert allowed['source/lib/combined.jpg'].action is pr.Action.COMBINE_LEFT_ALONE


@pytest.mark.db
def test_a_withdrawn_claim_does_not_refuse_the_group(world: World) -> None:
    k1, k2 = world.photos(2)
    world.place([k1, k2], 'source/lib/claimed.jpg')
    world.claim(k2)
    world.rows(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, withdraws_claim_id, payload) '
        "SELECT project_id, 'human', 'api', 'withdraw', 'claim', claim_id, '{}'::jsonb FROM claims "
        "WHERE photo_key = %s AND kind = 'favourite_set'",
        k2,
    )

    plans = asyncio.run(_survey(world))

    assert plans['source/lib/claimed.jpg'].action is pr.Action.REPAIR


@pytest.mark.db
def test_the_erase_removes_the_newer_rows_and_leaves_the_file_and_no_tombstone(
    world: World, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the library's quarantine on: a superseded photo's file is neither moved aside nor remembered as
    erased, and the kept photo and its sidecar are untouched."""

    async def quarantine_on(*_: Any) -> LibraryValues:
        return LibraryValues(quarantine=True)

    monkeypatch.setattr(runner, 'read_values', quarantine_on)
    old, new = world.photos(2)
    world.place([old, new], 'source/lib/a.jpg')
    new_image = world.rows('SELECT image_id FROM photos WHERE photo_key = %s', new)[0][0]
    plan = asyncio.run(_survey(world))['source/lib/a.jpg']

    removed = asyncio.run(pr._erase(world.job(), world.project, [plan]))

    assert removed == 1
    assert world.rows(
        'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', world.project
    ) == [(old,)]
    assert world.rows(
        'SELECT count(*) FROM erased_originals WHERE project_id = %s', world.project
    ) == [(0,)]
    derived = (
        [i for call in front.forget_derived.call_args_list for i in call.args[1:][0:1][0]]
        if any(len(c.args) > 1 for c in front.forget_derived.call_args_list)
        else []
    )
    assert derived == [new_image.hex], "only the erased photo's derived files go"
    front.forget_originals.assert_not_called()
    front.store.delete_upload.assert_not_called()
    sidecars = [p for c in front.forget_derived.call_args_list for p in c.kwargs.get('paths', [])]
    assert sidecars == [], 'the kept photo shares the key, so its sidecar stays'
    assert asyncio.run(_survey(world)) == {}, 'the group is gone'
