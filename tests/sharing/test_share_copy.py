"""A contributor's copy from their own library into a shared album (chapter 15 INTERFACE section 8, lane L-CP).

The first group is offline: the job's decisions with its reads and writes replaced by recorders (which photos are
only added, which are landed, what the answer counts, what a refused library or policy does). The second group
(``-m db``, pending the wave run) calls the route as each principal against the real tables.
"""

from __future__ import annotations

import types
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from test_album_roles import Roles, as_person, make_client

from src.clients.photo_path import LandedCopy
from src.clients.photo_path_errors import PhotoPathError
from src.config.projects import ProjectRecord
from src.core.exceptions import RequestRejectedError
from src.db.session import current_actor, share_actor
from src.domain.content_ref import ContentRef
from src.domain.share_roles import ROUTE_ROLES
from src.domain.share_words import (
    CONTRIBUTOR,
    COPY_FAILED_WORDS,
    COPY_NEEDS_KEEP_WORDS,
    COPY_SLICE,
    copy_result_words,
)
from src.routers._access import ROUTE_ACCESS
from src.schemas.curation.sharing_reads import SharedCopy
from src.services.accounts import AccountRefusalError
from src.services.library.memories.eligibility import PHOTO_ONLY, SharedEligibility
from src.services.sharing import copy, uploads
from tests._fake_args import fake_as


KEY = 41
SHARE = 'b' * 8
PROJECT = uuid.uuid4()
OWN = uuid.uuid4()


def _sha(n: int) -> str:
    return f'{n:064x}'


def _source(n: int) -> copy.CopySource:
    return copy.CopySource(
        f'{n:032x}', f'store/projects/3/originals/00/{_sha(n)}', _sha(n), f'IMG_{n}.JPG'
    )


def _scope() -> Any:
    return types.SimpleNamespace(project_id=PROJECT, recipient_project_id=OWN)


class _Job:
    def __init__(
        self, params: dict[str, Any] | None = None, *, stop_after: int | None = None
    ) -> None:
        self.params = params or {}
        self.progress_seen: list[tuple[int, int | None]] = []
        self._stop_after = stop_after
        self.clients: list[str] = []

    async def client(self, name: str) -> Any:
        self.clients.append(name)
        return types.SimpleNamespace(service=_worker_service)

    def cancelled(self) -> bool:
        return self._stop_after is not None and len(self.progress_seen) > self._stop_after

    async def progress(self, done: int, total: int | None = None, **_k: Any) -> None:
        self.progress_seen.append((done, total))


WHO: Any = object()
SERVICE: Any = object()


async def _worker_service() -> Any:
    return SERVICE


def _job(params: dict[str, Any] | None = None, *, stop_after: int | None = None) -> Any:
    return _Job(params, stop_after=stop_after)


# --- words and tables -------------------------------------------------------------------------------------


def test_the_route_is_a_shared_route_for_a_contributor_or_better() -> None:
    key = ('POST', '/curation/shared/albums/{share_id}/copy')
    assert ROUTE_ACCESS[key] == 'shared'
    assert ROUTE_ROLES[key] == CONTRIBUTOR


@pytest.mark.parametrize(
    ('identifier', 'storage_key', 'want'),
    [
        ('/home/sam/Trips/IMG_1.JPG', 'store/projects/3/originals/00/aa', 'IMG_1.JPG'),
        ('C:\\Users\\sam\\IMG_2.heic', 'source/x/IMG_2.heic', 'IMG_2.heic'),
        (None, 'source/camera/2019/IMG_3.jpg', 'IMG_3.jpg'),
        (None, 'store/projects/3/originals/00/aa', 'ab' * 16),
    ],
)
def test_the_copy_is_recorded_under_a_file_name_never_a_folder_of_the_contributors_computer(
    identifier: str | None, storage_key: str, want: str
) -> None:
    assert copy._identifier('ab' * 16, identifier, storage_key) == want


# --- start ------------------------------------------------------------------------------------------------


@pytest.fixture
def start_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {'jobs': []}
    record = types.SimpleNamespace(id=OWN, status='active', slug='mine')
    other = types.SimpleNamespace(id=uuid.uuid4(), status='active', slug='theirs')

    class Registry:
        async def lookup(self, slug: str) -> Any:
            seen.setdefault('registry_actors', []).append(current_actor())
            return {
                'mine': record,
                'theirs': other,
                'album': types.SimpleNamespace(id=PROJECT, status='active', slug='album'),
            }.get(slug)

    async def own_library(_person: int) -> uuid.UUID | None:
        return seen.get('own', OWN)

    async def policy(_record: Any, _person: int) -> None:
        if seen.get('no_keep'):
            raise copy.rejection(409, 'location_forbidden', COPY_NEEDS_KEEP_WORDS)

    @asynccontextmanager
    async def share_read(_scope: Any):
        yield object()

    async def owner_key_of(_session: Any, _project: Any) -> int:
        return 9

    async def start_job(_session: Any, kind: str, project: Any, **kw: Any) -> Any:
        seen['jobs'].append((kind, project, kw))
        return types.SimpleNamespace(job=types.SimpleNamespace(id=uuid.uuid4()))

    @asynccontextmanager
    async def session():
        yield object()

    monkeypatch.setattr(copy, 'get_project_registry', Registry)
    monkeypatch.setattr(copy.credentials, 'own_library', own_library)
    monkeypatch.setattr(copy, '_require_keep', policy)
    monkeypatch.setattr(copy.views, 'share_read', share_read)
    monkeypatch.setattr(copy, 'owner_key_of', owner_key_of)
    monkeypatch.setattr(copy, 'start_job', start_job)
    monkeypatch.setattr(copy, 'async_session_factory', lambda: session)
    monkeypatch.setattr(
        copy, 'bind_user_actor', lambda key: seen.setdefault('actors', []).append(key) or _Null()
    )
    return seen


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_a: object) -> None:
        return None


def _body(slug: str, *ids: str) -> SharedCopy:
    return SharedCopy(from_project=slug, image_ids=list(ids) or ['a' * 32])


@pytest.mark.asyncio
@pytest.mark.parametrize('slug', ['theirs', 'album', 'nowhere'])
async def test_a_library_that_is_not_the_contributors_own_is_the_one_404(
    start_world: dict[str, Any], slug: str
) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await copy.start(_scope(), SHARE, 5, _body(slug))
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'share_not_found'
    assert start_world['jobs'] == []


@pytest.mark.asyncio
async def test_the_registry_is_read_as_the_system_never_as_the_share(
    start_world: dict[str, Any],
) -> None:
    """The route runs under the album's share actor, which may not open the deployment transaction the registry's
    revision poll needs: a lookup made as the share is refused by the database and answered as the one 404, so
    no copy could ever start (finding P15-17 of the ch15 gate on w25)."""
    with share_actor('album', 7, 5):
        await copy.start(_scope(), SHARE, 5, _body('mine'))
    actors = start_world['registry_actors']
    assert actors
    assert {a.kind for a in actors if a is not None} == {'system'}


@pytest.mark.asyncio
async def test_a_person_with_no_library_of_their_own_cannot_copy(
    start_world: dict[str, Any],
) -> None:
    start_world['own'] = None
    with pytest.raises(RequestRejectedError) as caught:
        await copy.start(_scope(), SHARE, 5, _body('mine'))
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_library_whose_policy_keeps_no_place_is_refused_with_a_sentence(
    start_world: dict[str, Any],
) -> None:
    start_world['no_keep'] = True
    with pytest.raises(RequestRejectedError) as caught:
        await copy.start(_scope(), SHARE, 5, _body('mine'))
    assert caught.value.status_code == 409
    assert caught.value.detail['error'] == 'location_forbidden'
    assert caught.value.detail['message'] == COPY_NEEDS_KEEP_WORDS
    assert start_world['jobs'] == []


@pytest.mark.asyncio
async def test_the_job_is_queued_in_the_albums_library_as_its_owner_with_wire_ids_only(
    start_world: dict[str, Any],
) -> None:
    ref = await copy.start(_scope(), SHARE, 5, _body('mine', 'a' * 32, 'b' * 32, 'a' * 32))
    ((kind, project, kw),) = start_world['jobs']
    assert (kind, project) == ('share_copy', PROJECT)
    assert kw['params'] == {
        'share_id': SHARE,
        'contributor': 5,
        'from_project': 'mine',
        'image_ids': ['a' * 32, 'b' * 32],
    }
    assert start_world['actors'][-1] == 9, (
        'the owner is a member of the library; the contributor is not'
    )
    assert (ref.kind, ref.label) == ('share_copy', 'Copying 2 photos')


# --- the copy ---------------------------------------------------------------------------------------------


@pytest.fixture
def copy_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'held': {},
        'added_existing': [],
        'landed': [],
        'committed': [],
        'services': [],
        'refuse': set(),
    }

    async def held(_scope: Any, _sources: Any) -> dict[str, str]:
        return state['held']

    async def add_existing(_scope: Any, _who: Any, ids: list[str]) -> int:
        state['added_existing'].append(list(ids))
        return len(ids)

    class Client:
        async def land_copy(self, project_key: int, items: list[Any]) -> list[Any]:
            state['landed'].append([i.sha256 for i in items])
            return [
                PhotoPathError(i.key, 'digest_mismatch', 'no')
                if i.sha256 in state['refuse']
                else LandedCopy(
                    i.key,
                    f'landing/{project_key}/{i.sha256}.u.0',
                    ContentRef(7, 'c' * 32, i.sha256),
                )
                for i in items
            ]

    async def commit(
        _scope: Any, _who: Any, body: Any, *, registry: Any, service_factory: Any
    ) -> list[bool]:
        state['committed'].append([p.sha256 for p in body.photos])
        state['services'].append(await service_factory())
        return [True for _ in body.photos]

    monkeypatch.setattr(copy, '_held_by_album', held)
    monkeypatch.setattr(copy.uploads, 'add_existing', add_existing)
    monkeypatch.setattr(copy, 'get_photo_path_client', lambda: Client())
    monkeypatch.setattr(copy.uploads, 'commit', commit)
    monkeypatch.setattr(copy, 'current_project_key', lambda: KEY)
    monkeypatch.setattr(copy, 'get_class_registry', lambda: None)
    return state


def _own(*numbers: int) -> copy.OwnPhotos:
    return copy.OwnPhotos(
        asked=len(numbers), eligible=len(numbers), sources=[_source(n) for n in numbers]
    )


@pytest.mark.asyncio
async def test_a_photo_the_album_library_holds_is_only_added_and_its_bytes_are_never_landed(
    copy_world: dict[str, Any],
) -> None:
    copy_world['held'] = {_sha(1): 'held-id'}
    added, cancelled = await copy._copy_into(_job(), _scope(), WHO, _own(1, 2))
    assert (added, cancelled) == (2, False)
    assert copy_world['added_existing'] == [['held-id']]
    assert copy_world['landed'] == [[_sha(2)]]
    assert copy_world['committed'] == [[_sha(2)]]


@pytest.mark.asyncio
async def test_the_commit_ingests_with_the_workers_own_service_never_the_apps(
    copy_world: dict[str, Any],
) -> None:
    """The job runs in a worker, which has no app and so no encoder on it: the ingest of what was landed
    is built by the job's own client (live: 503 "PE encoder not initialized" ended every copy)."""
    job = _job()
    await copy._copy_into(job, _scope(), WHO, _own(1, 2))
    assert copy_world['services'] == [SERVICE]
    assert job.clients == [copy.INGEST_CLIENT]


@pytest.mark.asyncio
async def test_a_copy_of_photos_the_album_holds_builds_no_ingest_service(
    copy_world: dict[str, Any],
) -> None:
    copy_world['held'] = {_sha(1): 'held-id'}
    job = _job()
    await copy._copy_into(job, _scope(), WHO, _own(1))
    assert job.clients == []


def test_the_job_registers_the_workers_ingest_client_the_copy_asks_for() -> None:
    from src.tasks import share_copy as task

    assert set(task.CLIENT_FACTORIES) == {copy.INGEST_CLIENT}


@pytest.mark.asyncio
async def test_a_file_the_front_refuses_is_not_committed_and_not_counted_as_added(
    copy_world: dict[str, Any],
) -> None:
    copy_world['refuse'] = {_sha(2)}
    added, _ = await copy._copy_into(_job(), _scope(), WHO, _own(1, 2, 3))
    assert added == 2
    assert copy_world['committed'] == [[_sha(1), _sha(3)]]


@pytest.mark.asyncio
async def test_photos_are_landed_and_committed_in_slices_with_progress(
    copy_world: dict[str, Any],
) -> None:
    job = _job()
    n = COPY_SLICE * 2 + 5
    added, _ = await copy._copy_into(job, _scope(), WHO, _own(*range(1, n + 1)))
    assert added == n
    assert [len(batch) for batch in copy_world['committed']] == [COPY_SLICE, COPY_SLICE, 5]
    assert job.progress_seen[-1] == (n, n)


@pytest.mark.asyncio
async def test_a_cancelled_job_stops_between_slices_and_says_so(copy_world: dict[str, Any]) -> None:
    job = _job(stop_after=1)
    n = COPY_SLICE * 3
    added, cancelled = await copy._copy_into(job, _scope(), WHO, _own(*range(1, n + 1)))
    assert cancelled is True
    assert 0 < added < n


@pytest.mark.asyncio
async def test_the_owners_quota_ends_the_copy_and_the_rest_is_not_added(
    copy_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {'n': 0}

    async def commit(
        _scope: Any, _who: Any, body: Any, *, registry: Any, service_factory: Any
    ) -> list[bool]:
        calls['n'] += 1
        if calls['n'] == 2:
            raise AccountRefusalError(413, 'quota_exceeded')
        return [True for _ in body.photos]

    monkeypatch.setattr(copy.uploads, 'commit', commit)
    n = COPY_SLICE * 3
    added, cancelled = await copy._copy_into(_job(), _scope(), WHO, _own(*range(1, n + 1)))
    assert (added, cancelled, calls['n']) == (COPY_SLICE, False, 2)


@pytest.mark.asyncio
async def test_the_result_counts_what_was_added_and_what_was_not_and_never_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def binding(share_id: str, *, user_key: int, method: str):
        assert (share_id, user_key, method) == (SHARE, 5, 'POST')
        yield _scope()

    async def own_photos(person: int, slug: str, ids: list[str]) -> copy.OwnPhotos:
        assert (person, slug, ids) == (5, 'mine', ['a' * 32] * 3)
        return copy.OwnPhotos(asked=5, eligible=3, sources=[_source(1), _source(2), _source(3)])

    async def uploader(*_a: Any, **_k: Any) -> Any:
        return object()

    async def copy_into(*_a: Any) -> tuple[int, bool]:
        return 2, False

    required: list[str] = []
    monkeypatch.setattr(copy.guard, 'album_binding', binding)
    monkeypatch.setattr(copy.guard, 'require_role', lambda _scope, least: required.append(least))
    monkeypatch.setattr(copy, '_own_photos', own_photos)
    monkeypatch.setattr(copy.uploads, 'uploader', uploader)
    monkeypatch.setattr(copy, '_copy_into', copy_into)
    job = _job(
        {'share_id': SHARE, 'contributor': 5, 'from_project': 'mine', 'image_ids': ['a' * 32] * 3}
    )
    result = await copy.run_share_copy(job)
    assert result == {'added': 2, 'not_added': 1, 'left_out_by_rules': 2}
    assert required == [CONTRIBUTOR], 'the role is judged again when the job runs'


# --- videos travel with the photos --------------------------------------------------------------------------


def _video(n: int) -> copy.CopySource:
    return copy.CopySource(
        f'{n:032x}', f'store/projects/3/originals/00/{_sha(n)}', _sha(n), f'MOV_{n}.MP4'
    )


@pytest.mark.asyncio
async def test_a_shared_album_of_three_photos_and_two_videos_copies_five_and_a_second_copy_lands_nothing(
    copy_world: dict[str, Any],
) -> None:
    own = copy.OwnPhotos(
        asked=5, eligible=5, sources=[_source(1), _source(2), _source(3), _video(4), _video(5)]
    )
    added, _ = await copy._copy_into(_job(), _scope(), WHO, own)
    assert added == 5
    assert copy_world['committed'] == [[_sha(n) for n in range(1, 6)]]
    copy_world['held'] = {_sha(n): f'held-{n}' for n in range(1, 6)}
    copy_world['landed'].clear()
    copy_world['committed'].clear()
    added, _ = await copy._copy_into(_job(), _scope(), WHO, own)
    assert added == 5, 'the videos are added to the album again, never copied again'
    assert copy_world['landed'] == []
    assert copy_world['committed'] == []


@pytest.fixture
def own_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The contributor's own library with 3 photos and 2 videos, the reads replaced by recorders."""
    state: dict[str, Any] = {'rule_seen': []}
    rows = {
        key: types.SimpleNamespace(
            image_id=f'{key:032x}',
            photo_key=key,
            storage_key=f'store/projects/3/originals/00/{_sha(key)}',
            content_sha256=bytes.fromhex(_sha(key)),
        )
        for key in range(1, 6)
    }

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield

    async def own_library(_person: int, _slug: str, **_k: Any) -> Any:
        return types.SimpleNamespace(id=OWN)

    async def resolve(_project: Any, _selection: Any) -> Any:
        return types.SimpleNamespace(keys=(1, 2, 3), video_keys=(4, 5))

    async def rule(_session: Any, _project: Any) -> Any:
        return SharedEligibility(('a', PHOTO_ONLY), {})

    async def passing(
        _session: Any, _project: Any, keys: Any, where: Any, _params: Any
    ) -> set[int]:
        state['rule_seen'].append((sorted(keys), tuple(where)))
        return {k for k in keys if PHOTO_ONLY not in where or k <= 3}

    async def load(_session: Any, _project: Any, keys: Any) -> list[Any]:
        return [rows[k] for k in sorted(keys)]

    async def names(_session: Any, _project: Any, keys: Any) -> dict[int, Any]:
        return {k: (f'MOV_{k}.MP4' if k > 3 else f'IMG_{k}.JPG', '') for k in keys}

    async def keep(_record: Any, _person: int) -> None:
        return None

    monkeypatch.setattr(copy, '_own_library', own_library)
    monkeypatch.setattr(copy, '_require_keep', keep)
    monkeypatch.setattr(copy, 'resolve_photos_to_send', resolve)
    monkeypatch.setattr(copy, 'shared_eligibility', rule)
    monkeypatch.setattr(copy.share_repo, 'passing', passing)
    monkeypatch.setattr(copy, 'load_photos', load)
    monkeypatch.setattr(copy, 'photo_names', names)
    monkeypatch.setattr(copy, 'async_session_factory', lambda: session)
    monkeypatch.setattr(copy, 'project_tx', tx)
    monkeypatch.setattr(copy, 'bind_user_actor', lambda _key: _Null())
    monkeypatch.setattr(copy, 'bind_project', lambda _record: _Null())
    return state


@pytest.mark.asyncio
async def test_the_videos_of_the_selection_are_read_for_the_copy_under_the_media_rule(
    own_world: dict[str, Any],
) -> None:
    own = await copy._own_photos(5, 'mine', [f'{n:032x}' for n in range(1, 6)])
    assert [s.extension for s in own.sources] == ['.jpg'] * 3 + ['.mp4'] * 2
    assert (own.asked, own.eligible) == (5, 5)
    [(keys, where)] = own_world['rule_seen']
    assert keys == [1, 2, 3, 4, 5]
    assert PHOTO_ONLY not in where


@pytest.fixture
def album_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The album side of a copy and of an upload: the writes replaced by recorders, the rule seen by the check."""
    state: dict[str, Any] = {'rule_seen': [], 'album_added': []}
    keys = {f'{n:032x}': n for n in range(1, 6)}

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield

    async def owner(_scope: Any) -> int:
        return 9

    async def by_id(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
        return {i: keys[i] for i in ids if i in keys}

    async def passing(
        _session: Any, _project: Any, found: Any, where: Any, _params: Any
    ) -> set[int]:
        state['rule_seen'].append(tuple(where))
        return {k for k in found if PHOTO_ONLY not in where or k <= 3}

    async def tell(*_a: Any) -> None:
        return None

    async def wire_id(*_a: Any) -> str:
        return 'album'

    async def add(_scope: Any, _album: str, ids: list[str], _who: Any) -> None:
        state['album_added'].append(list(ids))

    async def contributions(*_a: Any, **_k: Any) -> None:
        return None

    async def kept(*_a: Any) -> bool:
        return True

    monkeypatch.setattr(uploads, '_owner', owner)
    monkeypatch.setattr(uploads, 'photo_keys_by_image_id', by_id)
    monkeypatch.setattr(uploads.repo, 'passing', passing)
    monkeypatch.setattr(uploads.repo, 'keep_share', kept)
    monkeypatch.setattr(uploads.repo, 'add_contributions', contributions)
    monkeypatch.setattr(uploads, '_tell_owner', tell)
    monkeypatch.setattr(uploads, '_album_wire_id', wire_id)
    monkeypatch.setattr(uploads, '_add_to_album', add)
    monkeypatch.setattr(uploads, 'async_session_factory', lambda: session)
    monkeypatch.setattr(uploads, 'project_tx', tx)
    monkeypatch.setattr(uploads, 'bind_user_actor', lambda _key: _Null())
    return state


def _album_scope() -> Any:
    return types.SimpleNamespace(project_id=PROJECT, rule=SharedEligibility(('a', PHOTO_ONLY), {}))


@pytest.mark.asyncio
async def test_a_video_the_library_already_holds_is_added_to_the_album_like_a_photo(
    album_world: dict[str, Any],
) -> None:
    who = uploads.Uploader(1, uuid.uuid4(), 2, None, 5, None)
    ids = [f'{n:032x}' for n in range(1, 6)]
    assert await uploads.add_existing(_album_scope(), who, ids) == 5
    assert album_world['album_added'] == [ids]
    assert PHOTO_ONLY not in album_world['rule_seen'][0]


@pytest.mark.asyncio
async def test_a_duplicate_video_of_an_upload_is_added_to_the_album_like_a_duplicate_photo(
    album_world: dict[str, Any],
) -> None:
    who = uploads.Uploader(1, uuid.uuid4(), 2, None, 5, None)
    ids = [f'{n:032x}' for n in range(1, 6)]
    results = [types.SimpleNamespace(status='duplicate', image_id=i) for i in ids]
    answer: Any = types.SimpleNamespace(results=results)
    await uploads._record(_album_scope(), who, 9, answer)
    assert album_world['album_added'] == [ids]


# --- the location policy ----------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('policy', 'refused'),
    [('store', False), ('store_coarse', True), ('drop', True)],
)
async def test_only_a_policy_that_keeps_the_place_lets_the_original_be_copied(
    monkeypatch: pytest.MonkeyPatch, policy: str, refused: bool
) -> None:
    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield

    async def get_settings(_session: Any, _project: Any) -> Any:
        return types.SimpleNamespace(location_policy=policy)

    monkeypatch.setattr(copy, 'async_session_factory', lambda: session)
    monkeypatch.setattr(copy, 'project_tx', tx)
    monkeypatch.setattr(copy.settings_repo, 'get_settings', get_settings)
    monkeypatch.setattr(copy, 'bind_user_actor', lambda _key: _Null())
    record = fake_as(ProjectRecord, types.SimpleNamespace(id=OWN))
    if not refused:
        await copy._require_keep(record, 5)
        return
    with pytest.raises(RequestRejectedError) as caught:
        await copy._require_keep(record, 5)
    assert (caught.value.status_code, caught.value.detail['error']) == (409, 'location_forbidden')


# --- the route against the real tables (database tier, pending the wave run) ---------------------------------


def _copy_url(shared: Any) -> str:
    return f'/curation/shared/albums/{shared.share_id}/copy'


def _ask(shared: Any, client: Any, who: dict[str, str], slug: str = 'holiday') -> Any:
    body = {'from_project': slug, 'image_ids': [shared.ids([0])[0]]}
    return client.post(_copy_url(shared), json=body, headers=who)


@pytest.mark.db
def test_a_viewer_cannot_copy_and_a_stranger_does_not_find_the_share(
    shared: Any, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client(shared, monkeypatch)
    roles = Roles(shared)
    viewer = _ask(shared, client, as_person(roles.viewer))
    assert (viewer.status_code, viewer.json()['detail']['error']) == (403, 'share_role_missing')
    stranger = _ask(shared, client, as_person(roles.stranger))
    assert (stranger.status_code, stranger.json()['detail']['error']) == (404, 'share_not_found')
    anonymous = _ask(shared, client, {})
    assert anonymous.status_code == 401


@pytest.mark.db
def test_a_contributor_names_a_library_that_is_not_theirs_and_gets_the_one_404(
    shared: Any, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alice holds no library of her own here, and the album's library is no library of hers to copy from."""
    client = make_client(shared, monkeypatch)
    album_library = shared.conn.execute(
        'SELECT slug FROM projects WHERE id = %s', (shared.lib.project,)
    ).fetchone()[0]
    for slug in ('holiday', album_library):
        answer = _ask(shared, client, as_person(shared.alice), slug)
        assert (answer.status_code, answer.json()['detail']['error']) == (404, 'share_not_found')


# --- the status route --------------------------------------------------------------------------------------


def test_the_status_route_is_a_shared_route_for_a_contributor_or_better() -> None:
    key = ('GET', '/curation/shared/albums/{share_id}/copy/{job_id}')
    assert ROUTE_ACCESS[key] == 'shared'
    assert ROUTE_ROLES[key] == CONTRIBUTOR


def _row(**over: Any) -> Any:
    row = types.SimpleNamespace(
        id=uuid.uuid4(),
        status='completed',
        params={'share_id': SHARE, 'contributor': 5},
        progress={'done': 3, 'total': 4, 'stage': 'copying', 'counters': {'added': 3}},
        result={'added': 3, 'not_added': 1, 'left_out_by_rules': 2},
        error_code=None,
    )
    for name, value in over.items():
        setattr(row, name, value)
    return row


@pytest.fixture
def status_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'row': _row()}

    class Session:
        async def run_sync(self, fn: Any) -> Any:
            return fn(None)

    @asynccontextmanager
    async def share_read(_scope: Any):
        yield Session()

    def get_one(_session: Any, flt: Any, job_id: uuid.UUID) -> Any:
        state['asked'] = (flt.project_id, tuple(flt.kinds), job_id)
        row = state['row']
        return None if row is None else types.SimpleNamespace(row=row)

    monkeypatch.setattr(copy.views, 'share_read', share_read)
    monkeypatch.setattr(copy.listing, 'get_one', get_one)
    return state


@pytest.mark.asyncio
async def test_the_contributor_who_started_the_copy_reads_its_result_and_the_words(
    status_world: dict[str, Any],
) -> None:
    job = status_world['row'].id
    got = await copy.status(_scope(), SHARE, 5, job)
    assert status_world['asked'] == (PROJECT, ('share_copy',), job)
    assert got.status == 'completed'
    assert got.result is not None
    assert (got.result.added, got.result.not_added, got.result.left_out_by_rules) == (3, 1, 2)
    assert got.result.cancelled is False
    assert got.message == copy_result_words(3, 1, 2, cancelled=False)
    assert (got.done, got.total) == (3, 4)


@pytest.mark.asyncio
async def test_a_running_copy_has_progress_and_no_result(status_world: dict[str, Any]) -> None:
    status_world['row'] = _row(status='running', result=None)
    got = await copy.status(_scope(), SHARE, 5, status_world['row'].id)
    assert got.result is None
    assert got.message is None
    assert got.status == 'running'


@pytest.mark.asyncio
async def test_a_failed_copy_has_a_sentence_and_no_result(status_world: dict[str, Any]) -> None:
    status_world['row'] = _row(status='failed', result=None)
    got = await copy.status(_scope(), SHARE, 5, status_world['row'].id)
    assert got.result is None
    assert got.message == COPY_FAILED_WORDS


@pytest.mark.asyncio
async def test_a_failed_copy_is_served_with_the_jobs_error_code(
    status_world: dict[str, Any],
) -> None:
    status_world['row'] = _row(status='failed', result=None, error_code='handler_error')
    got = await copy.status(_scope(), SHARE, 5, status_world['row'].id)
    assert got.error_code == 'handler_error'
    assert got.message == COPY_FAILED_WORDS


@pytest.mark.asyncio
async def test_a_copy_that_did_not_fail_has_no_error_code(status_world: dict[str, Any]) -> None:
    got = await copy.status(_scope(), SHARE, 5, status_world['row'].id)
    assert got.error_code is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'params',
    [
        {'share_id': SHARE, 'contributor': 6},
        {'share_id': 'c' * 8, 'contributor': 5},
        {},
    ],
)
async def test_anyone_else_and_another_albums_job_get_the_one_404(
    status_world: dict[str, Any], params: dict[str, Any]
) -> None:
    status_world['row'] = _row(params=params)
    with pytest.raises(RequestRejectedError) as caught:
        await copy.status(_scope(), SHARE, 5, status_world['row'].id)
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'share_not_found'


@pytest.mark.asyncio
async def test_an_unknown_job_is_the_same_404(status_world: dict[str, Any]) -> None:
    status_world['row'] = None
    with pytest.raises(RequestRejectedError) as caught:
        await copy.status(_scope(), SHARE, 5, uuid.uuid4())
    assert caught.value.status_code == 404


def test_the_result_words_say_what_happened_in_the_contributors_terms() -> None:
    assert copy_result_words(3, 1, 2, cancelled=False) == (
        '3 photos added. 1 photo not added. 2 photos left out by your rules.'
    )
    assert copy_result_words(1, 0, 0, cancelled=False) == '1 photo added.'
    assert copy_result_words(0, 0, 0, cancelled=True) == 'Stopped. No photos added.'
