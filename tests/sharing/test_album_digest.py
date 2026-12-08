"""Photos added to a shared album tell the people it is shared with, one digest for each person and album and
window (chapter 15 section 1, "Email"). The first group is offline: the audience, the rows an add writes and who is
left out. The database cases (``-m db``) run the grantee statement and the whole path as the application role."""

from __future__ import annotations

import datetime as dt
import types
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.config.accounts import account_settings
from src.config.smtp import smtp_settings
from src.db.repos import album_shares
from src.db.session import bind_user_actor
from src.services.library import album_members
from src.services.sharing import audience, directory, uploads
from src.services.sharing.email import outbox


if TYPE_CHECKING:
    from collections.abc import Iterator

SHARE = uuid.uuid4()
PROJECT = uuid.uuid4()


@pytest.fixture
def mail_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv('OP_SMTP_HOST', 'mail.example.test')
    monkeypatch.setenv('OP_SMTP_FROM', 'photos@example.test')
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    smtp_settings.cache_clear()
    account_settings.cache_clear()
    yield
    smtp_settings.cache_clear()
    account_settings.cache_clear()


class _Tx:
    async def __aenter__(self) -> Any:
        return object()

    async def __aexit__(self, *exc: object) -> None:
        return None


def _share(monkeypatch: pytest.MonkeyPatch, *, shared: bool, people: list[int]) -> None:
    async def share_of_album(_s: Any, _project: Any, _album: int) -> Any:
        return types.SimpleNamespace(share_key=11, share_id=SHARE) if shared else None

    async def everyone(share_key: int) -> list[int]:
        assert share_key == 11
        return people

    monkeypatch.setattr(album_shares, 'share_of_album', share_of_album)
    monkeypatch.setattr(directory, 'audience', everyone)
    monkeypatch.setattr(audience, 'project_tx', lambda *_a: _Tx())
    monkeypatch.setattr(audience, 'async_session_factory', lambda: lambda: _Tx())


@pytest.mark.asyncio
async def test_the_audience_is_the_people_the_share_reaches_without_the_person_who_added(
    mail_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _share(monkeypatch, shared=True, people=[4, 5, 6])
    told = await audience.of_album(PROJECT, 3, excluding=5)
    assert told == audience.Audience(SHARE, (4, 6))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('shared', 'people', 'excluding'),
    [(False, [4], None), (True, [], None), (True, [5], 5)],
    ids=['album not shared', 'nobody reached', 'only the adder'],
)
async def test_nobody_is_told_when_the_album_is_not_shared_or_reaches_no_one_else(
    mail_on: None,
    monkeypatch: pytest.MonkeyPatch,
    shared: bool,
    people: list[int],
    excluding: int | None,
) -> None:
    _share(monkeypatch, shared=shared, people=people)
    assert await audience.of_album(PROJECT, 3, excluding=excluding) is None


@pytest.mark.asyncio
async def test_nothing_is_read_while_the_server_has_no_mail_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_SMTP_HOST', raising=False)
    smtp_settings.cache_clear()
    _share(monkeypatch, shared=True, people=[4])

    async def boom(*_a: Any) -> Any:
        raise AssertionError('read the share although no mail can be sent')

    monkeypatch.setattr(album_shares, 'share_of_album', boom)
    assert await audience.of_album(PROJECT, 3) is None


# --- the rows an add writes -----------------------------------------------------------------------------------


@pytest.fixture
def chunk(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The album's chunk: photos 1 and 2 are members already, 3 and 4 are new; ``told`` records the rows."""
    seen: dict[str, Any] = {'told': []}
    ids = {k: uuid.UUID(int=k).hex for k in (1, 2, 3, 4)}

    async def lock(_s: Any, _e: Any) -> None:
        return None

    async def members(_s: Any, _album: int, page: list[int]) -> dict[int, float]:
        return {k: float(k) for k in page if k in (1, 2)}

    async def pin(_s: Any, page: list[int]) -> dict[int, str]:
        return {k: ids[k] for k in page}

    async def tell(_s: Any, share: Any, people: Any, photos: Any) -> None:
        seen['told'].append((share, tuple(people), sorted(photos)))

    monkeypatch.setattr(album_members, 'lock_entities', lock)
    monkeypatch.setattr(album_members.repo, 'member_positions', members)
    monkeypatch.setattr(album_members, 'pin_image_ids', pin)
    monkeypatch.setattr(album_members, 'tell_photos_added', tell)
    seen['ids'] = ids
    return seen


@pytest.mark.asyncio
async def test_an_add_tells_the_audience_of_the_photos_new_to_the_album_only(
    chunk: dict[str, Any],
) -> None:
    told = audience.Audience(SHARE, (7, 8))
    make = album_members.builder_for(9, 'add', [1, 2, 3, 4], 0.0, told)
    build = await make(object(), str(uuid.uuid4()))  # type: ignore[arg-type]
    seen: Any = types.SimpleNamespace(photos={1: 1, 2: 2, 3: 3, 4: 4})
    drafts = build(seen)
    assert chunk['told'] == [(SHARE, (7, 8), sorted([chunk['ids'][3], chunk['ids'][4]]))]
    assert len(drafts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['remove'])
async def test_a_removal_tells_no_one(chunk: dict[str, Any], mode: str) -> None:
    make = album_members.builder_for(9, mode, [1, 2], 0.0, audience.Audience(SHARE, (7,)))  # type: ignore[arg-type]
    await make(object(), str(uuid.uuid4()))  # type: ignore[arg-type]
    assert chunk['told'] == []


@pytest.mark.asyncio
async def test_an_add_to_an_album_nobody_shares_writes_no_digest_row(chunk: dict[str, Any]) -> None:
    make = album_members.builder_for(9, 'add', [3, 4], 0.0)
    await make(object(), str(uuid.uuid4()))  # type: ignore[arg-type]
    assert chunk['told'] == []


# --- who the add is on behalf of ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_upload_by_a_contributor_does_not_tell_that_contributor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def change(_project: Any, _album: str, _mode: str, _request: Any, **kw: Any) -> None:
        calls.append(kw)

    monkeypatch.setattr(album_members, 'change_members', change)
    scope: Any = types.SimpleNamespace(project_id=PROJECT)
    who = uploads.Uploader(9, uuid.uuid4(), 3, None, 42, None)
    await uploads._add_to_album(scope, 'album', [uuid.uuid4().hex], who)
    guest = uploads.Uploader(9, uuid.uuid4(), 3, 5, None, 'Grandma')
    await uploads._add_to_album(scope, 'album', [uuid.uuid4().hex], guest)
    assert calls == [{'added_by': 42}, {'added_by': None}]


@pytest.mark.asyncio
async def test_the_adder_is_kept_for_the_job_a_large_add_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[dict[str, Any]] = []

    async def start_job(_session: Any, _kind: str, _project: Any, **kw: Any) -> Any:
        started.append(kw['params'])
        return types.SimpleNamespace(job=types.SimpleNamespace(id='job'))

    monkeypatch.setattr(album_members, 'start_job', start_job)
    monkeypatch.setattr(album_members, 'async_session_factory', lambda: lambda: _Tx())
    await album_members._start_job(PROJECT, {'album': 'a'}, 1.0, 10, 42)
    assert started == [{'album': 'a', 'base': 1.0, 'max_key': 10, 'added_by': 42}]


# --- the audience page ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_audience_is_read_a_page_at_a_time_and_keeps_those_the_grant_rule_reaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.repos import share_directory

    pages: dict[int, list[Any]] = {
        0: [(1, 'viewer'), (2, None), (3, 'editor')],
        3: [(4, 'contributor')],
    }
    asked: list[int] = []

    async def page(_s: Any, share_key: int, *, after: int, limit: int) -> list[Any]:
        assert (share_key, limit) == (11, 3)
        asked.append(after)
        return pages.get(after, [])

    monkeypatch.setattr(directory, 'AUDIENCE_PAGE', 3)
    monkeypatch.setattr(share_directory, 'grantees_of_share', page)
    monkeypatch.setattr(directory, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(directory, 'deployment_tx', lambda *_a: _Tx())
    assert await directory.audience(11) == [1, 3, 4]
    assert asked == [0, 3]


def test_the_window_of_a_digest_row_is_the_products() -> None:
    now = dt.datetime(2026, 12, 3, 10, 7, tzinfo=dt.UTC)
    assert outbox.digest_due(now) == dt.datetime(2026, 12, 3, 10, 15, tzinfo=dt.UTC)


# --- against the database, as the application role --------------------------------------------------------------


@pytest.fixture
def super_conn(pg: Any):
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_audience_is_every_active_person_the_grants_reach_once(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    """A direct grant, a group's members, a member who left the share, a person who is not active and a person
    who holds both a direct and a group grant: each reached person once, the others not, the owner never."""
    from _accounts_rows import person
    from _sharing_rows import exit_row, grant, group, group_member, library

    lib = library(super_conn, 'digest-audience')
    direct, both, left, plain = (person(super_conn) for _ in range(4))
    disabled_user = person(super_conn, state='disabled')
    team = group(super_conn, lib.owner)
    for member in (both, left, plain, disabled_user):
        group_member(super_conn, team, member)
    grant(super_conn, lib, user=direct)
    grant(super_conn, lib, user=both, role='editor')
    grant(super_conn, lib, group_key=team, role='contributor')
    exit_row(super_conn, lib, left)
    assert sorted(await directory.audience(lib.share)) == sorted([direct, both, plain])
    with bind_user_actor(lib.owner):
        told = await audience.of_album(lib.project, lib.album, excluding=direct)
    assert told is not None
    assert sorted(told.people) == sorted([both, plain])


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_album_nobody_shares_has_no_audience(
    super_conn: Any, bound_async_engine: Any, mail_on: None
) -> None:
    from _sharing_rows import entity, library

    lib = library(super_conn, 'digest-none')
    assert await directory.audience(lib.share) == []
    with bind_user_actor(lib.owner):
        assert await audience.of_album(lib.project, entity(super_conn, lib.project)) is None
