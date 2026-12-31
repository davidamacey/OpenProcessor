"""Uploads into a shared album (chapter 15 INTERFACE section 8, lane L-GU).

The first group is offline: the service's decisions with its statements replaced by recorders (what the target
answers, the order of reserve, ingest and settle in a commit, the sender's two-valued answer). The second group
(``-m db``) runs the statements against PostgreSQL: what a reservation holds of a link, who added what, which
photos pass the share rule, and the owner's removal of a link's uploads. The places of a whole commit, a dead
server and two commits at once are in ``test_share_upload_reservations.py``.
"""

from __future__ import annotations

import datetime as dt
import types
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from _share_world import Shared, make_share
from _sharing_rows import link

from src.core.exceptions import RequestRejectedError
from src.db.repos import share_uploads as repo
from src.db.session import async_session_factory, project_tx
from src.domain.share_words import SHARE_UPLOAD_REFUSED_WORDS, link_uploads_sentence
from src.routers.internal import ingest as ingest_router
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.services.accounts import AccountRefusalError
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.sharing import guard, uploads
from src.services.sharing.email import outbox
from src.services.sharing.guard import LinkAlbum
from tests._server_settings_fake import mail_enabled


PROJECT = uuid.uuid4()
KEY = 77
SHA = 'a' * 64


def _scope(*, kind: str = 'link', allow_upload: bool = True) -> Any:
    source = LinkAlbum(5, 9) if kind == 'link' else guard.AlbumSource(9, 3)
    return types.SimpleNamespace(
        principal_kind=kind, allow_upload=allow_upload, source=source, project_id=PROJECT
    )


def _photo(index: int, size: int = 100) -> UploadedPhoto:
    return UploadedPhoto(
        index=index,
        key=f'landing/{KEY}/{SHA}.u.{index}',
        identifier=f'IMG_{index}.jpg',
        extension='.jpg',
        size=size,
        imohash='b' * 32,
        sha256=SHA,
    )


def _body(*sizes: int) -> UploadedRequest:
    return UploadedRequest(project_key=KEY, photos=[_photo(i, s) for i, s in enumerate(sizes)])


def _result(*statuses: str) -> BatchIngestResult:
    results = [
        IngestResult(
            status=s, image_id=str(uuid.uuid4()), image_path='/stored/x.jpg', imohash='c' * 32
        )
        for s in statuses
    ]
    return BatchIngestResult(status='success', summary=IngestSummary(), results=results)


@asynccontextmanager
async def _read(_scope: Any):
    yield object()


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The statements and the other services are recorders; ``seen`` lists what a call did, in order."""
    state: dict[str, Any] = {
        'seen': [],
        'counts': repo.Counters(200, 2_000, 10, 500),
        'quota': None,
        'reserve': True,
    }

    async def counters(*_a: Any) -> repo.Counters:
        return state['counts']

    async def bytes_left(_project: Any) -> int | None:
        return state['quota']

    async def owner(_scope: Any) -> int:
        return 4

    async def reserve(_scope: Any, link_key: int, files: int, nbytes: int) -> int:
        state['seen'].append(('reserve', files, nbytes))
        if not state['reserve']:
            raise uploads._limit()
        return 31

    async def settle(
        _scope: Any, link_key: int, reservation_key: int, *, files: int, nbytes: int
    ) -> None:
        state['seen'].append(('settle', files, nbytes))

    async def record(*_a: Any) -> None:
        state['seen'].append(('record',))

    monkeypatch.setattr(uploads.views, 'share_read', _read)
    monkeypatch.setattr(uploads.repo, 'counters', counters)
    monkeypatch.setattr(uploads.quota, 'project_bytes_left', bytes_left)
    monkeypatch.setattr(uploads, 'current_project_key', lambda: KEY)
    monkeypatch.setattr(uploads, '_owner', owner)
    monkeypatch.setattr(uploads, '_reserve', reserve)
    monkeypatch.setattr(uploads, '_settle', settle)
    monkeypatch.setattr(uploads, '_record', record)
    return state


# --- the target ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_target_answers_the_smaller_of_the_links_bytes_and_the_owners_quota(
    offline: dict[str, Any],
) -> None:
    answer = await uploads.target(_scope(), declared_bytes=100)
    assert (answer.project_key, answer.files_left, answer.bytes_left) == (KEY, 190, 1_500)
    offline['quota'] = 900
    assert (await uploads.target(_scope(), declared_bytes=100)).bytes_left == 900
    offline['quota'] = 10_000
    assert (await uploads.target(_scope(), declared_bytes=100)).bytes_left == 1_500


@pytest.mark.asyncio
async def test_a_contributor_has_no_link_limit_only_the_owners_quota(
    offline: dict[str, Any],
) -> None:
    answer = await uploads.target(_scope(kind='user'), declared_bytes=None)
    assert (answer.files_left, answer.bytes_left) == (None, None)
    offline['quota'] = 300
    assert (await uploads.target(_scope(kind='user'), declared_bytes=200)).bytes_left == 300


@pytest.mark.asyncio
async def test_a_body_past_the_links_bytes_or_a_link_with_no_file_left_is_a_413_share_upload_limit(
    offline: dict[str, Any],
) -> None:
    with pytest.raises(RequestRejectedError) as over:
        await uploads.target(_scope(), declared_bytes=1_501)
    assert over.value.status_code == 413
    assert over.value.detail['error'] == 'share_upload_limit'
    offline['counts'] = repo.Counters(10, 2_000, 10, 0)
    with pytest.raises(RequestRejectedError) as full:
        await uploads.target(_scope(), declared_bytes=1)
    assert full.value.detail['error'] == 'share_upload_limit'


@pytest.mark.asyncio
async def test_a_body_past_the_owners_quota_is_a_413_quota_exceeded(
    offline: dict[str, Any],
) -> None:
    offline['quota'] = 50
    with pytest.raises(AccountRefusalError) as caught:
        await uploads.target(_scope(), declared_bytes=51)
    assert (caught.value.status, caught.value.code) == (413, 'quota_exceeded')


@pytest.mark.asyncio
async def test_a_link_that_takes_no_uploads_is_the_one_404(offline: dict[str, Any]) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await uploads.target(_scope(allow_upload=False), declared_bytes=1)
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'share_not_found'


# --- the commit ---------------------------------------------------------------------------------------


def _who() -> uploads.Uploader:
    return uploads.Uploader(9, uuid.uuid4(), 3, 5, None, 'Grandma')


@pytest.mark.asyncio
async def test_a_body_that_names_another_library_is_the_one_404_and_nothing_is_counted(
    offline: dict[str, Any],
) -> None:
    body = UploadedRequest(
        project_key=KEY + 1,
        photos=[_photo(0).model_copy(update={'key': f'landing/{KEY + 1}/{SHA}.u.0'})],
    )
    with pytest.raises(RequestRejectedError) as caught:
        await uploads.commit(_scope(), _who(), body, registry=None)
    assert caught.value.status_code == 404
    assert offline['seen'] == []


@pytest.mark.asyncio
async def test_a_commit_past_the_links_limits_is_refused_before_anything_is_kept(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('the photos were kept')

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    offline['reserve'] = False
    with pytest.raises(RequestRejectedError) as caught:
        await uploads.commit(_scope(), _who(), _body(100, 200), registry=None)
    assert caught.value.detail['error'] == 'share_upload_limit'
    assert offline['seen'] == [('reserve', 2, 300)]


@pytest.mark.asyncio
async def test_only_what_was_stored_is_counted_and_the_answer_is_accepted_or_refused(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(*_a: Any, **_k: Any) -> BatchIngestResult:
        return _result('success', 'duplicate', 'failed')

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    body = _body(100, 200, 300)
    accepted = await uploads.commit(_scope(), _who(), body, registry=None)
    assert offline['seen'] == [('reserve', 3, 600), ('settle', 2, 300), ('record',)]
    assert accepted == [True, True, False]
    answer = ingest_router.share_upload_answer(body, accepted)
    assert [r.status for r in answer.results] == ['success', 'success', 'failed']
    assert answer.results[2].error == SHARE_UPLOAD_REFUSED_WORDS
    assert (answer.summary.successful, answer.summary.duplicates, answer.summary.failed) == (
        2,
        0,
        1,
    )
    assert answer.status == 'partial'
    for result in answer.results:
        assert (result.image_id, result.imohash) == ('', '')
        assert (
            result.image_path == result.source_identifier
        )  # the client's own name, never a stored path


@pytest.mark.asyncio
async def test_a_service_factory_of_the_caller_reaches_the_ingest(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def ingest(*_a: Any, **kw: Any) -> BatchIngestResult:
        seen.append(kw.get('service_factory'))
        return _result('success')

    async def factory() -> Any:
        return object()

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    await uploads.commit(_scope(), _who(), _body(100), registry=None, service_factory=factory)
    assert seen == [factory]


@pytest.mark.asyncio
async def test_an_upload_that_fails_counts_nothing_and_holds_no_place(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError('the engine is not ready')

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    with pytest.raises(RuntimeError):
        await uploads.commit(_scope(), _who(), _body(100, 200), registry=None)
    assert offline['seen'] == [('reserve', 2, 300), ('settle', 0, 0)]


@pytest.mark.asyncio
async def test_photos_that_were_kept_stay_counted_when_the_album_write_fails(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(*_a: Any, **_k: Any) -> BatchIngestResult:
        return _result('success', 'success')

    async def record(*_a: Any, **_k: Any) -> None:
        raise RuntimeError('the album could not be written')

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    monkeypatch.setattr(uploads, '_record', record)
    with pytest.raises(RuntimeError):
        await uploads.commit(_scope(), _who(), _body(100, 200), registry=None)
    assert offline['seen'] == [('reserve', 2, 300), ('settle', 2, 300)]


@pytest.mark.asyncio
async def test_a_contributor_counts_nothing_against_a_link(
    offline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(*_a: Any, **_k: Any) -> BatchIngestResult:
        return _result('success')

    monkeypatch.setattr(uploads, 'ingest_uploaded', ingest)
    who = uploads.Uploader(9, uuid.uuid4(), 3, None, 12, None)
    await uploads.commit(_scope(kind='user'), who, _body(100), registry=None)
    assert offline['seen'] == [('record',)]


def test_the_owners_line_names_how_many_photos_guests_added() -> None:
    assert link_uploads_sentence(0) == 'No photos were added through this link.'
    assert link_uploads_sentence(1) == '1 photo was added through this link.'
    assert link_uploads_sentence(12) == '12 photos were added through this link.'


# --- database tier (pending wave run) ---------------------------------------------------------------------

db = pytest.mark.db


def _album_link(s: Shared, *, max_files: int = 5, max_bytes: int = 1_000) -> int:
    key = link(s.conn, s.lib, target='album')
    s.sql(
        'UPDATE share_links SET allow_upload = true, upload_max_files = %s, upload_max_bytes = %s '
        'WHERE link_key = %s',
        max_files,
        max_bytes,
        key,
    )
    return key


async def _reserve(s: Shared, key: int, files: int, nbytes: int) -> int | None:
    async with async_session_factory()() as session, project_tx(session, s.lib.project):
        return await repo.reserve(session, s.lib.project, key, files, nbytes)


async def _counters(s: Shared, key: int) -> repo.Counters | None:
    async with async_session_factory()() as session, project_tx(session, s.lib.project):
        return await repo.counters(session, s.lib.project, key)


def _counts(s: Shared, key: int) -> tuple[int, int]:
    return tuple(
        s.conn.execute(
            'SELECT uploaded_files, uploaded_bytes FROM share_links WHERE link_key = %s', (key,)
        ).fetchone()
    )


@db
@pytest.mark.asyncio
async def test_a_reservation_takes_what_the_link_has_left_and_a_revoked_link_gives_none(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    s = make_share(world, super_conn)
    key = _album_link(s, max_bytes=500)
    from src.db.session import bind_user_actor

    with bind_user_actor(s.lib.owner):
        assert await _reserve(s, key, 1, 501) is None
        assert await _reserve(s, key, 1, 500) is not None
        assert await _reserve(s, key, 1, 1) is None
        assert await _counters(s, key) == repo.Counters(5, 500, 1, 500)
        s.sql('DELETE FROM share_upload_reservations WHERE link_key = %s', key)
        s.sql('UPDATE share_links SET revoked_at = now() WHERE link_key = %s', key)
        assert await _reserve(s, key, 1, 1) is None
    assert _counts(s, key) == (0, 0)


@db
@pytest.mark.asyncio
async def test_settle_counts_what_was_stored_and_removes_its_own_reservation_only(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    s = make_share(world, super_conn)
    key = _album_link(s)
    from src.db.session import bind_user_actor

    with bind_user_actor(s.lib.owner):
        first = await _reserve(s, key, 3, 300)
        second = await _reserve(s, key, 1, 100)
        assert first is not None
        assert second is not None
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            await repo.settle(session, s.lib.project, key, first, 2, 200)
        assert _counts(s, key) == (2, 200)
        assert await _counters(s, key) == repo.Counters(5, 1_000, 3, 300)
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            await repo.settle(session, s.lib.project, key, second, 0, 0)
        assert await _counters(s, key) == repo.Counters(5, 1_000, 2, 200)


@db
@pytest.mark.asyncio
async def test_a_guests_photos_are_recorded_with_the_name_and_listed_by_name_and_by_key(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    s = make_share(world, super_conn)
    key = _album_link(s)
    from src.db.session import bind_user_actor

    with bind_user_actor(s.lib.owner):
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            await repo.add_contributions(
                session, s.lib.project, s.lib.share, [s.key(0), s.key(1)],
                contributor=None, link_key=key, guest_name='Grandma',
            )  # fmt: skip
            await repo.add_contributions(
                session, s.lib.project, s.lib.share, [s.key(1), s.key(2)],
                contributor=s.alice, link_key=None, guest_name=None,
            )  # fmt: skip
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            guests = await repo.guests_of_link(session, s.lib.project, key, 10)
            first = await repo.photo_keys_of_link(session, s.lib.project, key, 0, 1)
            second = await repo.photo_keys_of_link(session, s.lib.project, key, first[-1], 5)
    assert [(g.guest_name, g.n_photos) for g in guests] == [('Grandma', 2)]
    assert first + second == sorted([s.key(0), s.key(1)]), 'a photo keeps its first sender'


@db
@pytest.mark.asyncio
async def test_a_hidden_trashed_or_unknown_photo_does_not_pass_the_share_rule(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    from src.db.session import bind_user_actor
    from src.services.library.memories.eligibility import shared_eligibility

    s = make_share(world, super_conn)
    s.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', s.key(1))
    with bind_user_actor(s.lib.owner):
        async with async_session_factory()() as session:
            rule = await shared_eligibility(session, s.lib.project)
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            passed = await repo.passing(
                session,
                s.lib.project,
                [s.key(0), s.key(1), 10**12],
                rule.where_shared,
                rule.params,
            )
    assert passed == {s.key(0)}


@db
@pytest.mark.asyncio
async def test_removing_a_links_uploads_moves_exactly_those_photos_to_the_trash(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    from src.db.session import bind_user_actor

    s = make_share(world, super_conn)
    key = _album_link(s)
    with bind_user_actor(s.lib.owner):
        async with async_session_factory()() as session, project_tx(session, s.lib.project):
            await repo.add_contributions(
                session, s.lib.project, s.lib.share, [s.key(0), s.key(1)],
                contributor=None, link_key=key, guest_name='Grandma',
            )  # fmt: skip
            await repo.add_contributions(
                session, s.lib.project, s.lib.share, [s.key(2)],
                contributor=s.alice, link_key=None, guest_name=None,
            )  # fmt: skip
        listed = await uploads.link_uploads(s.lib.project, str(_link_id(s, key)))
        done = await uploads.remove_link_uploads(s.lib.project, str(_link_id(s, key)))
    assert (listed.guests[0].guest_name, listed.guests[0].n_photos) == ('Grandma', 2)
    assert listed.sentence == '2 photos were added through this link.'
    assert done.n_photos == 2
    assert done.op_id is not None
    trashed = super_conn.execute(
        'SELECT photo_key FROM photo_state WHERE project_id = %s AND trashed_at IS NOT NULL',
        (s.lib.project,),
    ).fetchall()
    assert sorted(r[0] for r in trashed) == sorted([s.key(0), s.key(1)])


@db
@pytest.mark.asyncio
async def test_a_link_of_another_library_is_a_404_for_the_owners_list_and_removal(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    from src.db.session import bind_user_actor

    s = make_share(world, super_conn)
    with bind_user_actor(s.lib.owner):
        for call in (uploads.link_uploads, uploads.remove_link_uploads):
            with pytest.raises(RequestRejectedError) as caught:
                await call(s.lib.project, str(uuid.uuid4()))
            assert caught.value.status_code == 404


def _link_id(s: Shared, key: int) -> uuid.UUID:
    return s.conn.execute('SELECT link_id FROM share_links WHERE link_key = %s', (key,)).fetchone()[
        0
    ]


# --- the owner's digest ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_owner_is_told_of_the_photos_of_one_upload_through_the_one_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One email for each album per window: the row waits for the window's end, not for the next minute, and it
    names its photos (the tick counts the digest from them: a row that names none is a digest of 0 photos)."""
    told: list[tuple[Any, ...]] = []

    async def tell(_session: Any, share: Any, people: Any, photos: Any) -> None:
        told.append((share, list(people), list(photos)))

    monkeypatch.setattr(uploads, 'tell_photos_added', tell)
    who = _who()
    photos = [uuid.uuid4().hex for _ in range(3)]
    await uploads._tell_owner(object(), who, 4, photos)
    assert told == [(who.share_id, [4], photos)]


@pytest.mark.asyncio
async def test_the_photos_of_one_upload_are_due_together_at_the_end_of_the_digest_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.repos import notifications

    rows: list[Any] = []

    async def many(_session: Any, batch: Any) -> None:
        rows.extend(batch)

    monkeypatch.setattr(notifications, 'insert_outbox_many', many)
    monkeypatch.setattr(outbox, 'email_enabled', mail_enabled)
    before = dt.datetime.now(dt.UTC)
    photos = [uuid.uuid4().hex for _ in range(3)]
    await uploads._tell_owner(object(), _who(), 4, photos)
    after = dt.datetime.now(dt.UTC)
    (row,) = rows
    assert row.user_key == 4
    assert sorted(row.payload['photo_ids']) == sorted(str(uuid.UUID(p)) for p in photos)
    assert row.send_after in {outbox.digest_due(before), outbox.digest_due(after)}
    assert row.send_after > before
