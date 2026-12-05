"""The roles rows read every page of every list they judge, and wait on the photos they sent (lane c15-kit3)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _share_rows_roles as roles
from scripts.bench._share_http import Answer
from tests.scripts.test_share_eval import stub_front


if TYPE_CHECKING:
    import pytest

    from scripts.bench._share_http import Caller

PAGE = 200  # the page size the kit asks for


def cursor_front(rows: list[dict[str, Any]], key: str, seen: list[str] | None = None) -> Caller:
    """A list route that serves ``rows`` PAGE at a time by cursor, as every list of the product does."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        start = int(request.url.params.get('cursor') or 0)
        stop = start + min(int(request.url.params.get('limit') or PAGE), PAGE)
        return httpx.Response(
            200,
            json={key: rows[start:stop], 'next_cursor': str(stop) if stop < len(rows) else None},
        )

    return stub_front(handler)


def photos(n: int) -> list[dict[str, Any]]:
    return [{'image_id': f'img-{i:04d}'} for i in range(n)]


def test_the_album_ids_of_a_share_hold_every_page() -> None:
    front = cursor_front(photos(304), 'photos')
    assert len(roles.album_ids(front, 'share-1')) == 304


def test_the_image_ids_of_a_link_hold_every_page() -> None:
    front = cursor_front(photos(304), 'photos')
    assert len(roles.link_image_ids(front, {'link_id': 'link-1'})) == 304


def test_the_trash_the_upload_row_reads_holds_every_page() -> None:
    owner = cursor_front(photos(304), 'photos')
    delete = httpx.Response(200, json={'job_id': None, 'n_photos': 4})
    uploaded = {'img-0300', 'img-0301', 'img-0302', 'img-0303'}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'DELETE':
            return delete
        return owner.transport.handle_request(request)  # type: ignore[union-attr]

    caller = stub_front(handler)
    run = SimpleNamespace(person=lambda _name: caller, world=SimpleNamespace(lib=lambda: '/lib'))
    (check,) = roles.remove_link_uploads(run, {'link_id': 'link-1'}, uploaded)  # type: ignore[arg-type]
    assert check.ok, check.measured


def test_the_photos_of_a_person_are_read_to_the_last_page() -> None:
    truth = {
        f'img-{i:04d}': 'Bo' for i in range(PAGE, 304)
    }  # the first page holds photos no identity is known for
    front = cursor_front(photos(304), 'photos')
    assert roles.identity_of_person(front, '/lib', 'p1', truth) == 'Bo'


def test_the_people_of_a_library_are_read_to_the_last_page() -> None:
    cards = [{'person_id': f'p{i}'} for i in range(304)]
    assert len(roles.people_cards(cursor_front(cards, 'people'), '/lib')) == 304


def served_after(first_call: int, ids: list[str], others: int = 304) -> Caller:
    """A link whose list holds ``others`` photos at once and ``ids`` (on the last page) from call ``first_call`` on."""
    calls = {'n': 0}
    base = photos(others)

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.params.get('cursor'):
            calls['n'] += 1
        rows = base + ([{'image_id': i} for i in ids] if calls['n'] >= first_call else [])
        start = int(request.url.params.get('cursor') or 0)
        stop = start + PAGE
        return httpx.Response(
            200,
            json={
                'photos': rows[start:stop],
                'next_cursor': str(stop) if stop < len(rows) else None,
            },
        )

    return stub_front(handler)


def test_the_wait_is_for_photos_the_share_did_not_serve_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roles.time, 'sleep', lambda _s: None)
    guest = served_after(3, ['new-1', 'new-2'])  # 304 photos stand there before the upload
    before = {p['image_id'] for p in photos(304)}
    added = roles.wait_added(roles.link_reader(guest, {'link_id': 'l'}), before, 2, 60.0)
    assert added == {'new-1', 'new-2'}


def test_the_wait_ends_at_its_bound_with_the_photos_that_came(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roles.time, 'sleep', lambda _s: None)
    guest = served_after(10**6, ['new-1'])
    before = {p['image_id'] for p in photos(304)}
    assert roles.wait_added(roles.link_reader(guest, {'link_id': 'l'}), before, 1, 0.05) == set()


def test_an_upload_answer_of_a_guest_counts_taken_photos_without_any_id() -> None:
    """The answer of a link upload holds a status for each file and no photo id (a sender cannot tell a new photo
    from a known one)."""
    a = httpx.Response(
        200,
        content=json.dumps({'results': [{'status': 'success'}, {'status': 'success'}, {'status': 'failed'}]}).encode(),
    )  # fmt: skip
    assert roles.accepted_count(Answer(a.status_code, a.headers, a.content)) == 2


def test_a_copy_poll_that_is_refused_ends_at_once_and_says_what_answered() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={'detail': {'error': 'share_not_found'}})

    got = roles.wait_copy(stub_front(handler), 'share-1', 'job-1', 600.0)
    assert got == {'status': 'answered 404 share_not_found', 'message': None, 'result': None}


def test_a_finished_copy_carries_its_result() -> None:
    result = {'added': 1, 'not_added': 0, 'left_out_by_rules': 1, 'cancelled': False}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'status': 'completed', 'message': 'm', 'result': result})

    got = roles.wait_copy(stub_front(handler), 'share-1', 'job-1', 600.0)
    assert got['result'] == result
