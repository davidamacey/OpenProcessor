"""The people row marks never-share people with the wire's own field and checks the answer (lane c15-kit3)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from pydantic import ValidationError

from scripts.bench import _share_rows_roles as roles, _share_world as sw
from src.schemas.curation.sharing import ShareOptout
from tests.scripts.test_share_eval import stub_front


if TYPE_CHECKING:
    from scripts.bench._share_http import Caller


def people_front(optouts: list[str], *, refuse: bool = False) -> Caller:
    """Library ``faces_a`` holds one person whose photo is Ana's; the optout route is the product's: its body is
    the ``ShareOptout`` model, a body that does not validate is the 422 the product answers."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/faces_a/people'):
            return httpx.Response(200, json={'people': [{'person_id': 'pa'}], 'next_cursor': None})
        if path.endswith('/faces_a/people/pa/photos'):
            return httpx.Response(200, json={'photos': [{'image_id': 'ia'}], 'next_cursor': None})
        if path.endswith('/people/pa/share_optout') and request.method == 'PUT':
            try:
                body = ShareOptout.model_validate_json(request.content)
            except ValidationError:
                return httpx.Response(422, json={'detail': 'validation'})
            if refuse:
                return httpx.Response(409, json={'detail': {'error': 'in_use'}})
            if body.never_share:
                optouts.append('pa')
            return httpx.Response(200, json={'links': []})
        return httpx.Response(
            200, json={'people': [], 'photos': [], 'links': [], 'next_cursor': None}
        )

    return stub_front(handler)


def people_run(front: Caller) -> Any:
    image = {'ia': {'image_id': 'ia', 'identity': 'Ana', 'unshared': False}}
    return SimpleNamespace(
        person=lambda _name: front,
        world=SimpleNamespace(
            lib=lambda role: f'/{role}',
            ids={
                'faces_a_images': image,
                'faces_b_images': {},
                'never_share': ['Ana'],
                'faces_a_share_id': 'share-1',
            },
        ),
    )


def test_a_never_share_person_is_marked_with_the_field_of_the_wire() -> None:
    optouts: list[str] = []
    run = people_run(people_front(optouts))
    roles.mark_never_share(run.person('owner'), '/faces_a', {'ia': 'Ana'}, ['Ana'])
    assert optouts == ['pa']


def test_a_refused_optout_stops_the_row_and_names_the_person_and_the_status() -> None:
    run = people_run(people_front([], refuse=True))
    with pytest.raises(sw.StepError, match=r'never-share of Ana answered 409 in_use'):
        roles.mark_never_share(run.person('owner'), '/faces_a', {'ia': 'Ana'}, ['Ana'])


def test_a_wrong_body_is_a_422_the_row_does_not_ignore(monkeypatch: pytest.MonkeyPatch) -> None:
    optouts: list[str] = []
    front = people_front(optouts)
    real_send = front.send

    def wrong(method: str, path: str, **kw: Any) -> Any:
        if path.endswith('share_optout'):
            kw['json'] = {'optout': True}
        return real_send(method, path, **kw)

    monkeypatch.setattr(front, 'send', wrong)
    with pytest.raises(sw.StepError, match=r'answered 422'):
        roles.mark_never_share(front, '/faces_a', {'ia': 'Ana'}, ['Ana'])
    assert optouts == []


def test_an_identity_with_no_person_is_not_silently_left_shareable() -> None:
    front = people_front([])
    with pytest.raises(sw.StepError, match='no person of Bo'):
        roles.mark_never_share(front, '/faces_a', {'ia': 'Ana'}, ['Bo'])


def test_the_refusal_says_how_the_grouping_looks_for_that_identity() -> None:
    """Told apart: no people at all, a person that mixes identities, an identity spread thin."""
    front = people_front([])
    with pytest.raises(sw.StepError, match=r'1 people listed.*holds 0 of 0'):
        roles.mark_never_share(front, '/faces_a', {'ia': 'Ana'}, ['Bo'])


def test_the_people_row_marks_every_never_share_identity_before_it_judges() -> None:
    optouts: list[str] = []
    res = roles.people(people_run(people_front(optouts)))
    assert optouts == ['pa']
    assert res.checks  # the row went on to judge


def test_the_wire_names_the_field_never_share() -> None:
    assert json.loads(ShareOptout(never_share=True).model_dump_json()) == {'never_share': True}


def test_an_unreadable_partner_timeline_stops_the_row_instead_of_reading_as_empty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={'detail': {'error': 'share_not_found'}})

    with pytest.raises(
        sw.StepError, match=r'partner cannot read library of .* 404 share_not_found'
    ):
        roles.read_partner(stub_front(handler), '/curation/shared/partners/p1')


def test_a_readable_partner_timeline_comes_with_the_library_card() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/photos'):
            return httpx.Response(200, json={'photos': [{'image_id': 'i1'}], 'next_cursor': None})
        return httpx.Response(200, json={'n_photos': 229, 'details': 'keep'})

    rows, card = roles.read_partner(stub_front(handler), '/curation/shared/partners/p1')
    assert [r['image_id'] for r in rows] == ['i1']
    assert card == {'n_photos': 229, 'details': 'keep', 'allow_download': None}


def hyphenated_front(optouts: list[str]) -> Caller:
    """A library whose one person is hidden (listed only with ``include_hidden=true``) and whose person photo list serves
    a photo id hyphenated, the form of a person id, while the kit's truth holds 32 hex digits."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/faces_a/people'):
            shown = request.url.params.get('include_hidden') == 'true'
            return httpx.Response(
                200, json={'people': [{'person_id': 'pa'}] if shown else [], 'next_cursor': None}
            )
        if path.endswith('/faces_a/people/pa/photos'):
            return httpx.Response(
                200,
                json={
                    'photos': [{'image_id': 'AEE06E2F-ECEE-2202-1C09-8F83237EBC7C'}],
                    'next_cursor': None,
                },
            )
        if path.endswith('/people/pa/share_optout') and request.method == 'PUT':
            optouts.append('pa')
            return httpx.Response(200, json={'links': []})
        return httpx.Response(404, json={})

    return stub_front(handler)


def test_a_hidden_person_and_a_hyphenated_photo_id_still_find_the_person() -> None:
    optouts: list[str] = []
    truth = {'aee06e2fecee22021c098f83237ebc7c': 'Ana'}
    roles.mark_never_share(hyphenated_front(optouts), '/faces_a', truth, ['Ana'])
    assert optouts == ['pa']


def test_the_refusal_counts_how_many_identities_have_a_person() -> None:
    with pytest.raises(sw.StepError, match=r'for 2 planted identities of which 1 appear'):
        roles.mark_never_share(people_front([]), '/faces_a', {'ia': 'Ana', 'ib': 'Bo'}, ['Bo'])


def product_people_front(optouts: list[str], *, photos_status: int = 200) -> Caller:
    """Routes as the product answers them: ``/timeline/photos`` needs a ``bucket`` (422 without one) and has no
    person filter; a person's photos are ``GET {L}/people/{person_id}/photos``."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/faces_a/people'):
            return httpx.Response(200, json={'people': [{'person_id': 'pa'}], 'next_cursor': None})
        if path.endswith('/faces_a/timeline/photos') and 'bucket' not in request.url.params:
            return httpx.Response(
                422, json={'detail': [{'type': 'missing', 'loc': ['query', 'bucket']}]}
            )
        if path.endswith('/faces_a/people/pa/photos'):
            if photos_status != 200:
                return httpx.Response(photos_status, json={'detail': {'error': 'faces_off'}})
            return httpx.Response(200, json={'photos': [{'image_id': 'ia'}], 'next_cursor': None})
        if path.endswith('/people/pa/share_optout') and request.method == 'PUT':
            optouts.append('pa')
            return httpx.Response(200, json={'links': []})
        return httpx.Response(404, json={})

    return stub_front(handler)


def test_the_votes_of_a_person_come_from_the_person_photo_list_of_the_product() -> None:
    optouts: list[str] = []
    roles.mark_never_share(product_people_front(optouts), '/faces_a', {'ia': 'Ana'}, ['Ana'])
    assert optouts == ['pa']


def test_an_unreadable_person_photo_list_stops_the_row_instead_of_reading_as_no_photo() -> None:
    with pytest.raises(
        sw.StepError, match=r'photos of person pa in /faces_a answered 403 faces_off'
    ):
        roles.person_votes(
            product_people_front([], photos_status=403), '/faces_a', 'pa', {'ia': 'Ana'}
        )
