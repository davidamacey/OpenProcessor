"""The erase row's stale-zip probe picks a photo the ``keep`` link serves: the shared album's, never the photos link's."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from scripts.bench._share_http import Caller
from scripts.bench._share_planted import Item, Manifest
from scripts.bench._share_rows_privacy import stale_zip_variants, zip_probe_target, zip_rule_target
from scripts.bench._share_world import StepError


def _manifest(items: list[Item], link: list[str]) -> Manifest:
    m = Manifest(seed=0)
    m.items = items
    m.album = link
    return m


def test_the_target_is_a_photo_of_the_album_the_keep_link_serves() -> None:
    """The keep link shares the album; a live world's photos link (another link) held no plain photo at all."""
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('h1.jpg', 's', 'hidden', image_id='i-h1'),
        Item('p1.jpg', 's', 'plain', image_id='i-p1'),
    ]
    target = zip_probe_target(_manifest(items, ['h1.jpg', 'g1.jpg']), erased=set())
    assert target.file == 'g1.jpg'
    assert (
        zip_probe_target(_manifest(items, ['h1.jpg', 'p1.jpg', 'g1.jpg']), erased=set()).file
        == 'p1.jpg'
    )


def test_the_target_is_never_a_photo_the_link_keeps_out_or_one_just_erased() -> None:
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('g2.jpg', 's', 'geo', image_id='i-g2'),
        Item('t1.jpg', 's', 'trashed', image_id='i-t1'),
    ]
    target = zip_probe_target(_manifest(items, ['t1.jpg', 'g1.jpg', 'g2.jpg']), erased={'i-g1'})
    assert target.file == 'g2.jpg'


def test_no_served_link_photo_stops_the_row_with_a_reason() -> None:
    items = [Item('t1.jpg', 's', 'trashed', image_id='i-t1')]
    with pytest.raises(StepError, match='no photo the keep link serves'):
        zip_probe_target(_manifest(items, ['t1.jpg']), erased=set())


def test_the_rule_probe_takes_another_photo_the_keep_link_serves() -> None:
    """The album holds geo photos only (the plain ones sit past it): the second probe reads the album too."""
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1'),
        Item('h1.jpg', 's', 'hidden', image_id='i-h1'),
        Item('g2.jpg', 's', 'geo', image_id='i-g2'),
    ]
    m = _manifest(items, ['g1.jpg', 'h1.jpg', 'g2.jpg'])
    target = zip_probe_target(m, erased=set())
    assert zip_rule_target(m, set(), target).file == 'g2.jpg'


def test_the_rule_probe_without_a_second_served_photo_stops_the_row_with_a_reason() -> None:
    items = [Item('g1.jpg', 's', 'geo', image_id='i-g1')]
    m = _manifest(items, ['g1.jpg'])
    with pytest.raises(StepError, match='second photo the keep link serves'):
        zip_rule_target(m, set(), zip_probe_target(m, erased=set()))


def _zip_run(handler: Any) -> Any:
    items = [
        Item('g1.jpg', 's', 'geo', image_id='i-g1', taken='2020:01:02 10:00:00'),
        Item('g2.jpg', 's', 'geo', image_id='i-g2', taken='2021:03:04 10:00:00'),
    ]
    front = Caller(
        'front', 'https://front.test', 'https://front.test', transport=httpx.MockTransport(handler)
    )
    return SimpleNamespace(
        manifest=_manifest(items, ['g1.jpg', 'g2.jpg']),
        person=lambda _n: front,
        visitor=lambda _c: front,
        world=SimpleNamespace(
            lib=lambda _r='main': '/lib',
            links={c: {'link_id': f'l-{c}'} for c in ('keep', 'coarse', 'drop')},
        ),
    )


def test_a_zip_the_product_would_not_start_fails_the_probe_with_the_start_answer() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(f'{request.method} {request.url.path}')
        if request.method == 'POST' and request.url.path.endswith('/zip'):
            return httpx.Response(429, json={'detail': {'error': 'share_zip_limit'}})
        return httpx.Response(200, json={})

    checks = stale_zip_variants(_zip_run(handler), erased=set())
    assert [(c.name, c.ok, c.measured) for c in checks] == [
        ('zip_after_hide', False, {'zip_start': (429, 'share_zip_limit')}),
        ('zip_after_rule', False, {'zip_start': (429, 'share_zip_limit')}),
    ]
    assert not [a for a in asked if '/zip/' in a]


def test_a_stale_zip_made_on_its_own_link_is_judged_by_its_status() -> None:
    hidden: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == 'POST' and path.endswith('/zip'):
            return httpx.Response(202, json={'id': 'z1'})
        if path.endswith('/file'):
            return httpx.Response(200, content=b'PK')
        if '/zip/z1' in path:
            return httpx.Response(410 if hidden else 200, json={'state': 'completed'})
        if path.endswith('/photos/annotations') and request.method == 'POST':
            hidden.append(True)
        return httpx.Response(200, json={})

    checks = stale_zip_variants(_zip_run(handler), erased=set())
    assert [c.name for c in checks] == ['zip_after_hide', 'zip_after_rule']
    assert checks[0].measured == 410
    assert checks[0].ok
