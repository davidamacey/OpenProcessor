"""The planted person photos are covered by their rule because the owner confirmed each face (lane c15-kit3).

A planted photo whose only face is hidden (behind a microphone, hands) is not recognised by the model, so the rule
of its person cannot reach it until the owner says the face is that person's.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _share_planted as planted,
    _share_rows_privacy as privacy,
    _share_world as sw,
)
from scripts.bench._share_http import Caller
from scripts.bench._share_run import Run
from tests._fake_args import fake_as
from tests.scripts._share_fakes import FakeFront
from tests.scripts.test_share_eval import ORIGIN, sources, stub_front


if TYPE_CHECKING:
    from pathlib import Path

KINDS = ('person_block', 'person_hide')


def applied(tmp_path: Path) -> tuple[FakeFront, sw.World, planted.Manifest]:
    m = planted.plan_main(sources(), 0)
    for n, i in enumerate(m.items):
        i.image_id = f'img-{n:04d}'
    fake = FakeFront()
    fake.images = {str(i.image_id): i.file for i in m.items}
    world = sw.World(projects={'main': 'ek15-main'})
    owner = Caller('front', 'https://front.test', ORIGIN, transport=fake.transport())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sw.time, 'sleep', lambda s: None)
        sw.apply_planted(owner, world, m)
    return fake, world, m


def test_every_planted_face_is_confirmed_to_its_person(tmp_path: Path) -> None:
    fake, _, m = applied(tmp_path)
    for kind in KINDS:
        want = sorted(f'f-{i.image_id}' for i in m.of_kind(kind))
        assert sorted(fake.confirmed[f'p-{kind}']) == want
        assert len(want) >= 2


def test_the_faces_are_confirmed_before_the_rule_is_made(tmp_path: Path) -> None:
    fake, _, _ = applied(tmp_path)
    paths = [p for _, p in fake.calls]
    first_rule = next(i for i, p in enumerate(paths) if p.endswith('/exclusions'))
    confirms = [i for i, p in enumerate(paths) if p.endswith('/faces/confirm')]
    assert len(confirms) == len(KINDS)
    assert max(confirms) < first_rule


def test_the_world_records_what_was_confirmed_for_the_row(tmp_path: Path) -> None:
    _, world, m = applied(tmp_path)
    for kind in KINDS:
        got = world.ids['confirmed_faces'][kind]
        assert got == {
            'person_id': f'p-{kind}',
            'photos': len(m.of_kind(kind)),
            'faces': len(m.of_kind(kind)),
        }


def photo_front(faces: list[dict[str, Any]]) -> Caller:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'POST':
            n = len(json.loads(request.content)['face_ids'])
            return httpx.Response(200, json={'n_faces': n, 'n_skipped': 0, 'n_photos': n})
        return httpx.Response(200, json={'faces': faces})

    return stub_front(handler)


def one(kind: str = 'person_block') -> planted.Manifest:
    items = [
        planted.Item(file=f'{kind}-{n}.jpg', source='s', kind=kind, image_id=f'i{n}')
        for n in range(2)
    ]
    return planted.Manifest(seed=1, items=items)


def test_a_planted_photo_with_no_detected_face_stops_prepare_with_its_name() -> None:
    with pytest.raises(SystemExit):
        sw.confirm_planted_faces(photo_front([]), '/lib', one(), 'person_block', 'p1')


def test_the_largest_face_of_a_photo_is_the_planted_one() -> None:
    small = {'face_id': 'small', 'box': [0.0, 0.0, 0.1, 0.1], 'person_id': 'p1'}
    big = {'face_id': 'big', 'box': [0.2, 0.2, 0.8, 0.8], 'person_id': 'p1'}
    assert sw.planted_face_ids(photo_front([small, big]), '/lib', one(), 'person_block') == [
        'big',
        'big',
    ]


def test_a_face_that_stays_with_another_person_after_the_confirm_stops_prepare() -> None:
    other = {'face_id': 'f', 'box': [0.0, 0.0, 0.5, 0.5], 'person_id': 'someone-else'}
    with pytest.raises(SystemExit):
        sw.confirm_planted_faces(photo_front([other]), '/lib', one(), 'person_block', 'p1')


def row_run(ids: dict[str, object], m: planted.Manifest) -> Run:
    return fake_as(Run, SimpleNamespace(world=SimpleNamespace(ids=ids), manifest=m))


def recorded(m: planted.Manifest, **change: int) -> dict[str, object]:
    got = {
        k: {'person_id': 'p', 'photos': len(m.of_kind(k)), 'faces': len(m.of_kind(k))}
        for k in KINDS
    }
    for k, n in change.items():
        got[k]['faces'] = n
    return {'confirmed_faces': got}


def full_manifest() -> planted.Manifest:
    items = [
        planted.Item(file=f'{k}-{n}.jpg', source='s', kind=k, image_id=f'{k}{n}')
        for k in KINDS
        for n in range(3)
    ]
    return planted.Manifest(seed=1, items=items)


def test_the_privacy_row_shows_that_every_planted_face_was_confirmed() -> None:
    m = full_manifest()
    (check,) = privacy.confirmed_faces_check(row_run(recorded(m), m))
    assert check.ok


def test_the_privacy_row_fails_when_a_planted_face_was_not_confirmed() -> None:
    m = full_manifest()
    (check,) = privacy.confirmed_faces_check(row_run(recorded(m, person_hide=2), m))
    assert not check.ok


def test_the_privacy_row_asks_for_a_new_prepare_when_the_world_has_no_record() -> None:
    m = full_manifest()
    (check,) = privacy.confirmed_faces_check(row_run({}, m))
    assert not check.ok
    assert 'prepare' in str(check.measured)
