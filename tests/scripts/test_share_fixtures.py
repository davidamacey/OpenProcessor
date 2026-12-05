"""The authz matrix removes the fixtures it makes and refuses a sweep the group cap would stop (lane c15-kit2)."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import _share_rows_access as access, _share_wire as w, share_eval
from scripts.bench._eval_api import EXIT_PRECONDITION
from scripts.bench._share_http import Caller
from src.domain.share_words import MAX_GROUPS_PER_PERSON
from tests.scripts.test_share_eval import ORIGIN, make_run


if TYPE_CHECKING:
    from pathlib import Path


def test_the_kit_cap_is_the_products_cap() -> None:
    assert w.MAX_GROUPS_PER_PERSON == MAX_GROUPS_PER_PERSON


def test_a_group_cell_deletes_the_group_it_made(tmp_path: Path) -> None:
    run, fake = make_run(tmp_path)
    fake.group_cap = (
        6  # the product's hundred, scaled to the fake: a sweep that keeps its groups dies here
    )
    res = access.authz(run)
    assert [c.name for c in res.checks if not c.ok] == []
    assert fake.groups == {'group-1'}
    deleted = [p for m, p in fake.calls if m == 'DELETE' and '/account/groups/' in p]
    assert len(deleted) > 10
    assert fake.peak_groups <= 4


def test_a_cell_that_fails_still_deletes_its_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, fake = make_run(tmp_path)
    real = access.send_cell

    def broken(caller: Caller, route: w.Route, ids: dict[str, str]) -> Any:
        if route.key == f'PATCH {w.U}/groups/{{group_id}}' and ids['group_id'] != 'group-1':
            raise RuntimeError('cell failed')
        return real(caller, route, ids)

    monkeypatch.setattr(access, 'send_cell', broken)
    with pytest.raises(RuntimeError, match='cell failed'):
        access.authz(run)
    assert fake.groups == {'group-1'}


def test_a_delete_that_fails_is_reported_in_the_row(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path, frozenset({'group_delete_fails'}))
    res = access.authz(run)
    failed = [c for c in res.checks if not c.ok]
    assert 'fixtures_removed' in [
        c.name for c in failed
    ]  # the 500 also differs from the table in the DELETE cells
    assert res.detail['fixtures_left'][0].startswith('group ')


def test_a_sweep_the_group_cap_would_stop_is_refused_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run, fake = make_run(tmp_path)
    fake.groups = {f'group-{n}' for n in range(MAX_GROUPS_PER_PERSON - 1)}
    (tmp_path / 'world.json').write_text(json.dumps(dataclasses.asdict(run.world)))
    (tmp_path / 'manifest.json').write_text(run.manifest.to_json())
    monkeypatch.setattr(
        share_eval,
        'front_caller',
        lambda args: Caller('front', 'https://front.test', ORIGIN, transport=fake.transport()),
    )
    with pytest.raises(SystemExit) as stop:
        share_eval.main(['--row', 'authz', '--work', str(tmp_path)])
    assert stop.value.code == EXIT_PRECONDITION
    said = capsys.readouterr().err
    assert str(MAX_GROUPS_PER_PERSON) in said
    assert str(MAX_GROUPS_PER_PERSON - 1) in said
    assert not [1 for m, p in fake.calls if m == 'POST' and p.endswith('/groups')]


GROUP_ROUTES = [r for r in (*w.ROUTES, *w.FRONT_ROUTES) if r.cls == 'user' and r.fixture == 'group']


def test_the_group_routes_are_answered_for_the_group_a_person_made_only() -> None:
    from scripts.bench import _share_judge as judge

    assert len(GROUP_ROUTES) == 3
    for route in GROUP_ROUTES:
        assert judge.expectation(route, 'owner').statuses & judge.ALLOWED_STATUSES
        for kind in (
            'viewer', 'contributor', 'editor', 'group_member', 'partner', 'no_share',
            'admin_not_owner', 'other_library', 'session_on_link_route',
        ):  # fmt: skip
            assert judge.expectation(route, kind).statuses == {404}, (route.key, kind)
        assert judge.expectation(route, 'anonymous').statuses == {401}
        assert judge.expectation(route, 'key_read').statuses == {401}


def test_a_person_still_makes_and_lists_groups_of_their_own() -> None:
    from scripts.bench import _share_judge as judge

    for key in (f'GET {w.U}/groups', f'POST {w.U}/groups'):
        route = next(r for r in w.ROUTES if r.key == key)
        assert judge.expectation(route, 'viewer').statuses & judge.ALLOWED_STATUSES


def test_the_photos_link_is_asked_for_a_photo_of_its_own_selection(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path)
    table = access.caller_table(run)
    by = run.manifest.by_file()
    served = {str(by[f].image_id) for f in run.manifest.link_photos if by[f].shared}
    assert table['link:photos'][2]['image_id'] in served
    assert table['link:keep'][2]['image_id'] == access.plain_image(run)
    assert access.plain_image(run) not in served


def test_a_read_key_of_a_viewer_is_told_the_role_it_lacks_on_a_read_route_above_it() -> None:
    from scripts.bench import _share_judge as judge

    route = next(r for r in w.ROUTES if r.key == f'GET {w.R}/albums/{{share_id}}/copy/{{job_id}}')
    ex = judge.expectation(route, 'key_read')
    assert ex.statuses == frozenset()
    assert ex.codes_403 == {w.ROLE_MISSING_CODE}
    photos = next(r for r in w.ROUTES if r.key == f'GET {w.R}/albums/{{share_id}}/photos')
    assert judge.expectation(photos, 'key_read').statuses & judge.ALLOWED_STATUSES
    write = next(r for r in w.ROUTES if r.key == f'POST {w.R}/albums/{{share_id}}/copy')
    assert judge.expectation(write, 'key_read').statuses == {404}  # library.read does not write


def test_a_read_key_of_a_viewer_is_no_partner_so_a_partner_share_is_the_one_404() -> None:
    from scripts.bench import _share_judge as judge

    routes = [r for r in w.ROUTES if r.cls == 'shared' and r.role == 'partner']
    assert routes
    for route in routes:
        assert judge.expectation(route, 'key_read').statuses == {404}, route.key
        assert judge.expectation(route, 'key_limited').statuses == {404}, route.key
        assert judge.expectation(route, 'partner').statuses & judge.ALLOWED_STATUSES, route.key


def test_a_wrong_link_password_is_not_a_leaking_403() -> None:
    cell = {
        'route': f'POST {w.V}/{{link_id}}/password',
        'caller': 'gate_session',
        'status': 403,
        'code': w.PASSWORD_WRONG_CODE,
    }
    assert access.is_leaking_403(cell) is False
    assert access.is_leaking_403({**cell, 'code': 'forbidden'}) is True
    other = {**cell, 'route': f'GET {w.V}/{{link_id}}/photos'}
    assert access.is_leaking_403(other) is True


def test_the_matrix_never_revokes_the_standing_partner(tmp_path: Path) -> None:
    """The fresh partner for a write cell goes to the stranger; the product answers 409 ``partner_exists`` while a
    spare stranger partnership stands. The cell must then use that one, never the world's standing partner (a live
    w26 run revoked it and every partner row after read an empty timeline)."""
    run, fake = make_run(tmp_path)
    access.authz(run)
    standing = run.world.ids['partner_id']
    revoked = [p for m, p in fake.calls if m == 'DELETE' and p.endswith(f'/partners/{standing}')]
    assert revoked == []
