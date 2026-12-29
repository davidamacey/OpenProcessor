"""The acceptance scripts read a busy server as every client of the product does: a 503 that says when to ask again is
asked again, and a list whose total is not counted yet (``total_unknown``, with a total of 0) is not an empty list."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests.release.test_acceptance_run import P, _endpoints, _vlm_routes, by_name, run


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

CROPS = [{'crop_id': f'c{i}', 'image_id': f'p{i}'} for i in range(5)]


def _routes(listing: Callable[[int, bool], tuple]) -> dict[tuple[str, str], tuple[int, Any]]:
    """A project of five objects a person confirms; ``listing(n, validated)`` answers the n-th read of the list."""
    routes: dict[tuple[str, str], tuple[int, Any]] = dict(
        _vlm_routes(_endpoints(('env', 'env', 'ready')))
    )
    routes[('POST', f'{P}/vlm/endpoints/env/activate')] = (200, {'active': {'name': 'env'}})
    routes[('GET', f'{P}/classes')] = (200, {'classes': [{'class_id': 7, 'class_name': 'x'}]})
    for crop in CROPS:
        routes[('PUT', f'{P}/crops/{crop["crop_id"]}/label')] = (200, {'class_id': 7})
    asked = {True: 0, False: 0}

    def crops(_payload: str, query: dict[str, list[str]]) -> tuple:
        validated = 'label_validated' in query
        asked[validated] += 1
        return listing(asked[validated], validated)

    routes[('GET', f'{P}/crops')] = (200, crops)
    return routes


def _confirm(
    fake, tmp_path: Path, listing: Callable[[int, bool], tuple], path_prefix: str = ''
) -> dict:
    f = fake(_routes(listing))
    args = ('--only', 'vlm_label,confirm_labels', '--confirm-crops', '5')
    _proc, data = run(f, tmp_path, *args, path_prefix=path_prefix)
    return by_name(data)['confirm_labels']


def _known() -> tuple:
    return 200, {'total': len(CROPS), 'crops': CROPS, 'next_cursor': None}


def _unknown() -> tuple:
    return 200, {'total': 0, 'total_unknown': True, 'crops': CROPS, 'next_cursor': None}


def test_an_uncounted_total_is_asked_again(fake, tmp_path: Path) -> None:
    phase = _confirm(fake, tmp_path, lambda n, ok: _unknown() if ok and n < 3 else _known())
    assert phase['status'] == 'pass', phase


def test_a_total_that_is_never_counted_fails_and_says_so(fake, tmp_path: Path) -> None:
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    (stubs / 'sleep').write_text('#!/bin/bash\n')
    (stubs / 'sleep').chmod(0o755)
    phase = _confirm(
        fake, tmp_path, lambda _n, ok: _unknown() if ok else _known(), path_prefix=f'{stubs}:'
    )
    assert phase['status'] == 'fail'
    assert 'the total is still unknown' in phase['message']


def test_a_busy_database_is_waited_out(fake, tmp_path: Path) -> None:
    busy = (503, {'detail': {'error': 'database_busy'}}, {'Retry-After': '1'})
    phase = _confirm(fake, tmp_path, lambda n, ok: busy if ok and n == 1 else _known())
    assert phase['status'] == 'pass', phase
    assert any('as the server asked, then HTTP 200' in e for e in phase['evidence'])
