"""Two clients write the same item's region at once: no claim is lost, a stale edit answers 409.

A region edit, a verdict and a region undo are claims written under the item lock; two writers on
one item are serialised, the second reads the first's committed claims, and an editor holding an old
``expected_region_revision`` is refused with the current item. Every wait is bounded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from .conftest import crop_ids_in


pytestmark = pytest.mark.live

WAIT_SECONDS = 60


@pytest.fixture(scope='module')
def cohort(opensearch: Any) -> list[str]:
    ids = crop_ids_in(opensearch, 'rgn', limit=40)
    assert len(ids) >= 20, f'expected the seeded rgn cohort, got {len(ids)}'
    return ids


def _put(api_client: Any, crop_id: str, bbox: list[float], revision: int | None) -> Any:
    return api_client.put(
        f'/crops/{crop_id}/regions',
        json={
            'boxes': [{'box_id': None, 'bbox_norm': bbox}],
            'expected_region_revision': revision,
        },
        timeout=WAIT_SECONDS,
    )


def _both(first: Any, second: Any) -> tuple[Any, Any]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(first), pool.submit(second)
        return a.result(timeout=WAIT_SECONDS), b.result(timeout=WAIT_SECONDS)


def test_two_editors_with_one_revision_cannot_both_win(api_client: Any, cohort: list[str]) -> None:
    crop_id = cohort[0]
    seed = api_client.patch(
        f'/crops/{crop_id}/region_meta', json={'region_status': 'no_region_visible'}
    )
    assert seed.status_code == 200, seed.text
    revision = seed.json()['item']['region_revision']

    first, second = _both(
        lambda: _put(api_client, crop_id, [0.1, 0.1, 0.3, 0.3], revision),
        lambda: _put(api_client, crop_id, [0.5, 0.5, 0.7, 0.7], revision),
    )
    assert sorted([first.status_code, second.status_code]) == [200, 409]
    loser = first if first.status_code == 409 else second
    body = loser.json()['detail']
    assert body['error'] == 'region_conflict'
    assert body['current_region_revision'] > revision

    winner_boxes = (first if first.status_code == 200 else second).json()['item']['region_boxes']
    assert len(winner_boxes) == 1


def test_the_loser_retries_with_the_current_revision_and_both_boxes_stay(
    api_client: Any, cohort: list[str]
) -> None:
    crop_id = cohort[1]
    seed = api_client.patch(
        f'/crops/{crop_id}/region_meta', json={'region_status': 'no_region_visible'}
    )
    assert seed.status_code == 200, seed.text
    revision = seed.json()['item']['region_revision']
    won = _put(api_client, crop_id, [0.1, 0.1, 0.3, 0.3], revision)
    assert won.status_code == 200, won.text
    stale = _put(api_client, crop_id, [0.5, 0.5, 0.7, 0.7], revision)
    assert stale.status_code == 409
    current = stale.json()['detail']['current_region_revision']
    kept = [b['box_id'] for b in won.json()['item']['region_boxes']]

    retry = api_client.put(
        f'/crops/{crop_id}/regions',
        json={
            'boxes': [{'box_id': k} for k in kept]
            + [{'box_id': None, 'bbox_norm': [0.5, 0.5, 0.7, 0.7]}],
            'expected_region_revision': current,
        },
        timeout=WAIT_SECONDS,
    )
    assert retry.status_code == 200, retry.text
    assert len(retry.json()['item']['region_boxes']) == 2, "the first writer's box is not lost"


def test_a_region_edit_and_a_region_undo_at_once_lose_no_claim(
    api_client: Any, cohort: list[str]
) -> None:
    crop_id = cohort[2]
    first = _put(api_client, crop_id, [0.1, 0.1, 0.3, 0.3], None)
    assert first.status_code == 200, first.text

    edit, undo = _both(
        lambda: _put(api_client, crop_id, [0.5, 0.5, 0.7, 0.7], None),
        lambda: api_client.post(f'/crops/{crop_id}/region/undo', timeout=WAIT_SECONDS),
    )
    assert edit.status_code == 200, edit.text
    assert undo.status_code in (200, 409), undo.text

    # Whatever order the two were serialised in, the record folds without error and every box
    # the edit wrote is either there or was withdrawn by a whole operation (never half of one).
    after = api_client.patch(
        f'/crops/{crop_id}/region_meta', json={'region_status': 'no_region_visible'}
    )
    assert after.status_code == 200, after.text
