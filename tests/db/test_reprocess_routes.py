"""The reprocess routes on a real record (slice S8d).

The batch route is a dry run unless told otherwise and writes nothing; the per-item and per-image
forms apply by default, answer 404 for what does not exist, report a locked item as
``locked_skipped`` and answer the item as written. Pending the wave run (PostgreSQL 18).
"""

from __future__ import annotations

import pytest
import test_rerun_record_reads as shared
from fastapi import FastAPI
from fastapi.testclient import TestClient


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

world = shared.world  # the shared arrangement: four items on two photos
arranged = shared.arranged
_crop_of = shared._crop_of
_opinions = shared._opinions
_vlm_answer = shared._vlm_answer


def _client(arranged: shared.Arranged) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import reprocess

    return TestClient(mount_curation_routers(FastAPI(), reprocess.router))


def _route(arranged: shared.Arranged, path: str) -> str:
    slug = arranged.world.record.slug
    return f'/curation/projects/{slug}/{path}'


def test_a_crop_or_an_image_that_does_not_exist_is_a_404(arranged: shared.Arranged) -> None:
    with _client(arranged) as client:
        crop = client.post(
            _route(arranged, f'crops/{"0" * 32}/reprocess'), json={'scopes': ['vlm']}
        )
        image = client.post(
            _route(arranged, f'images/{"0" * 32}/reprocess'), json={'scopes': ['vlm']}
        )
    assert (crop.status_code, crop.json()['detail']['error']) == (404, 'not_found')
    assert (image.status_code, image.json()['detail']['error']) == (404, 'image_not_found')


def test_the_batch_route_is_a_dry_run_that_counts_and_writes_nothing(
    arranged: shared.Arranged,
) -> None:
    _vlm_answer(arranged, ['a1', 'a2'])
    with arranged.conn() as conn:
        conn.execute(
            'UPDATE item_state SET holdout = true WHERE item_key = %s', (arranged.k['a2'],)
        )
    body = {
        'targets': {'crop_ids': [_crop_of(arranged, 'a1'), _crop_of(arranged, 'a2')]},
        'scopes': ['vlm'],
    }
    with _client(arranged) as client:
        response = client.post(_route(arranged, 'reprocess'), json=body)

    assert response.status_code == 200, response.text
    out = response.json()
    assert out['dry_run'] is True
    (scope,) = out['scopes']
    assert (scope['selected'], scope['locked_skipped'], scope['detail']['eligible']) == (2, 1, 1)
    assert _opinions(arranged) == {'a1', 'a2'}, 'a dry run writes nothing'


def test_the_per_item_route_applies_clears_the_answer_and_never_a_locked_item(
    arranged: shared.Arranged,
) -> None:
    """The lock rule at the route: with the class lock removed from the VLM scope's eligibility the
    holdout item's answer is cleared too and the second call fails."""
    _vlm_answer(arranged, ['a1', 'a2'])
    with arranged.conn() as conn:
        conn.execute(
            'UPDATE item_state SET holdout = true WHERE item_key = %s', (arranged.k['a2'],)
        )
    with _client(arranged) as client:
        free = client.post(
            _route(arranged, f'crops/{_crop_of(arranged, "a1")}/reprocess'),
            json={'scopes': ['vlm']},
        )
        held = client.post(
            _route(arranged, f'crops/{_crop_of(arranged, "a2")}/reprocess'),
            json={'scopes': ['vlm']},
        )

    assert free.status_code == 200, free.text
    assert free.json()['dry_run'] is False
    (item,) = free.json()['items']
    assert item['crop_id'] == _crop_of(arranged, 'a1')
    assert item['class_source'] != 'vlm', 'the item is answered as written, without the answer'
    (scope,) = held.json()['scopes']
    assert (scope['locked_skipped'], scope['queued']) == (1, 0)
    assert _opinions(arranged) == {'a2'}
