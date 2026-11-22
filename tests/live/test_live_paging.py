"""Live: `GET /crops` pages by cursor past the 10,000-row total cap, and `/crops/locate` agrees with it.

The offline suite proves the cursor arithmetic against a double; only a real record shows that the
keyset walk reaches every row of a list whose count stops at ``TOTAL_CAP`` (15b section 5: the total
reads ``10,000`` with ``total_capped``, a located index past the cap is a lower bound with
``index_capped``, and the cursors need neither).
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from src.domain.list_totals import TOTAL_CAP

from ._compose import psql
from ._record import cohort_crop_ids
from .conftest import PROJECT_SLUG


pytestmark = pytest.mark.live

CLONES = 10_100
SOURCE = 'paging_clone'
LIMIT = 500
# An unfiltered list takes its total from the summary tables (exact, never capped), and these rows are
# written straight into the record, past the writers that keep those summaries. A blur floor of 0 keeps
# every clone and is no summary key, so the total is the capped count of the rows themselves.
WALK = {'sort': 'confidence:desc', 'min_blur_ratio': 0}


def _clone_id(n: int) -> str:
    """The wire id of clone ``n``: the statement below derives the same value with ``md5``."""
    return uuid.UUID(hashlib.md5(f'{SOURCE}{n}'.encode()).hexdigest()).hex  # nosec B324 - an id


def _project() -> str:
    return f"(SELECT id FROM projects WHERE slug = '{PROJECT_SLUG}')"


@pytest.fixture(scope='module')
def cohort() -> Iterator[list[str]]:
    """``CLONES`` copies of one seeded object, each with its own class confidence so the sort has
    ties, written as photo, item and item-state rows (what ingest writes for an object).

    The clones are browsable whatever the source became earlier in the session: the holdout freeze
    (``test_live_classes``) holds ``cls0`` members out, and a clone that inherited that flag
    would be hidden from ``GET /crops`` (``include_test`` is off), so the flags are written clear.
    """
    source = cohort_crop_ids('cls0', 1)[0]
    project = _project()
    # clone n: photo source_identifier SOURCE||n, crop id md5(SOURCE||n), confidence (n % 50) / 50
    psql(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '  # nosec B608
        'height, frame, decode_route, source, source_identifier) '
        "SELECT o.project_id, md5('img' || '" + SOURCE + "' || n)::uuid, o.imohash, o.storage_key, "
        f"o.size_bytes, o.width, o.height, o.frame, o.decode_route, '{SOURCE}', '{SOURCE}' || n "
        f'FROM generate_series(0, {CLONES - 1}) AS n CROSS JOIN '
        '(SELECT ph.* FROM items i JOIN photos ph USING (photo_key) '
        f"WHERE i.project_id = {project} AND i.crop_id = '{source}'::uuid) o;"
        'INSERT INTO items (project_id, photo_key, crop_id) '
        'SELECT project_id, photo_key, md5(source_identifier)::uuid FROM photos '
        f"WHERE project_id = {project} AND source = '{SOURCE}';"
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, created_at, updated_at, class_id, '
        'class_source, label_source, class_validated, class_confidence) '
        'SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, s.bbox, s.area, s.rank, '
        's.geometry_source, 0, 0, now(), now(), s.class_id, s.class_source, s.label_source, '
        's.class_validated, '
        f'round((substr(p.source_identifier, {len(SOURCE) + 1})::int % 50) / 50.0, 2) '
        'FROM items i JOIN photos p USING (photo_key) '
        f'CROSS JOIN (SELECT * FROM item_state WHERE project_id = {project} '
        f"AND crop_id = '{source}'::uuid) s "
        f"WHERE i.project_id = {project} AND p.source = '{SOURCE}'"
    )
    try:
        yield [_clone_id(n) for n in range(CLONES)]
    finally:
        psql(f"DELETE FROM photos WHERE project_id = {project} AND source = '{SOURCE}'")  # nosec B608


def _read_all(api_client: Any, **params: Any) -> tuple[list[str], int, bool]:
    seen: list[str] = []
    cursor = None
    total, capped = 0, False
    while True:
        query = {'limit': LIMIT, **params, **({'cursor': cursor} if cursor else {})}
        resp = api_client.get('/crops', params=query)
        assert resp.status_code == 200, resp.text
        page = resp.json()
        total, capped = page['total'], page['total_capped']
        seen += [c['id'] for c in page['crops']]
        cursor = page['next_cursor']
        if cursor is None:
            return seen, total, capped


def test_crops_cursor_reads_past_the_window(api_client: Any, cohort: list[str]) -> None:
    seen, total, capped = _read_all(api_client, **WALK)
    assert len(seen) > TOTAL_CAP, 'the walk must go past the count the list states'
    assert (total, capped) == (TOTAL_CAP, True), 'the total stops at the cap and says so'
    assert len(set(seen)) == len(seen), 'no row twice'
    assert set(cohort) <= set(seen), 'the cursor walk must reach every clone'

    for position in (0, 250, 10_050, len(seen) - 1):
        target = seen[position]
        loc = api_client.get('/crops/locate', params={'crop_id': target, **WALK})
        assert loc.status_code == 200, loc.text
        body = loc.json()
        assert body['in_view'] is True
        assert (body['total'], body['total_capped']) == (TOTAL_CAP, True), body
        if position <= TOTAL_CAP:
            assert (body['index'], body['index_capped']) == (position, False), body
        else:
            # past the cap the index is a lower bound; the cursors do not need the rank
            assert (body['index'], body['index_capped']) == (TOTAL_CAP, True), body
        if position:
            page = api_client.get(
                '/crops',
                params={**WALK, 'limit': 5, 'cursor': body['cursor_before']},
            ).json()
            assert [c['id'] for c in page['crops']] == seen[position : position + 5]
        after = api_client.get(
            '/crops',
            params={**WALK, 'limit': 5, 'cursor': body['cursor_after']},
        ).json()
        assert [c['id'] for c in after['crops']] == seen[position + 1 : position + 6]


def test_locate_reports_a_crop_the_filter_hides(api_client: Any, cohort: list[str]) -> None:
    body = api_client.get(
        '/crops/locate', params={'crop_id': cohort[0], 'class_name': 'no-such-class'}
    ).json()
    assert (body['in_view'], body['index'], body['reason']) == (False, None, 'filtered_out')
