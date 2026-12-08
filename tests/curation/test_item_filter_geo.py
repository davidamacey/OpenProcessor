"""The area, location and near-duplicate-group predicates of the shared item filter."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from curation.crops_route_fakes import Scripted, script_services, scripted_client
from curation.photo_world import ScriptedImages, images_client, script_images
from src.domain.geo_box import GeoBox
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.routers.curation import (
    _item_filter_params as params_module,
    images_view,
    map as map_route,
    router as curation_router,
)


# --- the filter, the join and the routes -------------------------------------------------------

BASE = '/curation/projects/default'
GROUP = uuid.UUID('11111111-1111-1111-1111-111111111111')
CLUSTER_A = uuid.UUID('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa')
CLUSTER_B = uuid.UUID('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb')
# img-a and img-b are inside the box; img-c is far away; img-d has no position.
BOX = '7,46,9,48'


def _policy_of(policy: str) -> Any:
    async def _get() -> str:
        return policy

    return _get


def _policy(monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> None:
    _get = _policy_of(policy)
    for module in (images_view, map_route):
        monkeypatch.setattr(module, 'get_location_policy', _get)


def _client(monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db

    _policy(monkeypatch, policy)
    app = FastAPI()
    mount_curation_routers(app, curation_router)

    async def no_database() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_database
    return TestClient(app, raise_server_exceptions=False)


def _filter_routes() -> list[tuple[str, str]]:
    """Every (method, path) whose dependency tree holds the shared item filter."""

    def holds(dependant: Any) -> bool:
        return any(
            d.call is params_module.item_filter_query or holds(d) for d in dependant.dependencies
        )

    return sorted(
        (method, r.path)
        for r in curation_router.routes
        if isinstance(r, APIRoute) and holds(r.dependant)
        for method in (r.methods or ())
    )


# The routes that read the record take wire ids (32 hex digits).
RECORD_EXTRA_PARAMS: dict[str, dict[str, Any]] = {
    '/map/cells': {'zoom': 6},
    '/crops/locate': {'crop_id': uuid.UUID(int=1).hex},
    '/images/locate': {'target_image_id': uuid.UUID(int=2).hex},
}
# Routes that read the record: the photo predicates are SQL there (tests/storage/test_item_filter_photos.py)
# and ``test_geo_bbox_reaches_every_route_that_reads_the_record`` proves each route hands them on.
RECORD_ROUTES = {
    '/crops', '/crops/locate', '/images', '/images/locate', '/map/cells', '/regions', '/table',
}  # fmt: skip
# The search routes and the diverse selection read the record through ItemFilter and item_filter_sql;
# ``test_geo_bbox_reaches_the_filter_of_the_search_and_selection_routes`` proves the predicate is handed on.
SEARCH_ROUTES = {'/search/text', '/search/similar', '/search/image'}
# The statistics and the detections summary read the summaries or the filtered items; the test below proves
# each hands the filter on.
STATS_ROUTES = {'/stats/classes', '/stats/dataset', '/detections/summary'}
# The review queues read the record too; ``test_geo_bbox_reaches_the_review_queues`` proves each hands the
# filter on, and tests/db/test_review_routes.py::test_a_filter_narrows_the_page_and_its_total the rows.
REVIEW_ROUTES = {'/review/tabs', '/review/{tab}', '/review/{tab}/locate'}
# The cluster cards count the live members of the serving partition under the filter;
# ``test_the_cluster_list_hands_its_filter_to_the_card_read`` proves the route hands it on.
CLUSTER_ROUTES = {'/clusters'}
# The auto-label start queues a job and runs no search; its plan counts what the run would send to the VLM;
# ``test_geo_bbox_reaches_the_auto_label_plan`` proves the plan route hands the filter to the selection the
# run itself takes.
JOB_ROUTES = {'/pipeline/auto_label/start', '/pipeline/auto_label/plan'}
# The scatter reads ``item_projections`` with the filter as SQL; ``test_geo_bbox_reaches_the_scatter``
# proves the route hands it on.
VIZ_ROUTES = {'/viz/projection'}


def test_every_filter_route_is_accounted_for() -> None:
    """A new route that takes the shared item filter must be listed with the test that proves it hands the
    filter on; an unlisted one fails here."""
    listed = (
        RECORD_ROUTES
        | SEARCH_ROUTES
        | STATS_ROUTES
        | REVIEW_ROUTES
        | CLUSTER_ROUTES
        | JOB_ROUTES
        | VIZ_ROUTES
    )
    assert [r for r in _filter_routes() if r[1] not in listed] == []


@pytest.mark.usefixtures('reference_region_profile')
def test_geo_bbox_reaches_every_route_that_reads_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import regions as regions_route
    from src.services.curation.region_box_page import RegionRowPage

    crops, images = Scripted(), ScriptedImages()
    script_services(monkeypatch, crops)
    script_images(monkeypatch, images)
    regions: list[ItemFilter] = []

    async def region_row_page(
        _session: Any, _project: Any, f: ItemFilter, *_: Any, **__: Any
    ) -> Any:
        regions.append(f)
        return RegionRowPage({}, [], None, Total.exact(0), Total.exact(0))

    monkeypatch.setattr(regions_route, 'region_row_page', region_row_page)
    monkeypatch.setattr(regions_route, 'current_project_id', lambda: uuid.UUID(int=77))
    maps: list[ItemFilter] = []
    monkeypatch.setattr(map_route.map_cells, 'map_cells', _recording_map(maps))
    monkeypatch.setattr(map_route, 'current_project_id', lambda: uuid.UUID(int=77))
    client = _client(monkeypatch)
    asked: dict[str, GeoBox | None] = {}
    for path in sorted(RECORD_ROUTES):
        crops.page_calls.clear()
        crops.locate_calls.clear()
        images.page_calls.clear()
        images.locate_calls.clear()
        maps.clear()
        regions.clear()
        got = client.get(BASE + path, params={'geo_bbox': BOX, **RECORD_EXTRA_PARAMS.get(path, {})})
        assert got.status_code == 200, (path, got.text[:300])
        filters = (
            [c['filter'] for c in (*crops.page_calls, *crops.locate_calls)]
            + [q.item_filter for q in images.page_calls]
            + [q.item_filter for q, _id in images.locate_calls]
            + maps
            + regions
        )
        assert filters, path
        asked[path] = filters[0].geo_bbox
    assert asked == {path: GeoBox(west=7, south=46, east=9, north=48) for path in RECORD_ROUTES}


def test_geo_bbox_reaches_the_auto_label_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.autolabel import selection

    seen: list[ItemFilter] = []

    async def plan(**kwargs: Any) -> selection.VlmPlan:
        seen.append(kwargs['item_filter'])
        return selection.VlmPlan(scope='all', selected=0, cap=None, empty_reason=None)

    monkeypatch.setattr(selection, 'plan_vlm_stage', plan)
    got = _client(monkeypatch).get(f'{BASE}/pipeline/auto_label/plan', params={'geo_bbox': BOX})
    assert got.status_code == 200, got.text
    assert [f.geo_bbox for f in seen] == [GeoBox(west=7, south=46, east=9, north=48)]


def test_geo_bbox_reaches_the_filter_of_the_search_and_selection_routes() -> None:
    from src.services.curation.selection.scope import pool_scope
    from src.services.curation.semantic_search import prepare_filter

    box = GeoBox(west=7, south=46, east=9, north=48)
    asked = ItemFilter(geo_bbox=box)
    assert prepare_filter(asked).item_filter.geo_bbox == box
    assert (
        pool_scope(item_filter=asked, review_tab=None, cluster_uid=None).item_filter.geo_bbox == box
    )


def _recording_map(seen: list[ItemFilter]) -> Any:
    from types import SimpleNamespace

    async def map_cells(
        _session: Any, _project: Any, _policy: str, f: ItemFilter, **_kw: Any
    ) -> Any:
        seen.append(f)
        return SimpleNamespace(
            model_dump=lambda mode: {'type': 'FeatureCollection', 'features': []}
        )

    return map_cells


def test_the_photo_list_asks_under_the_location_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Which positions a policy keeps or rounds is tests/storage/test_item_filter_photos.py.
    script = ScriptedImages(policy='drop')
    client = images_client(monkeypatch, script)
    got = client.get(f'{BASE}/images', params={'geo_bbox': BOX})
    assert got.status_code == 200, got.text
    assert script.policies == ['drop']


def test_the_object_list_takes_the_photo_predicates(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    client = scripted_client(monkeypatch, script)
    for params in (
        {'geo_bbox': BOX},
        {'has_location': 'false'},
        {'geo_polygon': '7.9,46.0;8.1,46.0;8.0,47.5'},
    ):
        got = client.get(f'{BASE}/crops', params=params)
        assert got.status_code == 200, (params, got.text)
    f = script.page_calls[-1]['filter']
    assert f.geo_polygon is not None
    assert script.page_calls[-2]['filter'].has_location is False


def test_near_dup_group_on_the_photo_list_reaches_the_photo_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The group is a filter field of the photo list now (the family is on the record): the route
    hands it to the page read, which asks it of the photos (``tests/db/test_near_dup_filter.py``)."""
    script = ScriptedImages()
    client = images_client(monkeypatch, script)
    got = client.get(f'{BASE}/images', params={'near_dup_group': str(GROUP)})
    assert got.status_code == 200, got.text
    assert script.page_calls[-1].item_filter.near_dup_group == GROUP


def test_the_cluster_list_hands_its_filter_to_the_card_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cards are counted over the filtered members of the record (the filter's SQL is
    ``tests/storage``'s and ``tests/db/test_cluster_card_reads.py``'s): the route has to hand the
    whole filter, the photo predicates and the cluster list included, to the read."""
    seen: list[ItemFilter] = []

    async def recording(_session: Any, params: Any) -> Any:
        seen.append(params.item_filter)
        raise ValueError('stop here')

    monkeypatch.setattr('src.routers.curation.clusters.list_cluster_cards', recording)
    client = _client(monkeypatch)
    got = client.get(
        BASE + '/clusters',
        params={'geo_bbox': BOX, 'cluster_uid': [str(CLUSTER_A), str(CLUSTER_B)]},
    )
    assert got.status_code == 400, got.text[:300]
    assert [(f.geo_bbox, f.cluster_uids) for f in seen] == [
        (GeoBox(west=7, south=46, east=9, north=48), [CLUSTER_A, CLUSTER_B])
    ]
