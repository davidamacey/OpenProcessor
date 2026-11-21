"""The area, location and near-duplicate-group predicates of the shared item filter."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from _embedding_registry_fake import DEFAULT_WRITE_FIELDS
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from curation.crops_route_fakes import Scripted, script_services, scripted_client
from curation.photo_world import ScriptedImages, images_client, script_images
from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.geo_box import GeoBox
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.domain.location_policy import snap_box, snap_polygon
from src.routers.curation import (
    _item_filter_params as params_module,
    _raw_opensearch_dep,
    images_view,
    map as map_route,
    router as curation_router,
)
from src.services.curation import image_join
from src.services.curation.item_filter import item_filter_clauses
from src.services.curation.list_locate import Absent
from src.services.curation.review_listing import TabTotal


def test_coarse_policy_rounds_a_box_outward() -> None:
    box = GeoBox(west=8.1234, south=47.1234, east=8.5678, north=47.5678)
    assert snap_box(box, 'store_coarse') == GeoBox(west=8.12, south=47.12, east=8.57, north=47.57)
    assert snap_box(box, 'store') == box


def test_drop_policy_matches_nothing() -> None:
    box = GeoBox(west=8.0, south=47.0, east=9.0, north=48.0)
    assert snap_box(box, 'drop') is None
    assert snap_polygon([(8.0, 47.0), (9.0, 47.0), (8.5, 48.0)], 'drop') is None


def test_coarse_policy_rounds_polygon_vertices() -> None:
    got = snap_polygon([(8.1234, 47.1234), (9.5678, 47.0), (8.5, 48.0)], 'store_coarse')
    assert got == [(8.12, 47.12), (9.57, 47.0), (8.5, 48.0)]


def test_unknown_policy_fails_closed() -> None:
    with pytest.raises(ValueError, match='location_policy'):
        snap_box(GeoBox(west=0, south=0, east=1, north=1), 'bogus')


# --- the filter, the join and the routes -------------------------------------------------------

CFG = base_curation_config()
ITEMS = CFG.items_index
IMAGES = index_name(CFG, IndexRole.IMAGES)
BASE = '/curation/projects/default'
GROUP = uuid.UUID('11111111-1111-1111-1111-111111111111')
CLUSTER_A = uuid.UUID('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa')
CLUSTER_B = uuid.UUID('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb')
# img-a and img-b are inside the box; img-c is far away; img-d has no position.
BOX = '7,46,9,48'
TRIANGLE = '7.0,46.0;9.0,46.0;8.0,48.0'


def _image(n: str, indexed: str, **extra: Any) -> dict[str, Any]:
    return {
        'image_id': n,
        'image_path': f'/data/{n}.jpg',
        'width': 640,
        'height': 480,
        'source': 'disk',
        'indexed_at': indexed,
        **extra,
    }


def _item(n: str, image: str, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': n,
        'image_id': image,
        'crop_rank_in_image': 1,
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        'class_id': 3,
        'class_name': 'sedan',
        **extra,
    }


def _world() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch(
        {
            ITEMS: {
                'a1': _item('a1', 'img-a', cluster_uid=str(CLUSTER_A)),
                'b1': _item('b1', 'img-b', cluster_uid=str(CLUSTER_B)),
                'c1': _item('c1', 'img-c', cluster_uid=str(CLUSTER_B)),
                'd1': _item('d1', 'img-d', near_dup_group_id=str(GROUP)),
            },
            IMAGES: {
                'img-a': _image(
                    'img-a', '2026-09-04', **{'capture.location': {'lat': 47.0, 'lon': 8.0}}
                ),
                'img-b': _image(
                    'img-b', '2026-09-03', **{'capture.location': {'lat': 46.5, 'lon': 8.2}}
                ),
                'img-c': _image(
                    'img-c',
                    '2026-09-02',
                    near_dup_group_id=str(GROUP),
                    **{'capture.location': {'lat': 10.0, 'lon': 100.0}},
                ),
                'img-d': _image('img-d', '2026-09-01'),
            },
        }
    )


def _policy_of(policy: str) -> Any:
    async def _get() -> str:
        return policy

    return _get


def _policy(monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> None:
    _get = _policy_of(policy)
    for module in (image_join, images_view, map_route):
        monkeypatch.setattr(module, 'get_location_policy', _get)


def _client(fake: Any, monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db

    _policy(monkeypatch, policy)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake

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


# Route-specific parameters a route needs besides the filter, and the path parameters.
EXTRA_PARAMS: dict[str, dict[str, Any]] = {
    '/map/cells': {'zoom': 6},
    '/crops/locate': {'crop_id': 'a1'},
    '/images/locate': {'target_image_id': 'img-a'},
    '/review/{tab}/locate': {'crop_id': 'a1'},
    '/search/similar': {'crop_id': 'a1'},
    '/search/text': {'q': 'car'},
}
PATH_VALUES = {'tab': 'to_label'}
# The routes that read the record take wire ids (32 hex digits), not the search index's names.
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
# The auto-label start queues a job and runs no search; ``test_geo_bbox_reaches_the_auto_label_job``
# proves the filter is handed to the job, whose selection is the record's SQL.
JOB_ROUTES = {'/pipeline/auto_label/start'}
# The scatter reads ``item_projections`` with the filter as SQL; ``test_geo_bbox_reaches_the_scatter``
# proves the route hands it on.
VIZ_ROUTES = {'/viz/projection'}


def _sent(fake: QueryFakeOpenSearch) -> str:
    return json.dumps(getattr(fake, 'sent', []))


class _Recording(QueryFakeOpenSearch):
    def __init__(self, indexes: Any) -> None:
        super().__init__(indexes)
        self.sent: list[dict[str, Any]] = []

    async def search(self, **kw: Any) -> dict[str, Any]:
        self.sent.append(kw.get('body') or {})
        return await super().search(**kw)

    async def msearch(self, *, body: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.sent.extend(body[1::2])
        return {'responses': [{'hits': {'total': {'value': 0}, 'hits': []}} for _ in body[::2]]}


def _recording_world() -> _Recording:
    return _Recording({name: dict(docs) for name, docs in _world().store.items()})


@pytest.mark.parametrize(
    ('method', 'path'),
    [
        r
        for r in _filter_routes()
        if r[1]
        not in RECORD_ROUTES
        | SEARCH_ROUTES
        | STATS_ROUTES
        | REVIEW_ROUTES
        | CLUSTER_ROUTES
        | JOB_ROUTES
        | VIZ_ROUTES
    ],
)
def test_geo_bbox_narrows_every_filter_route(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str
) -> None:
    fake = _recording_world()
    url = BASE + path.format(**PATH_VALUES)
    got = _client(fake, monkeypatch).request(
        method, url, params={'geo_bbox': BOX, **EXTRA_PARAMS.get(path, {})}
    )
    # Routes that need the database or an encoder fail after they ran their search.
    # A refusal names the parameter; a served body may echo it as null.
    assert got.status_code < 400 or 'geo_bbox' not in got.text, (path, got.text[:300])
    sent = _sent(fake)
    asked_images = '"geo_bounding_box"' in sent
    joined = '"image_id": ["img-a", "img-b"]' in sent
    assert asked_images or joined, (method, path)
    assert '"img-c"' not in sent.replace('"img-c": ', ''), (method, path)


def test_geo_bbox_reaches_the_scatter(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation import embedding_viz_read

    monkeypatch.setenv('OP_VIZ_PROJECTION_ENABLED', '1')
    monkeypatch.setattr('src.routers.curation.viz.current_project_id', lambda: uuid.UUID(int=77))
    asked: list[ItemFilter] = []

    async def projection(_session: Any, _project: Any, f: ItemFilter, **_: Any) -> dict[str, Any]:
        asked.append(f)
        return {
            'points': [],
            'legend': [],
            'projection_version': 'umap_viz_v1',
            'fitted_at': 't',
            'stale': False,
        }

    monkeypatch.setattr(embedding_viz_read, 'get_cached_projection', projection)

    got = _client(_world(), monkeypatch).get(BASE + '/viz/projection', params={'geo_bbox': BOX})

    assert got.status_code == 200, got.text[:300]
    assert [f.geo_bbox for f in asked] == [GeoBox(west=7, south=46, east=9, north=48)]


def test_every_filter_route_is_known() -> None:
    assert {p for _, p in _filter_routes()} >= {
        '/crops',
        '/review/{tab}',
        '/clusters',
        '/images',
        '/map/cells',
        '/stats/dataset',
    }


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
    client = _client(_world(), monkeypatch)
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


def test_geo_bbox_reaches_the_filter_of_the_search_and_selection_routes() -> None:
    from src.services.curation.selection.scope import pool_scope
    from src.services.curation.semantic_search import prepare_filter

    box = GeoBox(west=7, south=46, east=9, north=48)
    asked = ItemFilter(geo_bbox=box)
    assert prepare_filter(asked).item_filter.geo_bbox == box
    assert (
        pool_scope(item_filter=asked, review_tab=None, cluster_uid=None).item_filter.geo_bbox == box
    )


def test_geo_bbox_reaches_the_auto_label_job(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.autolabel import service

    captured: dict[str, Any] = {}

    async def start(_session: Any, params: Any, **_kw: Any) -> dict[str, Any]:
        captured.update(params)
        return {'job_id': 'x'}

    monkeypatch.setattr(service, 'start', start)
    got = _client(_world(), monkeypatch).post(
        BASE + '/pipeline/auto_label/start', params={'geo_bbox': BOX}
    )
    assert got.status_code == 202, got.text
    assert captured['item_filter']['geo_bbox'] is not None


def test_geo_bbox_reaches_the_review_queues(monkeypatch: pytest.MonkeyPatch) -> None:
    from curation.crops_route_fakes import counts
    from curation.review_rail_fakes import serve_review_rail
    from src.routers.curation import review as review_route
    from src.services.curation.crop_listing import CropLocation, CropPage
    from src.services.curation.review_listing import review_filter

    asked: dict[str, Any] = {}

    async def page(_s: Any, _p: Any, tab: str, filters: Any, **_kw: Any) -> CropPage:
        asked['page'] = review_filter(tab, filters)[0].geo_bbox
        return CropPage([], None, counts(Total.exact(0)))

    async def locate(_s: Any, _p: Any, tab: str, filters: Any, **_kw: Any) -> CropLocation:
        asked['locate'] = review_filter(tab, filters)[0].geo_bbox
        return CropLocation(Absent('not_found'), Total.exact(0))

    async def totals(_s: Any, _p: Any, tabs: list[str], filters: Any) -> dict[str, Any]:
        asked['tabs'] = review_filter('to_label', filters)[0].geo_bbox
        return {t: TabTotal(Total.exact(0), None) for t in tabs}

    client = _client(_world(), monkeypatch)
    serve_review_rail(client.app, monkeypatch)
    monkeypatch.setattr(review_route, 'review_tab_totals', totals)
    monkeypatch.setattr(review_route, 'review_page', page)
    monkeypatch.setattr(review_route, 'review_locate_item', locate)
    monkeypatch.setattr(review_route, 'current_project_id', lambda: uuid.UUID(int=77))
    crop = uuid.UUID(int=1).hex
    for path, extra in (
        ('/review/tabs', {}),
        ('/review/to_label', {}),
        ('/review/to_label/locate', {'crop_id': crop}),
    ):
        got = client.get(BASE + path, params={'geo_bbox': BOX, **extra})
        assert got.status_code == 200, (path, got.text[:300])
    box = GeoBox(west=7, south=46, east=9, north=48)
    assert asked == {'tabs': box, 'page': box, 'locate': box}


def test_geo_bbox_reaches_the_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[ItemFilter] = []

    async def recording(*args: Any, **_kw: Any) -> dict[str, Any]:
        seen.append(next(a for a in args if isinstance(a, ItemFilter)))
        raise ValueError('stop here')

    monkeypatch.setattr('src.routers.curation.stats.class_stats', recording)
    monkeypatch.setattr('src.routers.curation.stats.build_dataset_stats', recording)
    monkeypatch.setattr('src.routers.curation.detections.detections_summary', recording)
    monkeypatch.setattr(
        'src.routers.curation.detections.current_project_id', lambda: uuid.UUID(int=77)
    )
    client = _client(_world(), monkeypatch)
    for path in sorted(STATS_ROUTES):
        got = client.get(BASE + path, params={'geo_bbox': BOX})
        assert got.status_code == 400, (path, got.text[:300])
    assert [f.geo_bbox for f in seen] == [GeoBox(west=7, south=46, east=9, north=48)] * 3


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


@pytest.mark.parametrize('raw', ['1,2;3,4', 'a,b;c,d;e,f', '1,2;3,4;5,95'])
def test_bad_polygon_is_refused_with_the_served_text(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    got = _client(_world(), monkeypatch).get(f'{BASE}/crops', params={'geo_polygon': raw})
    assert got.status_code == 422
    assert 'geo_polygon needs 3 to 64 lon,lat vertices' in got.text


def test_filter_without_join_fails_closed() -> None:
    f = ItemFilter(geo_bbox=GeoBox(west=0, south=0, east=1, north=1))
    with pytest.raises(image_join.ImageJoinMissingError):
        item_filter_clauses(f, embedding=DEFAULT_WRITE_FIELDS)
    joined = item_filter_clauses(
        f,
        embedding=DEFAULT_WRITE_FIELDS,
        image_join=image_join.ImageJoin(image_ids=('x',), truncated=False),
    )
    assert joined == [{'terms': {'image_id': ['x']}}]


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
    client = _client(_world(), monkeypatch)
    got = client.get(
        BASE + '/clusters',
        params={'geo_bbox': BOX, 'cluster_uid': [str(CLUSTER_A), str(CLUSTER_B)]},
    )
    assert got.status_code == 400, got.text[:300]
    assert [(f.geo_bbox, f.cluster_uids) for f in seen] == [
        (GeoBox(west=7, south=46, east=9, north=48), [CLUSTER_A, CLUSTER_B])
    ]


def test_a_reprocess_refuses_image_predicates_and_suggests_nothing_for_them() -> None:
    from pydantic import ValidationError

    from src.services.curation.detections_summary import suggested_embed_request
    from src.services.curation.reprocess_models import ReprocessFilter

    box = GeoBox(west=0, south=0, east=1, north=1)
    with pytest.raises(ValidationError, match='area, location or near-duplicate-group'):
        ReprocessFilter(geo_bbox=box)
    assert suggested_embed_request(ItemFilter(geo_bbox=box)) is None
    assert suggested_embed_request(ItemFilter()) is not None


@pytest.mark.asyncio
async def test_join_stays_inside_the_result_window() -> None:
    """OpenSearch refuses from + size above 10000: the cap probe must not ask for one more."""
    seen: dict[str, Any] = {}

    class _Search:
        async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
            seen.update(body)
            hits = [{'_id': f'i{n}'} for n in range(min(body['size'], 3))]
            return {'hits': {'hits': hits, 'total': {'value': 10_001, 'relation': 'gte'}}}

    ids, truncated = await image_join.joined_image_ids(_Search(), index='images', clauses=[])
    assert seen['size'] <= 10_000
    assert truncated is True
    assert ids == ['i0', 'i1', 'i2']
