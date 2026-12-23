"""Routes the 0.8.0 API cleanup deleted stay deleted (plan 23 card A1; the list is A0's).

A deleted route is in no served route, in neither OpenAPI file, and its method on its path is
not answered by any other route. A1-2 adds its own lines to ``REMOVED``.
"""

from __future__ import annotations

import json
from pathlib import Path

from _full_app import full_openapi
from fastapi.routing import iter_route_contexts

from src.main import app


CONTRACTS = Path(__file__).resolve().parents[2] / 'contracts' / 'openapi'
P = '/curation/projects/{project}'

# The unversioned core paths that had a `/v1` twin (A0 part 1): one prefix is served now.
_TWINNED_CORE_ROUTES: tuple[tuple[str, str], ...] = (
    ('POST', '/analyze'),
    ('POST', '/analyze/batch'),
    ('GET', '/clusters/balance/{index}'),
    ('GET', '/clusters/stats/{index}'),
    ('GET', '/clusters/{index}/{cluster_id}'),
    ('POST', '/detect'),
    ('POST', '/detect/batch'),
    ('POST', '/embed/batch'),
    ('POST', '/embed/boxes'),
    ('POST', '/embed/image'),
    ('POST', '/embed/text'),
    ('POST', '/faces/detect'),
    ('POST', '/faces/identify'),
    ('POST', '/faces/recognize'),
    ('POST', '/faces/search'),
    ('POST', '/faces/verify'),
    ('POST', '/ingest/directory'),
    ('GET', '/ingest/directory/{job_id}'),
    ('POST', '/ingest/directory/{job_id}/cancel'),
    ('GET', '/models/'),
    ('GET', '/models/export/{task_id}'),
    ('GET', '/models/exports'),
    ('POST', '/models/upload'),
    ('DELETE', '/models/{model_name}'),
    ('POST', '/models/{model_name}/export'),
    ('POST', '/models/{model_name}/load'),
    ('GET', '/models/{model_name}/status'),
    ('GET', '/models/{model_name}/suppression'),
    ('PUT', '/models/{model_name}/suppression'),
    ('POST', '/models/{model_name}/test'),
    ('POST', '/models/{model_name}/unload'),
    ('POST', '/ocr/batch'),
    ('POST', '/ocr/predict'),
    ('GET', '/persons'),
    ('GET', '/persons/cluster'),
    ('POST', '/persons/cluster'),
    ('POST', '/persons/merge'),
    ('DELETE', '/persons/{person_id}'),
    ('GET', '/persons/{person_id}'),
    ('PUT', '/persons/{person_id}/name'),
    ('GET', '/query/duplicates'),
    ('GET', '/query/duplicates/stats'),
    ('GET', '/query/duplicates/{group_id}'),
    ('DELETE', '/query/image/{image_id}'),
    ('GET', '/query/image/{image_id}'),
    ('GET', '/query/stats'),
    ('POST', '/search/face'),
    ('POST', '/search/image'),
    ('POST', '/search/object'),
    ('POST', '/search/ocr'),
    ('POST', '/search/text'),
)

REMOVED_V1_TWINS: tuple[tuple[str, str], ...] = tuple(
    (method, f'/v1{path}') for method, path in _TWINNED_CORE_ROUTES
)

# A1-1 (D1, D6, D7, D8 and the object-store presign route of the A0 list).
REMOVED: tuple[tuple[str, str], ...] = (
    *REMOVED_V1_TWINS,
    ('GET', '/connection_pool_info'),
    ('DELETE', f'{P}/crops/{{crop_id}}/label'),
    ('PUT', f'{P}/crops/batch_regions'),
    ('POST', f'{P}/cluster/umap/rebuild'),
    ('POST', f'{P}/ingest/objects/presign'),
    # A1-2: D2 `/health` (an alias of `/ready`) and D3 to D5 (the core `/clusters` routes).
    ('GET', '/health'),
    ('GET', '/clusters/stats/{index}'),
    ('GET', '/clusters/balance/{index}'),
    ('GET', '/clusters/{index}/{cluster_id}'),
)


def _served() -> set[tuple[str, str]]:
    served: set[tuple[str, str]] = set()
    for ctx in iter_route_contexts(app.routes):
        for method in getattr(ctx, 'methods', None) or ():
            if ctx.path:
                served.add((method, ctx.path))
    return served


def _contract_operations() -> set[tuple[str, str]]:
    operations: set[tuple[str, str]] = set()
    for name in ('core.json', 'curation.json'):
        paths = json.loads((CONTRACTS / name).read_text(encoding='utf-8'))['paths']
        for path, item in paths.items():
            operations.update((method.upper(), path) for method in item)
    return operations


def test_the_v1_twin_list_is_the_47_paths_of_a0() -> None:
    assert len({path for _method, path in REMOVED_V1_TWINS}) == 47
    assert len(REMOVED_V1_TWINS) == 51


def test_a_removed_route_is_not_served() -> None:
    served = _served()
    assert sorted(set(REMOVED) & served) == []


def test_a_removed_route_is_in_neither_openapi_file() -> None:
    assert sorted(set(REMOVED) & _contract_operations()) == []


def test_no_path_is_served_under_the_v1_prefix() -> None:
    assert sorted(path for _method, path in _served() if path.startswith('/v1/')) == []


def test_ocr_batch_has_no_max_workers_parameter() -> None:
    parameters = full_openapi()['paths']['/ocr/batch']['post'].get('parameters', [])
    assert [p['name'] for p in parameters if p['name'] == 'max_workers'] == []
