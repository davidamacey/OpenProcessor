"""Live: ExifTool capture and the map, end to end, under each location policy.

The images enter through ``POST .../ingest/image`` (the engine reads their EXIF, the project's
``location_policy`` decides what of the position is kept, and the photo row and its capture row go in
one transaction); the capture data is read back from ``photo_capture`` through ``psql``. Then the
policy is tightened and the location purge rewrites the stored rows (``source_backfill``'s
``location_purge`` step).

The pictures are generated solid-colour JPEGs (no photograph, no private data). The tags are
written on the host with PyExifTool's ``set_tags`` (https://sylikc.github.io/pyexiftool/); tag
names and the ``-n`` numeric form follow https://exiftool.org/TagNames/EXIF.html and
https://exiftool.org/TagNames/GPS.html (``GPSLatitudeRef``/``GPSLongitudeRef`` carry the sign, the
number is the magnitude). Order is load-bearing: the policy is switched ``store`` ->
``store_coarse`` -> ``drop`` on one project.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from exiftool import ExifToolHelper
from PIL import Image

from ._compose import psql
from ._ingest_support import IngestProject, ingest_project
from .conftest import wait_job, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


pytestmark = pytest.mark.live

# A deleted slug is retired for good, so each run takes a fresh one.
STEM = 'capmap'

LATITUDE, LONGITUDE = 40.689247, -74.044502
COARSE = (40.69, -74.04)
TAKEN = '2021-06-05T14:22:11'
MAKE, MODEL = 'OpenProcessorCam', 'Harness-1'
ZOOM = 10


def _write_jpeg(path: Path, tags: dict[str, Any] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (96, 96), (30, 120, 200)).save(path, format='JPEG', quality=80)
    if tags:
        with ExifToolHelper() as et:
            et.set_tags(str(path), tags, params=['-overwrite_original', '-n'])


def _purged(project: IngestProject, api: Any, job_id: str) -> None:
    """The purge job ran to ``completed``; a failure shows the job as served (its ``error``) and its row."""
    job = wait_job(api, job_id, timeout=120.0, prefix=project.prefix)
    if job['status'] != 'completed':
        row = psql(f"SELECT row_to_json(j) FROM jobs j WHERE j.id = '{job_id}'::uuid")
        pytest.fail(f'the location purge ended {job["status"]!r}\njob: {job}\nrow: {row}')


def _capture(project: IngestProject, image_id: str) -> dict[str, Any]:
    """The photo's ``photo_capture`` row as a JSON object ({} when it has none)."""
    row = psql(
        'SELECT row_to_json(c) FROM photo_capture c JOIN photos p USING (photo_key) '
        'JOIN projects pr ON pr.id = p.project_id '
        f"WHERE pr.slug = '{project.slug}' AND p.image_id = '{image_id}'::uuid"
    )
    return json.loads(row) if row else {}


def _cells(api: Any, prefix: str) -> list[dict[str, Any]]:
    resp = api.get(f'{prefix}/map/cells', params={'zoom': ZOOM})
    assert resp.status_code == 200, resp.text
    assert resp.headers['content-type'].startswith('application/geo+json')
    body = resp.json()
    assert body['type'] == 'FeatureCollection'
    return body['features']


def _set_policy(api: Any, prefix: str, policy: str) -> dict[str, Any]:
    current = api.get(f'{prefix}/location_policy')
    assert current.status_code == 200, current.text
    resp = api.put(
        f'{prefix}/location_policy',
        json={'location_policy': policy, 'expected_revision': current.json()['revision']},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _ingest(api: Any, prefix: str, path: str) -> str:
    resp = api.post(f'{prefix}/ingest/image', json={'path': path, 'source': 'capture_map_live'})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['status'] == 'success', body
    return body['image_id']


@pytest.fixture(scope='module')
def capture_project(api: Any, seeded: dict[str, Any]) -> Iterator[dict[str, Any]]:
    with ingest_project(api, STEM) as project:
        paths = {'gps': project.host_dir / 'gps.jpg', 'plain': project.host_dir / 'plain.jpg'}
        _write_jpeg(
            paths['gps'],
            {
                'EXIF:DateTimeOriginal': TAKEN.replace('-', ':').replace('T', ' '),
                'EXIF:OffsetTimeOriginal': '+00:00',
                'EXIF:Make': MAKE,
                'EXIF:Model': MODEL,
                'EXIF:GPSLatitudeRef': 'N',
                'EXIF:GPSLatitude': abs(LATITUDE),
                'EXIF:GPSLongitudeRef': 'W',
                'EXIF:GPSLongitude': abs(LONGITUDE),
            },
        )
        _write_jpeg(paths['plain'], None)
        ids = {
            name: _ingest(api, project.prefix, f'{project.container_dir}/{path.name}')
            for name, path in paths.items()
        }
        yield {'project': project, 'ids': ids}


def test_ingest_stored_a_capture_row_for_both_files(capture_project: dict[str, Any]) -> None:
    project = capture_project['project']
    assert all(_capture(project, i) for i in capture_project['ids'].values())


def test_gps_image_stores_time_camera_and_exact_location(capture_project: dict[str, Any]) -> None:
    block = _capture(capture_project['project'], capture_project['ids']['gps'])
    assert block['exif_status'] == 'ok'
    assert block['taken_local'] == TAKEN
    assert block['taken_utc'] == TAKEN
    assert block['camera_make'] == MAKE
    assert block['camera_model'] == MODEL
    assert block['has_location'] is True
    assert block['location_precision'] == 'exact'
    assert block['lat'] == pytest.approx(LATITUDE, abs=1e-4)
    assert block['lon'] == pytest.approx(LONGITUDE, abs=1e-4)


def test_image_without_gps_has_no_location(capture_project: dict[str, Any]) -> None:
    block = _capture(capture_project['project'], capture_project['ids']['plain'])
    assert block['exif_status'] in ('absent', 'ok')
    assert block['has_location'] is False
    assert block['lat'] is None
    assert block['camera_make'] is None


def _bounds_param(feature: dict[str, Any]) -> str:
    b = feature['properties']['bounds']
    return f'{b["west"]},{b["south"]},{b["east"]},{b["north"]}'


def _image_ids(api: Any, prefix: str, **params: Any) -> list[str]:
    resp = api.get(f'{prefix}/images', params=params)
    assert resp.status_code == 200, resp.text
    return [card['image_id'] for card in resp.json()['items']]


def test_map_serves_the_gps_point_and_only_it(api: Any, capture_project: dict[str, Any]) -> None:
    prefix, gps = capture_project['project'].prefix, capture_project['ids']['gps']
    meta = api.get(f'{prefix}/map')
    assert meta.status_code == 200, meta.text
    assert meta.json()['available'] is True
    assert meta.json()['location_policy'] == 'store'
    assert meta.json()['n_located'] == 1

    (feature,) = _cells(api, prefix)
    lon, lat = feature['geometry']['coordinates']
    assert (lat, lon) == pytest.approx((LATITUDE, LONGITUDE), abs=1e-3)
    assert feature['properties']['count'] == 1

    assert _image_ids(api, prefix, geo_bbox=_bounds_param(feature)) == [gps]


def test_area_filters_on_images_and_crops(api: Any, capture_project: dict[str, Any]) -> None:
    prefix = capture_project['project'].prefix
    gps, plain = capture_project['ids']['gps'], capture_project['ids']['plain']
    around = f'{LONGITUDE - 0.01},{LATITUDE - 0.01},{LONGITUDE + 0.01},{LATITUDE + 0.01}'
    elsewhere = '10,10,11,11'
    assert _image_ids(api, prefix, geo_bbox=around) == [gps]
    assert _image_ids(api, prefix, geo_bbox=elsewhere) == []
    ring = ';'.join(
        f'{LONGITUDE + dx},{LATITUDE + dy}' for dx, dy in ((-0.01, -0.01), (0.01, -0.01), (0, 0.01))
    )
    assert _image_ids(api, prefix, geo_polygon=ring) == [gps]
    assert _image_ids(api, prefix, has_location='true') == [gps]
    assert _image_ids(api, prefix, has_location='false') == [plain]

    # The harness detector found objects on the located photo: the area filter takes the item join.
    crops = api.get(f'{prefix}/crops', params={'geo_bbox': around})
    assert crops.status_code == 200, crops.text
    assert crops.json()['total'] >= 1
    assert api.get(f'{prefix}/crops', params={'geo_bbox': elsewhere}).json()['total'] == 0

    meta = api.get(f'{prefix}/map').json()
    assert meta['n_located'] == 1
    assert meta['n_without_location'] == 1
    assert meta['bounds'] is not None
    # A single-photo pin names its image only at the deepest zoom, where cells are finest.
    deepest = api.get(f'{prefix}/map/cells', params={'zoom': meta['max_zoom']}).json()
    (feature,) = deepest['features']
    assert feature['properties']['image_id'] == gps


def test_store_coarse_rounds_the_stored_point(api: Any, capture_project: dict[str, Any]) -> None:
    project = capture_project['project']
    purge = _set_policy(api, project.prefix, 'store_coarse')['purge_job_id']
    assert purge, 'a stricter policy starts the purge'
    _purged(project, api, purge)

    block = _capture(project, capture_project['ids']['gps'])
    assert block['location_precision'] == 'coarse'
    assert (block['lat'], block['lon']) == pytest.approx(COARSE)

    def served() -> list[dict[str, Any]]:
        # The API may serve the previous policy until its policy cache expires.
        if api.get(f'{project.prefix}/map').json()['location_policy'] != 'store_coarse':
            return []
        return _cells(api, project.prefix)

    (feature,) = wait_until(served, timeout=30)
    lon, lat = feature['geometry']['coordinates']
    assert (lat, lon) == pytest.approx(COARSE, abs=0.011)


def test_drop_removes_the_point_everywhere(api: Any, capture_project: dict[str, Any]) -> None:
    project = capture_project['project']
    purge = _set_policy(api, project.prefix, 'drop')['purge_job_id']
    assert purge
    _purged(project, api, purge)

    block = _capture(project, capture_project['ids']['gps'])
    assert block['lat'] is None
    assert block['camera_make'] == MAKE, 'drop clears coordinates only, not the camera'

    def gone() -> bool:
        return api.get(f'{project.prefix}/map').json()['available'] is False

    assert wait_until(gone, timeout=30)
    assert _cells(api, project.prefix) == []
