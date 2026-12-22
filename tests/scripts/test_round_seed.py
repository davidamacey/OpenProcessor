"""The seed of the round's fresh install (`scripts/test/lib/round_seed.py`, `round_seed_workspace.py`): the folder
it writes, the documents it makes in the library and the workspace and the check of what the browser tests will
find.

No stack: a fake of the API records the calls, and every body sent is held against the request schema of
`contracts/openapi/curation.json`, so a body the product would refuse fails here."""

from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import re
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from src.services.curation.reprocess_models import ReprocessRequest


REPO = Path(__file__).resolve().parents[2]
CONTRACT = json.loads((REPO / 'contracts' / 'openapi' / 'curation.json').read_text())
SCHEMAS = CONTRACT['components']['schemas']
_SPEC = importlib.util.spec_from_file_location(
    'round_seed', REPO / 'scripts' / 'test' / 'lib' / 'round_seed.py'
)
assert _SPEC is not None
assert _SPEC.loader is not None
seed = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(seed)

LIB = '/curation/projects/lib'
WS = '/curation/projects/ws'
IDS = [f'{n:032x}' for n in range(1, 25)]
PLATE_ID = IDS[3]


def request_schema(path: str, method: str = 'post') -> dict[str, Any]:
    """The JSON request schema of the `method` route `path` is an instance of."""
    for template, ops in CONTRACT['paths'].items():
        pattern = re.sub(r'\{[^}]+\}', '[^/]+', template)
        if method in ops and re.fullmatch(pattern, path):
            schema: dict[str, Any] = ops[method]['requestBody']['content']['application/json'][
                'schema'
            ]
            return schema
    raise AssertionError(f'no {method} route of the contract matches {path}')


def problems(value: Any, schema: dict[str, Any], where: str = 'body') -> list[str]:
    """Keys the schema does not know, required keys that are missing and enum values off the list."""
    if '$ref' in schema:
        return problems(value, SCHEMAS[schema['$ref'].rsplit('/', 1)[1]], where)
    if 'anyOf' in schema:
        tries = [problems(value, option, where) for option in schema['anyOf']]
        return [] if any(not t for t in tries) else [f'{where}: matches no option']
    if 'enum' in schema and value not in schema['enum']:
        return [f'{where}: {value!r} is not one of {schema["enum"]}']
    if 'properties' not in schema:
        return []
    if not isinstance(value, dict):
        return [f'{where}: not an object']
    known = schema['properties']
    found = [f'{where}.{k}: not in the contract' for k in value if k not in known]
    found += [f'{where}.{k}: required' for k in schema.get('required', []) if k not in value]
    for key, item in value.items():
        if key in known:
            found += problems(item, known[key], f'{where}.{key}')
    return found


class FakeApi:
    """A loaded install: lists that start empty, acts that answer as the contract says."""

    def __init__(
        self, *, fail: str = '', shared: bool = False, active: str | None = None, held: bool = False
    ) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.fail = fail
        self.shared = shared
        self.active = active
        self.held = held  # the workspace holds every photo a send names already
        self.albums: list[dict[str, str]] = []

    def get(self, path: str) -> Any:
        if 'timeline/buckets' in path:
            return {'buckets': [{'key': 'none', 'count': 0}, {'key': '2024-06', 'count': 24}]}
        if 'timeline/photos' in path:
            limit = int(path.rsplit('limit=', 1)[1])
            return {'photos': [{'image_id': i} for i in IDS[:limit]]}
        if '/jobs/' in path:
            return {'status': 'completed'}
        if path == f'{WS}/map' and self.sent():
            return {'available': not self.held}
        if path.startswith(f'{WS}/review/regions?') and self.sent():
            return {'items': [{'crop_id': 'c1', 'region_rejection_reason': 'human'}]}
        if path == '/curation/shared':
            return {'albums': [{'share_id': 's'}] if self.shared else []}
        if path == '/curation/shared/partners':
            return {'partners': [{'partner_id': 'p'}] if self.shared else []}
        return self.documents(path)

    def sent(self) -> bool:
        return any(path.endswith('/send_to_project') for path, _body in self.posts)

    def documents(self, path: str) -> Any:
        if '/library/albums?' in path:
            return {'albums': self.albums}
        if path.endswith('/region_profiles/active'):
            return {'active': {'name': self.active, 'revision': None, 'display_name': None}}
        if path.endswith('/plate_text'):
            return {'image_id': PLATE_ID, 'readings': [], 'hidden': False}
        if '/library/photos/' in path:
            image_id = path.rsplit('/', 1)[1]
            name = seed.PLATE_FILE if image_id == PLATE_ID else f'{image_id}.jpg'
            return {'image_id': image_id, 'file_name': name}
        return {}

    def post(self, path: str, body: dict[str, Any] | None = None) -> Any:
        self.posts.append((path, body or {}))
        if self.fail and path.endswith(self.fail):
            raise seed.ApiError(409, 'POST', path, 'refused')
        if path.endswith('/library/albums'):
            self.albums.append({'album_id': 'alb-1', 'title': (body or {})['title']})
            return {'album_id': 'alb-1'}
        if path.endswith(('/rebuild', '/build')):
            return {'id': 'job-1'}
        if path.endswith('/library/prints'):
            return {'print_id': 'prn-1', 'job_id': 'job-2'}
        if path.endswith('/send_to_project'):
            sent = 0 if self.held else 24
            left_out = {'n_left_out_by_rules': 0, 'n_left_out_trashed': 0}
            return {'job_id': 'job-3' if sent else None, 'n_photos': sent, **left_out}
        return {'job_id': None}

    def wait_event(self, _path: str, _wait_s: float) -> bool:
        return True


def sent_routes(api: FakeApi, prefix: str) -> list[str]:
    return [path.removeprefix(prefix) for path, _body in api.posts]


def assert_contract_bodies(api: FakeApi) -> None:
    for path, body in api.posts:
        assert problems(body, request_schema(path)) == [], path


def write_photos(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_bytes(b'\xff\xd8' + name.encode())


def test_the_folder_takes_the_last_photos_of_the_set_the_plate_photo_and_a_track(
    tmp_path: Path,
) -> None:
    """The acceptance run fills the workspace with the set's first photos; the library's must be new there."""
    photos, out = tmp_path / 'coco', tmp_path / 'seed'
    write_photos(photos, ['b.jpg', 'a.JPG', 'c.jpeg', 'notes.txt', seed.PLATE_FILE])
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'clip')
    report = seed.build_folder(out, photos, 2, [clip])
    assert report == {'photos': 3, 'clips': 1, 'faces': 0, 'tracks': 1}
    library = sorted(p.name for p in (out / 'library').iterdir() if p.is_file())
    assert library == sorted(['b.jpg', 'c.jpeg', seed.PLATE_FILE])
    assert (out / 'clips' / 'clip.mp4').read_bytes() == b'clip'
    track = (out / 'library' / 'tracks' / seed.TRACK_FILE).read_text()
    assert track.count('<trkpt ') == seed.TRACK_POINTS
    assert '<gpx version="1.1"' in track
    assert seed.build_folder(out, photos, 2, [clip]) == report
    with pytest.raises(seed.SeedError, match='holds no photo'):
        seed.build_folder(out, tmp_path, 2, [])
    with pytest.raises(seed.SeedError, match='no such clip'):
        seed.build_folder(out, photos, 2, [tmp_path / 'missing.mp4'])


def test_each_library_photo_carries_the_seed_place_in_its_file(tmp_path: Path) -> None:
    """A send copies what a photo's file holds, not a place set in the library: without this the workspace
    gets no map (COCO photos carry no position). The picture itself is not re-encoded."""
    photos, out = tmp_path / 'coco', tmp_path / 'seed'
    photos.mkdir()
    Image.new('RGB', (32, 24), (10, 200, 30)).save(photos / 'a.jpg')
    seed.build_folder(out, photos, 1, [])
    with Image.open(out / 'library' / 'a.jpg') as copy, Image.open(photos / 'a.jpg') as original:
        gps = copy.getexif().get_ifd(0x8825)
        assert copy.tobytes() == original.tobytes()
    degrees = [d + m / 60 + sec / 3600 for d, m, sec in (gps[2], gps[4])]
    assert (gps[1], gps[3]) == ('N', 'W')
    assert degrees == pytest.approx([seed.PLACE['lat'], -seed.PLACE['lon']], abs=1e-5)


def test_the_track_is_a_gpx_file_the_product_reads_as_one_segment() -> None:
    from src.domain.gps_track import parse_gpx

    _creator, segments = parse_gpx(seed.track_gpx().encode(), max_bytes=1 << 20)
    assert [len(s) for s in segments] == [seed.TRACK_POINTS]


def test_the_faces_are_the_public_domain_photos_of_the_person_with_most_of_them(
    tmp_path: Path,
) -> None:
    faces, out = tmp_path / 'faces', tmp_path / 'seed'
    rows = [('ana', f'a{i}', 'Public domain') for i in range(10)]
    rows += [('bo', f'b{i}', 'CC0') for i in range(12)]
    rows += [('cy', f'c{i}', 'CC BY 2.0') for i in range(20)]
    lines = []
    for person, name, licence in rows:
        path = f'images/{person}/{name}.jpg'
        (faces / 'images' / person).mkdir(parents=True, exist_ok=True)
        (faces / path).write_bytes(name.encode())
        lines.append(json.dumps({'identity': person, 'path': path, 'licence': licence}))
    (faces / 'labels.jsonl').write_text('\n'.join(lines))
    write_photos(tmp_path / 'coco', ['a.jpg'])
    report = seed.build_folder(out, tmp_path / 'coco', 1, [], faces)
    assert report['faces'] == seed.FACE_PHOTOS
    people = sorted(p.name for p in (out / 'library' / 'people').iterdir())
    assert people == sorted(f'b{i}.jpg' for i in range(12))[: seed.FACE_PHOTOS]
    (faces / 'labels.jsonl').write_text(lines[-1])
    with pytest.raises(seed.SeedError, match='no public-domain photo'):
        seed.face_photos(faces)


def test_the_seeded_times_make_one_event_that_stands_out_and_is_big_enough_for_a_memory() -> None:
    """Run through the product's own segmenter and standout rule: the evening is one notable event of two
    days with enough photos for an event memory, the short days are events of their own."""
    from src.domain.event_standout import EventFacts, listed_keys, standouts
    from src.domain.library_events import Shot, segment
    from src.schemas.curation.memories_profile import MemoriesProfileBody

    profile = MemoriesProfileBody()
    times = [dt.datetime.fromisoformat(t) for t in seed.moment_times(seed.SEED_PHOTOS)]
    assert len(set(times)) == seed.SEED_PHOTOS
    shots = [
        Shot(i, t.replace(tzinfo=dt.UTC), t, seed.PLACE['lat'], seed.PLACE['lon'])
        for i, t in enumerate(times)
    ]
    found = segment(shots).events
    assert [len(e.photo_keys) for e in found] == [seed.EVENING_PHOTOS] + [seed.SHORT_DAY_PHOTOS] * 4
    facts = [
        EventFacts(n, 'event', e.start_local, e.end_local, len(e.photo_keys))
        for n, e in enumerate(found)
    ]
    judged = standouts(facts, profile.standout)
    assert listed_keys(facts, judged, profile.minimums.event_moments) == [0]
    assert found[0].end_local.date() > found[0].start_local.date()
    assert len(found[0].photo_keys) >= profile.minimums.event_photos
    assert seed.moment_times(3) == seed.moment_times(seed.SEED_PHOTOS)[:3]


def test_every_body_the_owner_sends_in_the_library_follows_the_contract() -> None:
    api = FakeApi()
    ids = seed.photo_ids(api, LIB, seed.SEED_PHOTOS)
    assert ids == IDS
    report = seed.run_steps(seed.owner_steps(api, LIB, ids, 5.0))
    assert set(report.values()) == {'ok'}, report
    assert list(report) == [
        'place', 'capture_time', 'album', 'stack', 'exclusion_rule', 'smart_album', 'share_link',
        'plate_reading',
    ]  # fmt: skip
    assert sent_routes(api, LIB) == [
        '/library/media/location', *['/library/media/capture_time'] * len(IDS), '/library/albums',
        '/library/albums/alb-1/photos', '/library/stacks', '/library/exclusions',
        '/library/smart_albums', '/library/shares/links', f'/library/photos/{PLATE_ID}/plate_text',
    ]  # fmt: skip
    times = [b for p, b in api.posts if p.endswith('/capture_time')]
    assert [b['selection']['media_ids'] for b in times] == [[i] for i in IDS]
    assert [b['set_taken_local'] for b in times] == seed.moment_times(len(IDS))
    assert api.posts[-1][1] == {'bbox_norm': list(seed.PLATE_BOX), 'text': seed.PLATE_TEXT}
    assert_contract_bodies(api)


def test_the_builds_run_after_the_acts_and_the_album_is_laid_out_as_a_contact_sheet() -> None:
    api = FakeApi()
    api.albums.append({'album_id': 'alb-1', 'title': seed.ALBUM_TITLE})
    report = seed.run_steps(seed.build_steps(api, LIB, 5.0))
    assert report == {'events': 'ok', 'meanings': 'ok', 'memories': 'ok', 'print': 'ok'}
    assert sent_routes(api, LIB) == [
        '/library/events/rebuild', '/library/meanings/build', '/library/memories/build',
        '/library/prints',
    ]  # fmt: skip
    assert api.posts[-1][1]['source'] == {'album_id': 'alb-1'}
    assert_contract_bodies(api)
    empty = FakeApi()
    assert seed.run_steps(seed.build_steps(empty, LIB, 5.0))['print'].startswith('SeedError')


def test_the_workspace_gets_its_documents_and_a_served_region_profile_before_the_photos() -> None:
    api = FakeApi()
    steps = seed.document_steps(api, 'lib', 'ws', IDS, 5.0)
    names = [name for name, _step in steps]
    assert names[:3] == ['open_vocab', 'ingest_profile', 'region_profile']
    assert names.index('send_to_workspace') < names.index('events')
    assert names.index('place') < names.index('send_to_workspace')
    report = seed.run_steps(steps)
    assert set(report.values()) == {'ok'}, report
    ws = sent_routes(api, WS)[:4]
    assert ws == [
        '/open_vocab', '/ingest_profiles', '/region_profiles', '/region_profiles/gate-region/activate'
    ]  # fmt: skip
    activate = api.posts[3][1]
    assert activate == {'expected_active': {'name': None, 'revision': None, 'display_name': None}}
    send = next(b for p, b in api.posts if p.endswith('/send_to_project'))
    assert send == {'selection': {'image_ids': IDS}, 'target': {'slug': 'ws'}}
    assert names.index('send_to_workspace') < names.index('rejected_region') < names.index('events')
    assert not any(
        p.endswith('/reprocess') for p, _b in api.posts
    )  # a region reads rejected already
    assert_contract_bodies(api)


def test_a_send_that_leaves_the_workspace_without_a_map_fails_naming_the_duplicates() -> None:
    api = FakeApi(held=True)
    report = seed.run_steps(seed.document_steps(api, 'lib', 'ws', IDS, 5.0))
    assert report['send_to_workspace'].startswith('RuntimeError: the workspace serves no map')
    assert '24 of the 24 photos' in report['send_to_workspace']


class RegionApi(FakeApi):
    """A workspace whose items a send brought: the region worker is done after `busy` reads of the drain."""

    def __init__(
        self,
        *,
        verifier: bool = False,
        boxes: bool = True,
        sticks: bool = True,
        busy: int = 2,
        empty_first: bool = False,
    ) -> None:
        super().__init__()
        self.verifier, self.boxes, self.sticks, self.busy = verifier, boxes, sticks, busy
        #: items the stage left without any box (no detector for them): `boxed` says which have one
        self.empty_first, self.boxed = empty_first, set() if empty_first else {'c7'}
        self.puts: list[tuple[str, dict[str, Any]]] = []
        self.rejected, self.drain_reads = False, 0
        self.patches: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str) -> Any:
        if path == f'{WS}/review/regions?region_status=verify_rejected&limit=50':
            row = {'crop_id': 'c1', 'region_rejection_reason': 'human'}
            return {'items': [row] if self.rejected else []}
        if path == f'{WS}/ingest/region_drain':
            assert any(p == f'{WS}/reprocess' for p, _b in self.posts)
            self.drain_reads += 1
            done = self.drain_reads > self.busy
            self.rejected = self.rejected or (done and self.verifier)
            return {'drained': done}
        if path.startswith(f'{WS}/regions?'):
            assert self.drain_reads > self.busy  # the worker's pass is over
            if 'box_state' in path or not self.boxes:
                return {'items': []}
            boxes = [{'box_id': 'b1'}] if 'c7' in self.boxed else []
            return {'items': [{'crop_id': 'c7', 'region_boxes': boxes}]}
        return super().get(path)

    def request(self, method: str, path: str, body: dict[str, Any]) -> Any:
        crop = path.split('/crops/')[1].split('/', maxsplit=1)[0]
        if method == 'PUT':
            self.puts.append((path, body))
            self.boxed.add(crop)
            return {}
        assert method == 'PATCH'
        self.patches.append((path, body))
        # as the API: a rejection's reason is kept on a box, so an item without one reads no reason
        self.rejected = self.sticks and crop in self.boxed
        return {}


def region_report(api: RegionApi, timeout_s: float = 5.0) -> str:
    steps = dict(seed.document_steps(api, 'lib', 'ws', IDS, timeout_s))
    return seed.run_steps([('rejected_region', steps['rejected_region'])])['rejected_region']


def test_the_seed_runs_the_region_stage_over_the_sent_items_and_keeps_the_verifiers_verdict() -> (
    None
):
    api = RegionApi(verifier=True)
    assert region_report(api) == 'ok'
    body = {'targets': {'filter': {'missing_status': True}}, 'scopes': ['region'], 'dry_run': False}
    assert api.posts == [(f'{WS}/reprocess', body)]
    ReprocessRequest.model_validate(body)
    assert_contract_bodies(api)
    assert api.drain_reads == 3
    assert api.patches == []


def test_when_the_verifier_rejects_nothing_the_seed_rejects_one_region_as_a_person() -> None:
    api = RegionApi()
    assert region_report(api) == 'ok'
    ((path, body),) = api.patches
    assert path == f'{WS}/crops/c7/region_meta'
    assert body == {'region_status': 'verify_rejected', 'region_rejection_reason': 'human'}
    assert problems(body, request_schema(path, 'patch')) == []


def test_when_no_item_has_a_box_the_seed_draws_one_and_rejects_it() -> None:
    api = RegionApi(empty_first=True)
    assert region_report(api) == 'ok'
    ((path, body),) = api.puts
    assert path == f'{WS}/crops/c7/regions'
    assert body == {'boxes': [{'bbox_norm': [0.25, 0.25, 0.75, 0.75]}], 'frame': 'parent'}
    assert problems(body, request_schema(path, 'put')) == []
    assert [p for p, _b in api.patches] == [f'{WS}/crops/c7/region_meta']


@pytest.mark.parametrize(
    ('api', 'timeout_s', 'reason'),
    [
        (RegionApi(boxes=False), 5.0, 'no item to reject'),
        (RegionApi(sticks=False), 5.0, 'does not read as verify_rejected'),
        (RegionApi(busy=10**9), 0.0, 'the region stage is still working'),
    ],
)
def test_a_rejected_region_the_seed_cannot_get_fails_the_step(
    api: RegionApi, timeout_s: float, reason: str
) -> None:
    assert reason in region_report(api, timeout_s)


def test_a_workspace_that_serves_a_region_profile_keeps_it() -> None:
    api = FakeApi(active='their-profile')
    seed.run_steps(seed.workspace.workspace_steps(api, WS, seed.live_seeds))
    assert not any(p.endswith('/activate') for p, _b in api.posts)


def test_a_refused_document_is_reported_with_the_servers_answer() -> None:
    api = FakeApi(fail='/ingest_profiles')
    report = seed.run_steps(seed.workspace.workspace_steps(api, WS, seed.live_seeds))
    assert report['ingest_profile'].startswith('RuntimeError: creating the ingest profile')
    assert report['open_vocab'] == report['region_profile'] == 'ok'


def test_the_plate_is_read_once_and_a_library_without_its_photo_says_so() -> None:
    class Read(FakeApi):
        def get(self, path: str) -> Any:
            if path.endswith('/plate_text'):
                return {'readings': [{'text': seed.PLATE_TEXT}]}
            return super().get(path)

    api = Read()
    steps = dict(seed.owner_steps(api, LIB, IDS, 5.0))
    steps['plate_reading']()
    assert not any(p.endswith('/plate_text') for p, _b in api.posts)

    class NoPlate(FakeApi):
        def get(self, path: str) -> Any:
            if '/library/photos/' in path and not path.endswith('/plate_text'):
                return {'file_name': 'other.jpg'}
            return super().get(path)

    steps = dict(seed.owner_steps(NoPlate(), LIB, IDS, 5.0))
    with pytest.raises(seed.SeedError, match=r'no photo 000000018837\.jpg'):
        steps['plate_reading']()


def test_a_step_the_product_refuses_is_reported_and_the_others_still_run() -> None:
    api = FakeApi(fail='/library/stacks')
    report = seed.run_steps(seed.owner_steps(api, LIB, IDS, 5.0))
    assert report['stack'].startswith('ApiError: POST')
    assert [name for name, result in report.items() if result != 'ok'] == ['stack']


def test_a_job_that_does_not_complete_fails_its_step() -> None:
    class Failing(FakeApi):
        def get(self, path: str) -> Any:
            return {'status': 'failed'} if '/jobs/' in path else super().get(path)

    report = seed.run_steps(seed.build_steps(Failing(), LIB, 5.0))
    assert report['events'] == 'SeedError: job job-1 ended failed'


def refused(*_args: Any, **_kwargs: Any) -> Any:
    raise urllib.error.URLError(ConnectionRefusedError(111, 'Connection refused'))


def closed_at_once(*_args: Any, **_kwargs: Any) -> Any:
    return io.BytesIO(b'')


@pytest.mark.parametrize('stream', [refused, closed_at_once])
def test_a_job_wait_over_a_dead_event_stream_does_not_spin(
    monkeypatch: pytest.MonkeyPatch, stream: Any
) -> None:
    now = [0.0]

    def monotonic() -> float:
        now[0] += 0.001  # a loop that never sleeps still moves on, so this test ends
        return now[0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    clock = SimpleNamespace(monotonic=monotonic, sleep=sleep)
    live_api = sys.modules['ch4_live_api']
    monkeypatch.setattr(live_api, 'time', clock)
    monkeypatch.setattr(seed, 'time', clock)
    monkeypatch.setattr(live_api.urllib.request, 'urlopen', stream)

    api = seed.LiveApi('http://127.0.0.1:1')
    reads: list[str] = []

    def running(path: str) -> dict[str, str]:
        reads.append(path)
        return {'status': 'running'}

    monkeypatch.setattr(api, 'get', running)
    with pytest.raises(seed.SeedError, match='still running after 10 s'):
        seed.wait_job(api, LIB, 'job-1', 10.0)
    assert len(reads) <= 10 / 2 + 1


class Sweep:
    """The route resolver as `check` uses it: one route, unresolved for `reason` while `filled` is false."""

    VIDEO_PAGE_ROUTE = '/video'
    LIBRARY_ENV = 'LIB_ENV'
    WORKSPACE_ENV = 'WS_ENV'

    class LiveRoutesError(Exception):
        pass

    def __init__(self, reason: str = '', unlisted: str = '') -> None:
        self.reason, self.unlisted = reason, unlisted
        self.filled: Any = lambda: not reason

    def sweep_routes(self) -> list[str]:
        return ['/a']

    def resolve_live(self, _url: str, _routes: list[str], _env: dict[str, str]) -> list[Any]:
        if self.unlisted:
            raise self.LiveRoutesError(self.unlisted)
        return [SimpleNamespace(pattern='/a', resolved=self.filled(), reason=self.reason)]


class CheckApi(FakeApi):
    """A seeded install: every data probe answers, and `busy` reads of the jobs list show a running job."""

    def __init__(self, *, busy: int = 0, profile: bool = True) -> None:
        super().__init__()
        self.busy, self.profile, self.job_reads = busy, profile, 0

    def get(self, path: str) -> Any:
        if '/jobs?' in path:
            assert 'status=queued' in path
            assert 'status=running' in path
            self.job_reads += 1
            return {'items': [{'id': 'j'}] if self.job_reads <= self.busy else []}
        if path.endswith('/health'):
            return {'region_profile': {'region_class_name': 'wheel'} if self.profile else None}
        rows = [{'region_rejection_reason': 'human'}]
        full = {'videos': [1], 'available': True, 'total': 1, 'items': rows}
        return {**full, 'clusters': {'cluster_count': 1}}


def run_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sweep: Sweep, api: CheckApi
) -> tuple[int, dict[str, Any], list[float]]:
    """`round_seed.py check --wait 600` on a fake clock: its exit code, report and the pauses it made."""
    now, pauses = [0.0], []

    def sleep(seconds: float) -> None:
        pauses.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(seed, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(seed, 'load_live_routes', lambda: sweep)
    monkeypatch.setattr(seed, 'LiveApi', lambda *_args, **_kwargs: api)
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'a1' * 32)
    code = seed.main(
        ['check', '--api', 'http://127.0.0.1:1', '--library', 'lib', '--workspace', 'ws']
    )
    return code, json.loads(capsys.readouterr().out), pauses


@pytest.mark.parametrize(
    ('sweep', 'api', 'line'),
    [
        (Sweep('reading its id failed: HTTP Error 502: Bad Gateway (lib)'), CheckApi(busy=99),
         '502'),
        (Sweep('no id source is defined for /x/[y]'), CheckApi(busy=99), 'no id source'),
        (Sweep(unlisted="project 'lib' is not in GET /curation/projects"), CheckApi(busy=99),
         'is not in GET'),
        (Sweep(), CheckApi(busy=99, profile=False), 'serves no region profile'),
    ],
)  # fmt: skip
def test_the_check_ends_at_once_on_a_gap_no_wait_can_fill(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sweep: Sweep,
    api: CheckApi,
    line: str,
) -> None:
    code, report, pauses = run_check(monkeypatch, capsys, sweep, api)
    assert code == 1
    assert line in json.dumps(report)
    assert pauses == []


def test_the_check_waits_for_an_empty_list_only_while_a_job_is_active(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep = Sweep('the list the screen reads is empty')
    idle = CheckApi()
    code, report, pauses = run_check(monkeypatch, capsys, sweep, idle)
    assert (code, pauses) == (1, [])
    assert idle.job_reads == 2  # the library and the workspace were both asked
    assert report['missing_routes'] == ['/a: the list the screen reads is empty']

    api = CheckApi(busy=4)
    sweep.filled = lambda: api.job_reads > 2  # the list fills while the job still runs
    code, report, pauses = run_check(monkeypatch, capsys, sweep, api)
    assert (code, len(pauses)) == (0, 2)
    assert report == {'missing_routes': [], 'missing_data': []}


def test_required_faces_fail_the_folder_step_when_no_person_has_three_photos(
    tmp_path: Path,
) -> None:
    faces, photos = tmp_path / 'faces', tmp_path / 'coco'
    write_photos(photos, ['a.jpg'])
    rows = [('ana', 'a1'), ('ana', 'a2'), ('bo', 'b1')]
    lines = []
    for person, name in rows:
        (faces / person).mkdir(parents=True, exist_ok=True)
        (faces / person / f'{name}.jpg').write_bytes(name.encode())
        line = {'identity': person, 'path': f'{person}/{name}.jpg', 'licence': 'CC0'}
        lines.append(json.dumps(line))
    (faces / 'labels.jsonl').write_text('\n'.join(lines))
    with pytest.raises(seed.SeedError, match='OP_R3_SEED_FACES is unset'):
        seed.build_folder(tmp_path / 'one', photos, 1, [], None, require_faces=True)
    with pytest.raises(seed.SeedError, match='three or more photos'):
        seed.build_folder(tmp_path / 'two', photos, 1, [], faces, require_faces=True)
    assert not (tmp_path / 'two').exists()
    args = ['folder', '--out', str(tmp_path / 'cli'), '--photos', str(photos), '--require-faces']
    assert seed.main(args) == 2
    assert seed.build_folder(tmp_path / 'optional', photos, 1, [], faces)['faces'] == 2


def test_the_second_person_shares_an_album_and_a_partner_view_with_the_owner(
    tmp_path: Path,
) -> None:
    state = tmp_path / 'people.json'
    people = {'a': {'user_id': 'owner-1'}, 'b': {'key': 'op_k', 'user_id': 'b-1'}}
    state.write_text(json.dumps({'people': people, 'slugs': {'b_lib': 'b-lib'}}))
    assert seed.second_person(state) == ('owner-1', 'op_k', 'b-lib')
    owner, other = FakeApi(), FakeApi()
    report = seed.run_steps(seed.share_steps(owner, other, 'owner-1', 'b-lib', 5.0))
    assert report == {'shared_album': 'ok', 'partner': 'ok'}
    assert owner.posts == []
    grant = ('/curation/projects/b-lib/library/albums/alb-1/share/grants', {'user_id': 'owner-1', 'role': 'viewer'})  # fmt: skip
    partner = ('/curation/projects/b-lib/library/partners', {'user_id': 'owner-1', 'details': 'keep'})  # fmt: skip
    assert grant in other.posts
    assert partner in other.posts
    assert_contract_bodies(other)
    again = FakeApi()
    seed.run_steps(seed.share_steps(FakeApi(shared=True), again, 'owner-1', 'b-lib', 5.0))
    assert again.posts == []
    state.write_text('{}')
    with pytest.raises(seed.SeedError, match='second person'):
        seed.second_person(state)


def test_the_check_names_each_thing_the_data_tests_would_skip_without() -> None:
    class Loaded(FakeApi):
        def get(self, path: str) -> Any:
            answers = {
                '/library/videos?limit=1': {'videos': [{'image_id': 'v'}]},
                '/library/map': {'available': True},
                '/map': {'available': False},
                '/stats/dataset': {'clusters': {'cluster_count': 3}},
                '/images?limit=1': {'total': 9},
                '/health': {'region_profile': {'region_class_name': 'thing'}},
            }
            return next((v for k, v in answers.items() if path.endswith(k)), {})

    assert seed.missing_data(Loaded(), 'lib', 'ws') == [
        'the workspace serves no map (no placed photo)',
        'the workspace has no region the verifier rejected',
    ]
    assert len(seed.missing_data(FakeApi(), 'lib', 'ws')) == 7


def test_the_check_lists_the_routes_of_the_sweep_that_have_no_id() -> None:
    class Route:
        def __init__(self, pattern: str, resolved: bool) -> None:
            self.pattern, self.resolved, self.reason = pattern, resolved, 'the list is empty'

    class Routes:
        VIDEO_PAGE_ROUTE = '/video'

        @staticmethod
        def sweep_routes() -> list[str]:
            return ['/a', '/b', '/video']

        @staticmethod
        def resolve_live(_url: str, routes: list[str], _env: dict[str, str]) -> list[Route]:
            assert routes == ['/a', '/b']
            return [Route('/a', True), Route('/b', False)]

    assert seed.missing_routes(Routes, 'http://127.0.0.1:1', {}) == ['/b: the list is empty']


class JobsApi:
    """The jobs lists of a library that is not served (404) and of a workspace that answers `status`."""

    def __init__(self, status: int = 200) -> None:
        self.status = status

    def get(self, path: str) -> Any:
        status = 404 if '/lib/' in path else self.status
        if status != 200:
            raise seed.ApiError(status, 'GET', path, 'no')
        return {'items': [{'id': 'j'}]}


def test_the_active_job_probe_skips_an_unserved_project_and_no_other_error() -> None:
    assert seed.job_active(JobsApi(), 'lib', 'ws')
    with pytest.raises(seed.ApiError, match='500'):
        seed.job_active(JobsApi(500), 'lib', 'ws')


def test_a_seed_photo_that_is_not_a_jpeg_ends_the_folder_step_with_the_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos = tmp_path / 'coco'
    photos.mkdir()
    (photos / 'a.jpg').write_bytes(b'not a picture')
    args = ['folder', '--out', str(tmp_path / 'seed'), '--photos', str(photos), '--count', '1']
    assert seed.main(args) == 2
    assert 'not a JPEG' in capsys.readouterr().err
