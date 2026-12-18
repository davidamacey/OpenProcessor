"""The seed of the round's fresh install (`scripts/test/lib/round_seed.py`): the folder it copies, the documents
it makes and the check of what the browser tests will find.

No stack: a fake of the API records the calls, and every body sent is held against the request schema of
`contracts/openapi/curation.json`, so a body the product would refuse fails here."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest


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
IDS = [f'{n:032x}' for n in range(1, 25)]


def request_schema(path: str) -> dict[str, Any]:
    """The JSON request schema of the POST route `path` is an instance of."""
    for template, ops in CONTRACT['paths'].items():
        pattern = re.sub(r'\{[^}]+\}', '[^/]+', template)
        if 'post' in ops and re.fullmatch(pattern, path):
            schema: dict[str, Any] = ops['post']['requestBody']['content']['application/json'][
                'schema'
            ]
            return schema
    raise AssertionError(f'no POST route of the contract matches {path}')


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
    """The library of a loaded install: lists that start empty, acts that answer as the contract says."""

    def __init__(self, *, fail: str = '', shared: bool = False) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.fail = fail
        self.shared = shared

    def get(self, path: str) -> Any:
        if 'timeline/buckets' in path:
            return {'buckets': [{'key': 'none', 'count': 0}, {'key': '2024-06', 'count': 24}]}
        if 'timeline/photos' in path:
            limit = int(path.rsplit('limit=', 1)[1])
            return {'photos': [{'image_id': i} for i in IDS[:limit]]}
        if '/jobs/' in path:
            return {'status': 'completed'}
        if path == '/curation/shared':
            return {'albums': [{'share_id': 's'}] if self.shared else []}
        if path == '/curation/shared/partners':
            return {'partners': [{'partner_id': 'p'}] if self.shared else []}
        return {}

    def post(self, path: str, body: dict[str, Any] | None = None) -> Any:
        self.posts.append((path, body or {}))
        if self.fail and path.endswith(self.fail):
            raise seed.ApiError(409, 'POST', path, 'refused')
        if path.endswith('/library/albums'):
            return {'album_id': 'alb-1'}
        if path.endswith(('/rebuild', '/build')):
            return {'id': 'job-1'}
        return {'job_id': None}

    def wait_event(self, _path: str, _wait_s: float) -> bool:
        return True


def test_the_folder_holds_the_first_photos_of_the_public_set_and_the_clips(tmp_path: Path) -> None:
    photos, out = tmp_path / 'coco', tmp_path / 'seed'
    photos.mkdir()
    for name in ('b.jpg', 'a.JPG', 'c.jpeg', 'notes.txt'):
        (photos / name).write_bytes(name.encode())
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'clip')
    assert seed.build_folder(out, photos, 2, [clip]) == {'photos': 2, 'clips': 1}
    assert sorted(p.name for p in (out / 'library').iterdir()) == ['a.JPG', 'b.jpg']
    assert (out / 'clips' / 'clip.mp4').read_bytes() == b'clip'
    assert seed.build_folder(out, photos, 2, [clip]) == {'photos': 2, 'clips': 1}
    with pytest.raises(seed.SeedError, match='holds no photo'):
        seed.build_folder(out, tmp_path, 2, [])
    with pytest.raises(seed.SeedError, match='no such clip'):
        seed.build_folder(out, photos, 2, [tmp_path / 'missing.mp4'])


def test_every_body_the_owner_sends_follows_the_contract() -> None:
    api = FakeApi()
    ids = seed.photo_ids(api, LIB, seed.SEED_PHOTOS)
    assert ids == IDS
    report = seed.run_steps(seed.owner_steps(api, LIB, ids, 5.0))
    assert set(report.values()) == {'ok'}, report
    assert list(report) == [
        'place', 'capture_time', 'album', 'stack', 'exclusion_rule', 'events', 'meanings', 'memories'
    ]  # fmt: skip
    sent = [path.removeprefix(LIB) for path, _body in api.posts]
    assert sent == [
        '/library/media/location', '/library/media/capture_time', '/library/albums',
        '/library/albums/alb-1/photos', '/library/stacks', '/library/exclusions',
        '/library/events/rebuild', '/library/meanings/build', '/library/memories/build',
    ]  # fmt: skip
    for path, body in api.posts:
        assert problems(body, request_schema(path)) == [], path


def test_a_step_the_product_refuses_is_reported_and_the_others_still_run() -> None:
    api = FakeApi(fail='/library/stacks')
    report = seed.run_steps(seed.owner_steps(api, LIB, IDS, 5.0))
    assert report['stack'].startswith('ApiError: POST')
    assert [name for name, result in report.items() if result != 'ok'] == ['stack']


def test_a_job_that_does_not_complete_fails_its_step() -> None:
    class Failing(FakeApi):
        def get(self, path: str) -> Any:
            return {'status': 'failed'} if '/jobs/' in path else super().get(path)

    report = seed.run_steps(seed.owner_steps(Failing(), LIB, IDS, 5.0))
    assert report['events'] == 'SeedError: job job-1 ended failed'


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
    for path, body in other.posts:
        assert problems(body, request_schema(path)) == [], path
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
