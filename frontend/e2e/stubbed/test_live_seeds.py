"""The writes tier's seeds (`fixtures/live_seeds.py`): bodies that follow the generated contract,
created only when the name is not there yet, and found by the read-only sweep's own readers.

No stack and no browser: the contract file, and fake list and create routes."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fixtures import live_routes, live_seeds
from fixtures.read_only_posts import CONTRACT


SCHEMAS = json.loads(CONTRACT.read_text())['components']['schemas']
REPO = CONTRACT.parents[2]
PREFIX = '/curation/projects/p'
SCALARS = {
    'string': str,
    'boolean': bool,
    'integer': int,
    'number': (int, float),
    'null': type(None),
}


def contract_problems(value: Any, schema: dict[str, Any], where: str = 'body') -> list[str]:
    """What in `value` the contract's `schema` does not allow: an unknown key, a missing required
    key, a wrong type or an enum value outside the list. Open objects still list their keys."""
    if '$ref' in schema:
        return contract_problems(value, SCHEMAS[schema['$ref'].rsplit('/', 1)[1]], where)
    if 'anyOf' in schema:
        tries = [contract_problems(value, option, where) for option in schema['anyOf']]
        return [] if any(not t for t in tries) else [f'{where}: matches none of the options']
    if 'enum' in schema and value not in schema['enum']:
        return [f'{where}: {value!r} is not one of {schema["enum"]}']
    kind = schema.get('type')
    if kind == 'object' or 'properties' in schema:
        return _object_problems(value, schema, where)
    if kind == 'array':
        return _array_problems(value, schema, where)
    if kind in SCALARS and (
        not isinstance(value, SCALARS[kind]) or (kind != 'boolean' and isinstance(value, bool))
    ):
        return [f'{where}: {value!r} is not a {kind}']
    return []


def _object_problems(value: Any, schema: dict[str, Any], where: str) -> list[str]:
    if not isinstance(value, dict):
        return [f'{where}: not an object']
    known = schema.get('properties', {})
    found = [f'{where}.{k}: not in the contract' for k in value if k not in known]
    found += [f'{where}.{k}: required' for k in schema.get('required', []) if k not in value]
    for key, item in value.items():
        if key in known:
            found += contract_problems(item, known[key], f'{where}.{key}')
    return found


def _array_problems(value: Any, schema: dict[str, Any], where: str) -> list[str]:
    if not isinstance(value, list):
        return [f'{where}: not a list']
    return [
        p
        for i, item in enumerate(value)
        for p in contract_problems(item, schema.get('items', {}), f'{where}[{i}]')
    ]


@pytest.mark.parametrize('seed', live_seeds.SEEDS, ids=lambda s: s.label)
def test_the_body_of_each_seed_follows_the_contract_request_schema(seed: live_seeds.Seed) -> None:
    schema = {'$ref': f'#/components/schemas/{seed.request_schema}'}
    assert contract_problems(seed.body, schema) == []


def test_the_share_link_seed_follows_the_contract_and_is_made_only_once() -> None:
    body = live_seeds.share_link_body('img-1')
    assert contract_problems(body, {'$ref': '#/components/schemas/LinkCreate'}) == []
    assert body['password'] != live_seeds.share_link_body('img-1')['password']
    listed: list[dict[str, Any]] = []
    posted: list[dict[str, Any]] = []

    def get(_path: str) -> dict[str, Any]:
        return {'links': listed}

    def post(_path: str, sent: dict[str, Any]) -> tuple[int, str]:
        posted.append(sent)
        listed.append({'slug': sent['slug']})
        return 201, ''

    assert live_seeds.ensure_share_link(PREFIX, 'img-1', get, post) is True
    assert live_seeds.ensure_share_link(PREFIX, 'img-1', get, post) is False
    assert len(posted) == 1


def test_the_checker_itself_catches_an_unknown_key_a_missing_key_and_a_wrong_type() -> None:
    schema = {'$ref': '#/components/schemas/SmartAlbumWrite'}
    good = live_seeds.SMART_ALBUM.body
    assert contract_problems({**good, 'colour': 'red'}, schema) == [
        'body.colour: not in the contract'
    ]
    assert contract_problems({k: v for k, v in good.items() if k != 'rule'}, schema) == [
        'body.rule: required'
    ]
    assert contract_problems({**good, 'pinned': 'yes'}, schema) == [
        "body.pinned: 'yes' is not a boolean"
    ]
    assert contract_problems({**good, 'kind': 'folder'}, schema)


def test_the_names_are_neutral_and_each_seed_lives_in_one_kind_of_project() -> None:
    assert [s.name for s in live_seeds.SEEDS] == [
        'gate smart album',
        'gate-vocab',
        'gate-ingest',
        'gate-region',
    ]
    assert [s.scope for s in live_seeds.SEEDS] == ['library', 'workspace', 'workspace', 'workspace']


class FakeDeployment:
    """List and create routes of one project: what a seed run talks to."""

    def __init__(self, existing: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.rows = existing or {}
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.refuse: tuple[int, str] | None = None

    def get(self, path: str) -> dict[str, Any]:
        route = path.removeprefix(PREFIX).split('?', 1)[0]
        seed = next(s for s in live_seeds.SEEDS if s.list_path == route)
        rows = self.rows.get(seed.label, [])
        if seed.scope == 'library':
            return {seed.rows_key: rows, 'next_cursor': None}
        return {seed.rows_key: rows}

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, str]:
        self.posts.append((path, body))
        return self.refuse or (201, '{}')


@pytest.mark.parametrize('seed', live_seeds.SEEDS, ids=lambda s: s.label)
def test_a_missing_document_is_created_once_with_its_contract_body(seed: live_seeds.Seed) -> None:
    site = FakeDeployment()
    assert live_seeds.ensure_seed(seed, PREFIX, site.get, site.post) is True
    assert site.posts == [(f'{PREFIX}{seed.create_path}', seed.body)]


@pytest.mark.parametrize('seed', live_seeds.SEEDS, ids=lambda s: s.label)
def test_a_document_that_is_already_there_by_name_is_reused_not_created_again(
    seed: live_seeds.Seed,
) -> None:
    site = FakeDeployment(
        {seed.label: [{seed.name_key: 'someone else'}, {seed.name_key: seed.name}]}
    )
    assert live_seeds.ensure_seed(seed, PREFIX, site.get, site.post) is False
    assert site.posts == []


def test_the_smart_album_list_is_read_to_its_last_page_before_creating() -> None:
    pages = {
        None: {'smart_albums': [{'title': 'a'}], 'next_cursor': 'c 2'},
        'c%202': {'smart_albums': [{'title': live_seeds.SMART_ALBUM.name}], 'next_cursor': None},
    }
    asked: list[str] = []

    def get(path: str) -> dict[str, Any]:
        asked.append(path)
        return pages[path.split('&cursor=')[1] if '&cursor=' in path else None]

    names = live_seeds.existing_names(live_seeds.SMART_ALBUM, PREFIX, get)
    assert live_seeds.SMART_ALBUM.name in names
    assert asked == [
        f'{PREFIX}/library/smart_albums?limit=500',
        f'{PREFIX}/library/smart_albums?limit=500&cursor=c%202',
    ]


def test_a_refused_create_is_an_error_with_the_servers_answer_not_a_quiet_skip() -> None:
    site = FakeDeployment()
    site.refuse = (422, '{"detail":"nope"}')
    with pytest.raises(RuntimeError, match=r'422.*nope'):
        live_seeds.ensure_seed(live_seeds.REGION_PROFILE, PREFIX, site.get, site.post)


def test_the_route_sweep_reads_a_real_id_from_the_documents_the_seeds_make() -> None:
    """A sweep over a deployment holding only the seeds resolves the four routes it could not."""
    made = {
        live_seeds.SMART_ALBUM.label: [{'title': 'gate smart album', 'smart_album_id': 'sa-1'}],
        live_seeds.OPEN_VOCAB.label: [{'name': 'gate-vocab'}],
        live_seeds.INGEST_PROFILE.label: [{'name': 'gate-ingest'}],
        live_seeds.REGION_PROFILE.label: [{'name': 'gate-region'}],
    }
    projects = {
        'projects': [
            {'slug': 'lib', 'kind': 'library', 'prefix': '/curation/projects/lib'},
            {'slug': 'ws', 'kind': 'workspace', 'prefix': '/curation/projects/ws'},
        ]
    }

    def api(path: str) -> dict[str, Any]:
        key = (
            path.split('?', 1)[0]
            .removeprefix('/curation/projects/lib')
            .removeprefix('/curation/projects/ws')
        )
        seed = next(s for s in live_seeds.SEEDS if s.list_path == key)
        return {seed.rows_key: made[seed.label]}

    routes = [
        '/p/[project]/library/smart-albums/[smartAlbumId]',
        '/p/[project]/settings/open-vocab/[name]',
        '/p/[project]/settings/region-profiles/[name]',
        '/p/[project]/settings/ingest-profiles/[name]',
    ]
    found = {r.pattern: r.path for r in live_routes.resolve_routes(routes, api, projects)}
    assert found == {
        routes[0]: '/p/lib/library/smart-albums/sa-1',
        routes[1]: '/p/ws/settings/open-vocab/gate-vocab',
        routes[2]: '/p/ws/settings/region-profiles/gate-region',
        routes[3]: '/p/ws/settings/ingest-profiles/gate-ingest',
    }


def test_the_region_profile_names_parent_classes_of_the_shipped_detector() -> None:
    """The region worker only takes items of a parent class: they must be classes the shipped COCO
    detector names, or no item reaches the verifier."""
    labels = live_seeds.REGION_PROFILE.body['body']
    coco = set((REPO / 'models' / live_seeds.SEED_DETECTOR / 'labels.txt').read_text().splitlines())
    assert labels['parent_classes'] and set(labels['parent_classes']) <= coco
