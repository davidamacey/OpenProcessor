"""The load plan of plan 18 section 6: generated families covered or excluded with a reason, scenarios that match the contract,
cursor walking, id resolution and the pacing arithmetic. No server and no Locust run."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

from scripts.bench.sqlaudit.load import cursor, families, pacing
from scripts.bench.sqlaudit.load.resolve import Pools, fill_body, fill_params, fill_path, fill_value
from scripts.bench.sqlaudit.load.scenarios import PERSONAS
from scripts.bench.sqlaudit.load.steps import Persona, Step, expand, get, post


ROOT = Path(__file__).resolve().parents[2]
PARAM = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')


def _documents() -> list[dict[str, Any]]:
    return [
        json.loads((families.CONTRACTS / name).read_text(encoding='utf-8'))
        for name in families.CONTRACT_FILES
    ]


def _operation(method: str, path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    for document in _documents():
        item = document['paths'].get(path)
        if item and method.lower() in item:
            return item[method.lower()], document
    raise KeyError((method, path))


def _property_names(
    schema: Any, document: dict[str, Any], seen: set[str] | None = None
) -> set[str]:
    """Every property name reachable from a schema (references followed, cycles cut)."""
    seen = set() if seen is None else seen
    names: set[str] = set()
    if isinstance(schema, dict):
        ref = schema.get('$ref')
        if isinstance(ref, str):
            if ref in seen:
                return names
            seen.add(ref)
            target = document['components']['schemas'].get(ref.rsplit('/', 1)[-1])
            return _property_names(target, document, seen) if target else names
        for key, value in schema.items():
            if key == 'properties' and isinstance(value, dict):
                names.update(value)
                for sub in value.values():
                    names |= _property_names(sub, document, seen)
            else:
                names |= _property_names(value, document, seen)
    elif isinstance(schema, list):
        for sub in schema:
            names |= _property_names(sub, document, seen)
    return names


def _response_schema(operation: dict[str, Any]) -> Any:
    content = operation.get('responses', {}).get('200', {}).get('content', {})
    return content.get('application/json', {}).get('schema')


STEP_IDS = [f'{p.name}:{s.method} {s.path}' for p in PERSONAS for s in p.steps]
ALL_STEPS = [(p, s) for p in PERSONAS for s in p.steps]


def test_every_family_and_task_is_a_scenario_or_an_exclusion_with_a_reason():
    coverage = families.check_coverage(PERSONAS, families.load_exclusions())
    assert coverage.uncovered_routes == ()
    assert coverage.uncovered_jobs == ()
    assert coverage.stale_exclusions == ()
    assert coverage.missing_scenario_routes == ()
    assert coverage.unknown_starts == ()


def test_the_lists_are_generated_from_the_contracts_and_the_task_routes():
    route_families = families.route_families()
    assert len(route_families) > 300
    assert 'GET {P}/clusters' in route_families
    assert 'POST {P}/library/people' in route_families
    assert 'GET /curation/projects' in route_families
    assert 'GET /live' in route_families
    assert 'op.gpu_eval.bakeoff' in families.job_families()


@pytest.mark.parametrize(
    ('method', 'path', 'expected'),
    [
        ('get', '/curation/projects/{project}/clusters/{cluster_uid}', 'GET {P}/clusters'),
        ('post', '/curation/projects/{project}/library/people/merge', 'POST {P}/library/people'),
        ('get', '/curation/projects/{project}/library', 'GET {P}/library'),
        ('get', '/curation/projects/{project}', 'GET {P}/'),
        ('get', '/curation/shared/albums/{share_id}', 'GET /curation/shared'),
        ('get', '/curation/projects', 'GET /curation/projects'),
        ('post', '/v1/detect/batch', 'POST /v1'),
        ('get', '/models/{model_name}/status', 'GET /models'),
    ],
)
def test_family_of(method, path, expected):
    assert families.family_of(method, path) == expected


def test_a_family_without_a_scenario_or_exclusion_is_reported():
    coverage = families.check_coverage((), families.Exclusions((), (), ()))
    assert 'GET {P}/clusters' in coverage.uncovered_routes
    assert 'op.gpu_eval.bakeoff' in coverage.uncovered_jobs


def test_a_stale_exclusion_is_reported():
    exclusions = families.Exclusions(
        routes=(families.Exclusion('GET /no/such/family', 'a reason long enough to pass'),),
        job_patterns=(families.Exclusion('op.nothing.*', 'a reason long enough to pass'),),
        job_queues=(families.Exclusion('no_such_queue', 'a reason long enough to pass'),),
    )
    coverage = families.check_coverage(PERSONAS, exclusions)
    assert set(coverage.stale_exclusions) == {
        'route GET /no/such/family',
        'job op.nothing.*',
        'queue no_such_queue',
    }


def test_an_exclusion_for_a_family_a_scenario_covers_is_stale():
    exclusions = families.Exclusions(
        (families.Exclusion('GET {P}/clusters', 'a reason long enough to pass'),), (), ()
    )
    assert (
        'route GET {P}/clusters' in families.check_coverage(PERSONAS, exclusions).stale_exclusions
    )


def test_a_scenario_naming_a_route_the_contract_lacks_is_reported():
    persona = Persona('p', 1, 1, 1.0, (get('{L}/no_such_route'), get('{L}/today')))
    coverage = families.check_coverage((persona,), families.load_exclusions())
    assert coverage.missing_scenario_routes == (
        'GET /curation/projects/{project}/library/no_such_route',
    )


def test_a_scenario_starting_an_unknown_task_is_reported():
    persona = Persona('p', 1, 1, 1.0, (get('{L}/today', starts=('op.no.such_task',)),))
    assert families.check_coverage((persona,), families.load_exclusions()).unknown_starts == (
        'op.no.such_task',
    )


def test_an_exclusion_needs_a_reason(tmp_path: Path):
    bad = tmp_path / 'e.toml'
    bad.write_text('[[route]]\nmatch = "GET /live"\nreason = "too short"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='reason'):
        families.load_exclusions(bad)


def test_every_shipped_exclusion_has_a_reason():
    exclusions = families.load_exclusions()
    assert exclusions.routes
    assert exclusions.job_queues
    for entry in (*exclusions.routes, *exclusions.job_patterns, *exclusions.job_queues):
        assert len(entry.reason) >= 20


@pytest.mark.parametrize(('persona', 'step'), ALL_STEPS, ids=STEP_IDS)
def test_scenario_step_matches_the_contract(persona: Persona, step: Step):
    operation, document = _operation(step.method, step.contract_path)
    declared = {p['name']: p for p in operation.get('parameters', []) if p['in'] == 'query'}
    assert set(step.params) <= set(declared), (
        f'unknown query parameters {set(step.params) - set(declared)}'
    )
    required = {name for name, p in declared.items() if p.get('required')}
    assert required <= set(step.params), (
        f'missing required query parameters {required - set(step.params)}'
    )
    request_body = operation.get('requestBody')
    if step.body:
        assert request_body, 'the route takes no body'
        schema = next(iter(request_body['content'].values()))['schema']
        ref = schema.get('$ref')
        target = document['components']['schemas'][ref.rsplit('/', 1)[-1]] if ref else schema
        assert set(step.body) <= set(target.get('properties', {})), 'unknown body fields'
        assert set(target.get('required', [])) <= set(step.body), 'required body fields missing'
    elif request_body and request_body.get('required') and step.body is None:
        pytest.fail('the route needs a body')
    for pool, key in step.harvest.items():
        schema = _response_schema(operation)
        assert schema is not None, 'harvest needs a JSON answer'
        assert key in _property_names(schema, document), (
            f'answer has no field {key!r} for pool {pool}'
        )


@pytest.mark.parametrize('persona', [p for p in PERSONAS if not p.stream], ids=lambda p: p.name)
def test_every_path_parameter_of_a_persona_is_fixed_or_harvested(persona: Persona):
    pools = {pool for s in persona.steps for pool in s.harvest}
    for step in persona.steps:
        for name in PARAM.findall(step.contract_path):
            if name == 'project' or name in step.fixed:
                continue
            assert step.use.get(name, name) in pools, (
                f'{step.method} {step.path}: nothing fills {{{name}}}'
            )
        refs = {
            m
            for value in (*step.params.values(), *_strings(step.body))
            for m in re.findall(r'^@([a-z_]+)', str(value))
        }
        assert refs - {'uniq'} <= pools | {'env'}, f'{step.path}: unfilled pool refs {refs - pools}'


def _strings(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


def test_stream_persona_routes_are_event_streams():
    (stream,) = (p for p in PERSONAS if p.stream)
    for step in stream.steps:
        operation, _ = _operation(step.method, step.contract_path)
        assert 'text/event-stream' in operation['responses']['200']['content']


def test_personas_have_the_planned_weights_and_concurrency():
    by_name = {p.name: p for p in PERSONAS}
    assert (by_name['library_person'].weight, by_name['library_person'].users) == (4, 10)
    assert (by_name['project_labeller'].weight, by_name['project_labeller'].users) == (4, 10)
    assert (by_name['project_operator'].weight, by_name['project_operator'].users) == (1, 2)
    assert (by_name['account_sharing'].weight, by_name['account_sharing'].users) == (1, 2)
    assert by_name['stream_user'].users == 4
    assert by_name['stream_user'].stream


def test_the_scenarios_hold_the_planned_paths():
    library = {s.path for s in next(p for p in PERSONAS if p.name == 'library_person').steps}
    assert {
        '{L}/today',
        '{L}/timeline/buckets',
        '{L}/timeline/photos',
        '{L}/search',
        '{L}/map/cells',
    } <= library
    bulk = [s for p in PERSONAS for s in p.steps if s.every == 50]
    assert len(bulk) == 1
    assert bulk[0].body == {'selection': {'image_ids': '@image_id*200'}, 'set': {'favourite': True}}
    labeller = next(p for p in PERSONAS if p.name == 'project_labeller')
    assert next(s for s in labeller.steps if s.method == 'PUT').path == '{P}/crops/batch_label'


# ---- pacing -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('persona', [p for p in PERSONAS if not p.stream], ids=lambda p: p.name)
def test_every_main_path_route_gets_1000_calls_in_a_turn(persona: Persona):
    assert pacing.main_path_shortfalls(persona) == []
    assert any(s.main for s in persona.steps)


def test_a_slow_persona_is_reported_short():
    persona = Persona('p', 1, 1, 0.1, (get('{L}/today', 1, main=True),))
    ((route, calls),) = pacing.main_path_shortfalls(persona)
    assert route == 'GET {L}/today'
    assert calls == pytest.approx(0.1 * 420)


def test_calls_in_a_turn_follows_users_rate_and_share():
    persona = Persona('p', 1, 10, 2.0, (get('{L}/today', 3), get('{L}/storage', 1)))
    assert pacing.calls_in_turn(persona, persona.steps[0]) == pytest.approx(10 * 2.0 * 420 * 3 / 4)


@pytest.mark.parametrize(
    ('calls', 'expected'),
    [(1000, ('p95', 'p99')), (300, ('p95', 'p99')), (299, ('p95',)), (100, ('p95',)), (99, ())],
)
def test_reported_percentiles_by_sample_count(calls, expected):
    assert pacing.reported_percentiles(calls) == expected


# ---- cursor walking on recorded answers ---------------------------------------------------------------------------

RECORDED = {
    None: {'items': [{'image_id': 'a'}, {'image_id': 'b'}], 'next_cursor': 'c1'},
    'c1': {'items': [{'image_id': 'c'}], 'next_cursor': 'c2'},
    'c2': {'items': [{'image_id': 'd'}], 'next_cursor': None},
}


def _recorded_fetch(calls: list[dict[str, str]]):
    def fetch(params: dict[str, str]) -> Any:
        calls.append(dict(params))
        return RECORDED[params.get('cursor')]

    return fetch


def test_walk_follows_next_cursor_to_the_end():
    calls: list[dict[str, str]] = []
    pages = list(cursor.walk(_recorded_fetch(calls), {'limit': '2'}, pages=5))
    assert len(pages) == 3
    assert calls == [{'limit': '2'}, {'limit': '2', 'cursor': 'c1'}, {'limit': '2', 'cursor': 'c2'}]


def test_walk_stops_after_the_requested_pages():
    calls: list[dict[str, str]] = []
    assert len(list(cursor.walk(_recorded_fetch(calls), {}, pages=1))) == 2
    assert calls[-1] == {'cursor': 'c1'}


def test_walk_stops_on_a_repeated_cursor_and_on_a_failed_page():
    loop = {'next_cursor': 'same'}
    assert len(list(cursor.walk(lambda _p: loop, {}, pages=9))) == 2
    assert len(list(cursor.walk(lambda _p: None, {}, pages=9))) == 1


def test_next_cursor_ignores_other_shapes():
    assert cursor.next_cursor(None) is None
    assert cursor.next_cursor([]) is None
    assert cursor.next_cursor({'next_cursor': ''}) is None
    assert cursor.next_cursor({'next_cursor': 7}) is None


def test_harvest_ids_collects_distinct_values_in_order_within_the_limit():
    answer = {
        'items': [
            {'image_id': 'a', 'sub': {'image_id': 'z'}},
            {'image_id': 'b'},
            {'image_id': 'a'},
        ],
        'image_id': 'top',
    }
    assert cursor.harvest_ids(answer, 'image_id') == ['top', 'a', 'b', 'z']
    assert cursor.harvest_ids(answer, 'image_id', limit=2) == ['top', 'a']
    assert cursor.harvest_ids({'ok': True, 'x': [1, 2]}, 'id') == []
    assert cursor.harvest_ids({'id': True}, 'id') == []


# ---- id resolution ------------------------------------------------------------------------------------------------


def test_fill_path_uses_pools_fixed_values_and_the_project():
    pools = Pools()
    pools.add('image_id', ['abc'])
    step = get('{L}/colours/{colour}/photos', fixed={'colour': 'blue'})
    assert fill_path(step, pools, 'demo') == '/curation/projects/demo/library/colours/blue/photos'
    assert (
        fill_path(get('{L}/photos/{image_id}'), pools, 'demo')
        == '/curation/projects/demo/library/photos/abc'
    )
    assert (
        fill_path(get('{L}/videos/{image_id}', use={'image_id': 'video_id'}), pools, 'demo') is None
    )


def test_fill_path_reads_the_environment_for_env_values():
    step = get('/curation/s/{link_id}', fixed={'link_id': '@env:LINK'})
    assert fill_path(step, Pools(), 'p', {'LINK': 'l1'}) == '/curation/s/l1'
    assert fill_path(step, Pools(), 'p', {}) is None


def test_fill_body_and_params_expand_pool_references():
    pools = Pools()
    pools.add('image_id', [str(i) for i in range(300)])
    step = post(
        '{L}/photos/annotations',
        body={'selection': {'image_ids': '@image_id*200'}, 'set': {'favourite': True}},
    )
    body = fill_body(step, pools)
    assert body is not None
    assert len(body['selection']['image_ids']) == 200
    assert len(set(body['selection']['image_ids'])) == 200
    assert body['set'] == {'favourite': True}
    compare = fill_params(get('{L}/compare', params={'image_ids': '@image_id*2'}), pools)
    assert compare is not None
    assert compare['image_ids'].count(',') == 1
    assert fill_body(post('{L}/photos/annotations', body={'a': '@nothing'}), pools) is None
    assert fill_params(get('{L}/today', params={'q': '@nothing'}), pools) is None


def test_fill_value_unique_and_env_tokens():
    first = fill_value('@uniq', Pools())
    assert first.startswith('load-')
    assert first != fill_value('@uniq', Pools())
    assert fill_value('@env:A', Pools(), {'A': 'x'}) == 'x'
    assert fill_value('plain', Pools()) == 'plain'


def test_pools_are_bounded_and_keep_the_newest():
    pools = Pools()
    pools.add('x', [str(i) for i in range(900)])
    assert pools.sample('x', 1000) is not None
    assert len(pools.sample('x', 1000) or []) == 500
    assert pools.pick('missing') is None


def test_expand_shorthands():
    assert expand('{L}/today') == '/curation/projects/{project}/library/today'
    assert expand('{P}') == '/curation/projects/{project}'
    assert expand('/jobs') == '/jobs'


# ---- the Locust entry point ---------------------------------------------------------------------------------------


@pytest.mark.skipif(
    find_spec('locust') is None, reason='locust is a bench-only package (requirements-bench.txt)'
)
def test_locustfile_builds_one_user_class_per_persona():
    code = (
        'from scripts.bench.sqlaudit.load import locustfile as lf\n'
        'print([(c.__name__, c.fixed_count, c.abstract) for c in lf.USER_CLASSES])\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=ROOT,
        env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('False)') == len(PERSONAS)
    for fixed in ('10', '2', '4'):
        assert f', {fixed}, False)' in result.stdout
