"""Chapter 13 evaluation kit (lane EK13): the row logic against recorded answers, no stack.

Every judge is fed an answer a correct server gives (pass) and the answer of the bug the row exists to catch
(fail). The collection code is fed an ``httpx.MockTransport`` that stands in for the front.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_judge as judge,
    _accounts_rows_access as access,
    _accounts_wire as wire,
)
from scripts.bench._accounts_http import Client
from scripts.bench._accounts_stack import Stack, StackError


def obs(method: str, path: str, status: int, error: str | None = None) -> dict[str, Any]:
    return {'method': method, 'path': path, 'status': status, 'error': error}


# --- the contract helpers ------------------------------------------------------------------------------------

SPEC: dict[str, Any] = {
    'paths': {
        '/curation/projects': {'get': {}, 'post': {}},
        '/curation/projects/{project}/library/timeline/photos': {
            'get': {
                'responses': {
                    '200': {
                        'content': {
                            'application/json': {'schema': {'$ref': '#/components/schemas/Page'}}
                        }
                    }
                }
            }
        },
        '/curation/projects/{project}/library/people': {
            'get': {
                'responses': {
                    '200': {
                        'content': {
                            'application/json': {'schema': {'$ref': '#/components/schemas/People'}}
                        }
                    }
                }
            },
            'delete': {},
        },
        '/curation/jobs/{job_id}': {'get': {}},
        '/live': {'get': {}},
    },
    'components': {
        'schemas': {
            'Page': {
                'properties': {'items': {'items': {'$ref': '#/components/schemas/PhotoTile'}}}
            },
            'PhotoTile': {'properties': {'id': {}}},
            'People': {'properties': {'items': {'items': {'$ref': '#/components/schemas/Loop'}}}},
            'Loop': {'properties': {'again': {'$ref': '#/components/schemas/Loop'}}},
            'LoginRequest': {'properties': {'email': {}, 'password': {}}},
        }
    },
}


def test_operations_are_listed_with_their_methods() -> None:
    ops = contract.operations(SPEC)
    assert ('GET', '/curation/projects') in ops
    assert ('DELETE', '/curation/projects/{project}/library/people') in ops
    assert len(ops) == 7


def test_a_path_is_filled_from_real_values_and_the_rest_is_counted_as_placeholders() -> None:
    path, placeholders = contract.fill_path(
        '/curation/projects/{project}/jobs/{job_id}', {'project': 'lib-a'}, lambda: 'fresh-id'
    )
    assert path == '/curation/projects/lib-a/jobs/fresh-id'
    assert placeholders == ['job_id']


def test_a_request_field_the_contract_lacks_is_named() -> None:
    missing = contract.missing_fields(
        SPEC, {'LoginRequest': ('email', 'pass_word'), 'PinSet': ('pin',)}
    )
    assert missing == ['LoginRequest.pass_word', 'PinSet (no such schema)']


def test_sample_takes_evenly_spaced_unsafe_operations() -> None:
    ops = [('POST', f'/r/{i:02d}') for i in range(40)] + [('GET', '/g')]
    picked = contract.sample_unsafe(ops, 20)
    assert len(picked) == 20
    assert picked[0] == ('POST', '/r/00')
    assert all(m != 'GET' for m, _ in picked)


# --- anonymous ----------------------------------------------------------------------------------------------


def test_anonymous_passes_when_every_route_but_the_public_list_answers_401() -> None:
    rows = [
        obs('GET', '/curation/projects', 401, 'not_signed_in'),
        obs('GET', '/curation/auth/status', 200),
        obs('POST', '/curation/auth/login', 422),
    ]
    out = judge.judge_anonymous(rows, placeholders=3)
    assert out['verdict'] == 'pass'
    assert out['measured']['not_401'] == []


def test_anonymous_fails_on_a_route_that_answers_without_a_credential() -> None:
    rows = [obs('GET', '/curation/projects', 200), obs('GET', '/curation/projects/x/stats', 404)]
    out = judge.judge_anonymous(rows, placeholders=0)
    assert out['verdict'] == 'fail'
    assert len(out['measured']['not_401']) == 2


def test_anonymous_fails_when_a_401_carries_another_code() -> None:
    out = judge.judge_anonymous([obs('GET', '/curation/projects', 401, 'session_expired')], 0)
    assert out['verdict'] == 'fail'


def test_anonymous_fails_on_a_public_route_that_errors() -> None:
    out = judge.judge_anonymous([obs('GET', '/curation/auth/status', 500)], 0)
    assert out['verdict'] == 'fail'


def test_the_public_list_is_the_interface_list() -> None:
    assert ('GET', '/curation/auth/oidc/callback') in wire.PUBLIC_OPS
    assert ('POST', '/curation/auth/setup/{token}/password') in wire.PUBLIC_OPS
    assert ('GET', '/curation/auth/admin_check') not in wire.PUBLIC_OPS


def test_probes_answer_without_a_credential_and_metrics_is_404_on_the_public_port() -> None:
    good = {'/live': 200, '/ready': 200, '/health': 200, '/metrics': 404}
    assert judge.judge_probes(good)['verdict'] == 'pass'
    assert judge.judge_probes({**good, '/metrics': 200})['verdict'] == 'fail'
    assert judge.judge_probes({**good, '/ready': 401})['verdict'] == 'fail'


# --- isolation ----------------------------------------------------------------------------------------------


def test_expected_answers_by_route_class() -> None:
    assert judge.isolation_expectation('/curation/projects/{project}/stats') == 'project_not_found'
    assert judge.isolation_expectation('/curation/admin/users') == 'admin'
    assert judge.isolation_expectation('/curation/models') == 'skip'


def test_isolation_passes_on_404_and_403_only() -> None:
    rows = [
        obs('GET', '/curation/projects/{project}/stats', 404, 'project_not_found'),
        obs('GET', '/curation/admin/users', 403, 'admin_required'),
        obs('GET', '/curation/models', 200),
    ]
    out = judge.judge_isolation(rows, leaks=[])
    assert out['verdict'] == 'pass'
    assert out['measured']['checked'] == 2


def test_isolation_fails_on_a_200_for_another_persons_project() -> None:
    rows = [obs('GET', '/curation/projects/{project}/stats', 200)]
    assert judge.judge_isolation(rows, leaks=[])['verdict'] == 'fail'


def test_isolation_fails_on_a_403_where_the_plan_wants_the_same_answer_as_a_missing_project() -> (
    None
):
    rows = [obs('GET', '/curation/projects/{project}/stats', 403, 'admin_required')]
    assert judge.judge_isolation(rows, leaks=[])['verdict'] == 'fail'


def test_isolation_fails_on_a_leaked_id_and_with_nothing_checked() -> None:
    ok = [obs('GET', '/curation/projects/{project}/stats', 404, 'project_not_found')]
    assert judge.judge_isolation(ok, leaks=['abc'])['verdict'] == 'fail'
    assert judge.judge_isolation([], leaks=[])['verdict'] == 'not_measured'


def test_leaks_are_the_ids_of_another_person_found_in_any_text() -> None:
    text = json.dumps({'items': [{'id': 'p-1'}, {'id': 'p-9'}]})
    assert judge.find_leaks(text, ['p-9', 'p-4']) == ['p-9']
    assert judge.find_leaks('', ['p-9']) == []


# --- csrf ---------------------------------------------------------------------------------------------------


def case(
    name: str, expect: str, status: int, error: str | None = None, **kw: Any
) -> dict[str, Any]:
    return {'name': name, 'expect': expect, 'status': status, 'error': error, 'changed': False,
            'set_cookie': False, 'acao': None, **kw}  # fmt: skip


def test_csrf_passes_with_refusals_and_passes() -> None:
    cases = [
        case('foreign origin', 'refused', 403, 'csrf_origin_mismatch'),
        case('app origin', 'allowed', 422, 'validation'),
        case('preflight', 'no_allow', 200),
    ]
    assert judge.judge_csrf(cases)['verdict'] == 'pass'


@pytest.mark.parametrize(
    'bad',
    [
        case('foreign origin', 'refused', 200),
        case('foreign origin', 'refused', 403, 'csrf_origin_mismatch', changed=True),
        case('login csrf', 'refused', 403, 'csrf_origin_mismatch', set_cookie=True),
        case('app origin', 'allowed', 403, 'csrf_origin_mismatch'),
        case('preflight', 'no_allow', 200, acao='http://192.168.1.50:5184'),
    ],
)
def test_csrf_fails_on_each_wrong_answer(bad: dict[str, Any]) -> None:
    assert judge.judge_csrf([bad])['verdict'] == 'fail'


def test_csrf_with_no_cases_is_not_measured() -> None:
    assert judge.judge_csrf([])['verdict'] == 'not_measured'


# --- the http client and the row collection ------------------------------------------------------------------


def front(handler: Any) -> Client:
    return Client('https://app.test', transport=httpx.MockTransport(handler))


def test_a_reply_reads_the_error_code_of_the_detail_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={'detail': {'error': 'not_signed_in', 'message': 'x'}})

    reply = front(handler).send('GET', '/curation/projects')
    assert (reply.status, reply.error) == (401, 'not_signed_in')


def test_the_anonymous_collection_sends_no_credential_and_fills_paths() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == '/curation/auth/status':
            return httpx.Response(200, json={})
        return httpx.Response(401, json={'detail': {'error': 'not_signed_in', 'message': ''}})

    ops = [('GET', '/curation/projects/{project}/stats'), ('GET', '/curation/auth/status')]
    rows, placeholders = access.collect_anonymous(front(handler), ops, {'project': 'lib-a'})
    assert [r['status'] for r in rows] == [401, 200]
    assert seen[0].url.path == '/curation/projects/lib-a/stats'
    assert all('cookie' not in r.headers and 'authorization' not in r.headers for r in seen)
    assert placeholders == 0


def test_the_csrf_collection_counts_before_and_after_and_flags_a_change() -> None:
    state = {'rows': 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'GET':
            return httpx.Response(200, json={'n': state['rows']})
        state['rows'] += 1  # a server that does not check the origin
        return httpx.Response(200, json={})

    client = front(handler)
    out = access.csrf_case(
        client,
        name='foreign origin',
        expect='refused',
        method='POST',
        path='/curation/projects/lib-a/library/x',
        headers={'Origin': 'https://evil.test'},
        counter=lambda: client.send('GET', '/count').json()['n'],
    )
    assert out['changed'] is True
    assert judge.judge_csrf([out])['verdict'] == 'fail'


# --- the stack -----------------------------------------------------------------------------------------------


def test_the_live_project_name_and_odd_names_are_refused() -> None:
    for name in ('openprocessor', 'Op Gate', ''):
        with pytest.raises(SystemExit):
            Stack(name, None, None)  # type: ignore[arg-type]


def test_a_command_that_runs_past_its_bound_is_a_stack_error() -> None:
    from scripts.bench._accounts_stack import Result

    calls: list[list[str]] = []

    def runner(argv: Any, timeout: float) -> Result:
        calls.append(list(argv))
        return Result(1, '', 'boom')

    stack = Stack('op-ch13-gate', None, None, runner)  # type: ignore[arg-type]
    with pytest.raises(StackError):
        stack.compose('ps')
    assert calls[0][:4] == ['docker', 'compose', '-p', 'op-ch13-gate']


# --- the bootstrap helpers ----------------------------------------------------------------------------------


def test_a_setup_link_is_found_in_any_text_and_never_echoed_whole() -> None:
    link = 'https://app.test:5184/setup/AbC-123_xyz'
    assert access.find_setup_token(f'Open this once: {link}\n') == 'AbC-123_xyz'
    assert access.find_setup_token('nothing here') is None
    assert 'AbC-123_xyz' not in access.mask(link)


def test_a_setup_link_is_found_in_a_nested_answer() -> None:
    body = {'user': {'id': 'u'}, 'created': {'link': 'https://x.test/setup/TOKEN_1'}}
    assert access.find_setup_token(json.dumps(body)) == 'TOKEN_1'
