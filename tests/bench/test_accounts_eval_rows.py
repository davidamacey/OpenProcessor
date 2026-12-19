"""Chapter 13 evaluation kit (lane EK13): the row logic against recorded answers, no stack.

Every judge is fed an answer a correct server gives (pass) and the answer of the bug the row exists to catch
(fail). The collection code is fed an ``httpx.MockTransport`` that stands in for the front.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_dex as dex,
    _accounts_judge as judge,
    _accounts_judge_creds as jc,
    _accounts_judge_data as jd,
    _accounts_judge_ops as jo,
    _accounts_rows_access as access,
    _accounts_wire as wire,
)
from scripts.bench._accounts_ctx import Ctx, Person
from scripts.bench._accounts_http import Client, Reply
from scripts.bench._accounts_rows_creds import retry_after_s, wait_out_limit
from scripts.bench._accounts_rows_data import grant_source_roots
from scripts.bench._accounts_stack import Stack, StackError
from tests._fake_args import fake_as


REPO = Path(__file__).resolve().parents[2]


def obs(
    method: str, path: str, status: int, error: str | None = None, code: str | None = None
) -> dict[str, Any]:
    return {'method': method, 'path': path, 'status': status, 'error': error, 'code': code}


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


def test_photo_list_operations_follow_the_schema_to_a_photo_tile_and_survive_a_cycle() -> None:
    found = contract.photo_list_ops(SPEC)
    assert found == [('GET', '/curation/projects/{project}/library/timeline/photos')]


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
    assert out['measured']['unexpected'] == []


def test_anonymous_knows_the_public_routes_of_the_product_and_the_link_visitor_404() -> None:
    from src.domain.access import PUBLIC_ROUTES

    assert [r for r in PUBLIC_ROUTES if r not in wire.PUBLIC_OPS] == []
    rows = [obs('GET', '/curation/s/{link_id}/photos', 404, 'share_not_found')]
    assert judge.judge_anonymous(rows, 0)['verdict'] == 'pass'


def test_anonymous_fails_on_a_route_that_answers_without_a_credential() -> None:
    rows = [obs('GET', '/curation/projects', 200), obs('GET', '/curation/projects/x/stats', 404)]
    out = judge.judge_anonymous(rows, placeholders=0)
    assert out['verdict'] == 'fail'
    assert len(out['measured']['unexpected']) == 2


def test_anonymous_fails_when_a_401_carries_another_code() -> None:
    out = judge.judge_anonymous([obs('GET', '/curation/projects', 401, 'session_expired')], 0)
    assert out['verdict'] == 'fail'


def test_anonymous_fails_on_a_public_route_that_errors() -> None:
    out = judge.judge_anonymous([obs('GET', '/curation/auth/status', 500)], 0)
    assert out['verdict'] == 'fail'


def test_a_core_route_the_front_does_not_proxy_is_404_not_served_here_at_the_origin() -> None:
    rows = [
        obs('POST', '/detect', 404, code='not_served_here'),
        obs('GET', '/search/face', 404, code='not_served_here'),
        obs('GET', '/curation/projects', 401, 'not_signed_in'),
    ]
    assert judge.judge_anonymous(rows, placeholders=0)['verdict'] == 'pass'
    for wrong in (obs('POST', '/detect', 401, 'not_signed_in'), obs('POST', '/detect', 404)):
        assert judge.judge_anonymous([wrong], placeholders=0)['verdict'] == 'fail'


def test_a_curation_route_answering_not_served_here_is_a_failure() -> None:
    rows = [obs('GET', '/curation/projects', 404, code='not_served_here')]
    assert judge.judge_anonymous(rows, placeholders=0)['verdict'] == 'fail'


def test_the_not_proxied_set_is_the_namespaces_of_the_nginx_edge() -> None:
    conf = (Path(__file__).resolve().parents[2] / 'frontend' / 'nginx.conf').read_text('utf-8')
    found = re.search(r'location ~ \^/\(([^)]*)\)\(/\|\$\)\|\^/curation\$', conf)
    assert found
    assert set(found.group(1).split('|')) == wire.NOT_PROXIED
    assert wire.not_proxied('/detect')
    assert wire.not_proxied('/analyze')
    assert not wire.not_proxied('/curation/projects')
    assert not wire.not_proxied('/live')


def test_the_api_port_answers_401_to_the_not_proxied_operations() -> None:
    rows = [obs('POST', '/detect', 401, 'not_signed_in'), obs('GET', '/search', 200)]
    out = judge.judge_api_port(rows)
    assert out['verdict'] == 'fail'
    assert out['measured']['wrong'] == ['GET /search -> 200']
    assert judge.judge_api_port(rows[:1])['verdict'] == 'pass'
    assert judge.judge_api_port([])['verdict'] == 'not_measured'


def test_the_public_list_is_the_interface_list() -> None:
    assert ('GET', '/curation/auth/oidc/callback') in wire.PUBLIC_OPS
    assert ('POST', '/curation/auth/setup/{token}/password') in wire.PUBLIC_OPS
    assert ('GET', '/curation/auth/admin_check') not in wire.PUBLIC_OPS


def test_probes_answer_without_a_credential_and_metrics_is_404_on_the_public_port() -> None:
    good = {'/live': 200, '/ready': 200, '/metrics': 404}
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


def test_an_upload_to_a_project_still_building_is_asked_again_until_it_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(access.time, 'sleep', lambda _s: None)
    answers = [409, 409, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        status = answers.pop(0)
        if status == 409:
            return httpx.Response(409, json={'detail': {'error': 'project_building'}})
        return httpx.Response(200, json={})

    reply = access.post_when_built(
        front(handler), '/up', [('images', ('a.jpg', b'x', 'image/jpeg'))], 'k'
    )
    assert (reply.status, answers) == (200, [])


def test_the_state_counter_ignores_the_disk_clock_and_sees_a_real_change() -> None:
    state = {'tick': 0, 'photos': 1}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/stats'):
            state['tick'] += 1
            return httpx.Response(
                200, json={'photos': state['photos'], 'disk': {'computed_at': state['tick']}}
            )
        return httpx.Response(200, json=[])

    ctx = SimpleNamespace(slugs={'a_lib': 'lib-a'})
    read = access._counter(fake_as(Ctx, ctx), front(handler))
    assert read() == read()
    before = read()
    state['photos'] = 2
    assert read() != before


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
            Stack(name, fake_as(Path, None), fake_as(Path, None))


def test_a_command_that_runs_past_its_bound_is_a_stack_error() -> None:
    from scripts.bench._accounts_stack import Result

    calls: list[list[str]] = []

    def runner(argv: Any, timeout: float) -> Result:
        calls.append(list(argv))
        return Result(1, '', 'boom')

    stack = Stack('op-ch13-gate', fake_as(Path, None), fake_as(Path, None), runner)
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


# --- credential rows: sessions, limits, passwords, timing, keys --------------------------------------------

GOOD_COOKIE = '__Host-op_session=abc; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=100'


@pytest.mark.parametrize(
    ('header', 'problem'),
    [
        (GOOD_COOKIE.replace('; Secure', ''), 'not Secure'),
        (GOOD_COOKIE.replace('; HttpOnly', ''), 'not HttpOnly'),
        (GOOD_COOKIE.replace('Lax', 'None'), 'SameSite is not Lax'),
        (GOOD_COOKIE.replace('Path=/', 'Path=/curation'), 'Path is not /'),
        (GOOD_COOKIE + '; Domain=example.test', 'has a Domain'),
        (GOOD_COOKIE.replace('__Host-', ''), f'not named {wire.COOKIE}'),
    ],
)
def test_cookie_problems_names_each_missing_attribute(header: str, problem: str) -> None:
    assert problem in jc.cookie_problems(header)


def test_a_good_cookie_has_no_problem_and_no_cookie_is_one() -> None:
    assert jc.cookie_problems(GOOD_COOKIE) == []
    assert jc.cookie_problems(None) == ['no Set-Cookie']


SESSIONS_OK: dict[str, Any] = {
    'cookie_https': [], 'cookie_localhost': [], 'new_token_after_sign_in': True,
    'new_token_after_step_up': True, 'revoke_latency_s': 0.2, 'sign_out_in_database': True,
    'disabled_ended': True,
}  # fmt: skip


def test_sessions_pass_and_each_break_fails() -> None:
    assert jc.judge_sessions(SESSIONS_OK)['verdict'] == 'pass'
    for key, bad in (('revoke_latency_s', 1.4), ('revoke_latency_s', None), ('disabled_ended', False),
                     ('cookie_localhost', ['not Secure']), ('new_token_after_step_up', False)):  # fmt: skip
        assert jc.judge_sessions({**SESSIONS_OK, key: bad})['verdict'] == 'fail', key


def limit_run(ok: bool = True) -> list[tuple[int, str | None, str | None]]:
    first = [(401, wire.LOGIN_FAILED, None)] * 5
    return [*first, (429, wire.TOO_MANY, '60') if ok else (401, wire.LOGIN_FAILED, None)]


LIMITS_OK: dict[str, Any] = {
    'known': limit_run(), 'unknown': limit_run(), 'pin_locked_after': 5,
    'pin_cumulative': {'wrong': [403] * 15, 'right_refused': [403, 'pin_wrong'], 'right_after_step_up': 200},
    'valkey_down': {'status': 503, 'error': wire.LIMITER_DOWN, 'cookie': False}, 'valkey_back': True,
}  # fmt: skip


def test_limits_pass_on_the_documented_answers() -> None:
    assert jc.judge_limits(LIMITS_OK)['verdict'] == 'pass'


@pytest.mark.parametrize(
    'broken',
    [
        {'known': limit_run(ok=False)},
        {'unknown': limit_run(ok=False)},
        {'known': [(429, wire.TOO_MANY, '1'), *limit_run()[1:]]},
        {'known': [(401, None, None)] * 5 + [(429, wire.TOO_MANY, None)]},
        {'pin_locked_after': None},
        {'valkey_down': {'status': 200, 'error': None, 'cookie': True}},
        {'valkey_back': False},
    ],
)
def test_limits_fail_on_each_wrong_answer(broken: dict[str, Any]) -> None:
    assert jc.judge_limits({**LIMITS_OK, **broken})['verdict'] == 'fail'


def test_argon_params_read_the_encoded_hash_and_keep_nothing_else() -> None:
    hashed = '$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$aGFzaGhhc2g'
    assert jc.argon_params(hashed) == {'variant': 'argon2id', 'm': 65536, 't': 3, 'p': 4}
    assert jc.argon_params('$2b$12$bcrypt') is None


def test_the_expected_parameters_of_the_installed_library_are_argon2id() -> None:
    from argon2 import PasswordHasher

    got = jc.argon_params(PasswordHasher().hash('correct horse battery staple'))
    assert got is not None
    assert got['variant'] == 'argon2id'


EXPECT = {'variant': 'argon2id', 'm': 65536, 't': 3, 'p': 4}
PASSWORDS_OK: dict[str, Any] = {
    'short': (400, wire.PASSWORD_SHORT), 'common': (400, wire.PASSWORD_COMMON),
    'stored': EXPECT, 'after_rehash': EXPECT,
}  # fmt: skip


def test_passwords_pass_when_the_install_has_no_list_and_the_rest_holds() -> None:
    assert jc.judge_passwords({**PASSWORDS_OK, 'common': None}, EXPECT)['verdict'] == 'pass'


def test_passwords_pass_and_fail_on_each_break() -> None:
    assert jc.judge_passwords(PASSWORDS_OK, EXPECT)['verdict'] == 'pass'
    old = {'variant': 'argon2id', 'm': 1024, 't': 1, 'p': 1}
    for broken in (
        {'short': (200, None)},
        {'common': (200, None)},
        {'common': None, 'short': (200, None)},
        {'stored': old},
        {'after_rehash': old},
    ):
        assert jc.judge_passwords({**PASSWORDS_OK, **broken}, EXPECT)['verdict'] == 'fail'


def test_percentile_is_nearest_rank() -> None:
    assert jc.percentile(list(range(1, 101)), 95) == 95
    assert jc.percentile([5.0], 95) == 5.0


def test_timing_bars_are_500_ms_and_ten_percent() -> None:
    fast, base = [100.0] * 100, [10.0] * 60
    assert jc.judge_timing(fast, base, [10.9] * 60)['verdict'] == 'pass'
    assert jc.judge_timing(fast, base, [11.5] * 60)['verdict'] == 'fail'
    assert jc.judge_timing([700.0] * 100, base, base)['verdict'] == 'fail'
    assert jc.judge_timing(fast, base, base, sign_in_refused=1)['verdict'] == 'fail'
    assert jc.judge_timing([], base, base)['verdict'] == 'not_measured'


KEYS_OK: dict[str, Any] = {
    'read': 200, 'writes': [(403, wire.SCOPE_MISSING)] * 2, 'other_library': 404, 'revoked': 401,
    'expired': 401, 'account': [403, 403, 403], 'dump_hits': 0,
}  # fmt: skip


def test_keys_pass_and_fail_on_each_break() -> None:
    assert jc.judge_keys(KEYS_OK)['verdict'] == 'pass'
    breaks: list[dict[str, Any]] = [
        {'read': 403}, {'writes': [(200, None)]}, {'other_library': 200}, {'revoked': 200},
        {'expired': 200}, {'account': [403, 200]}, {'dump_hits': 1}, {'writes': []},
    ]  # fmt: skip
    for broken in breaks:
        assert jc.judge_keys({**KEYS_OK, **broken})['verdict'] == 'fail', broken


def test_a_direct_call_runs_the_snippet_in_the_chosen_container_and_reads_its_answer() -> None:
    from scripts.bench._accounts_direct import direct
    from scripts.bench._accounts_stack import Result

    seen: list[list[str]] = []

    def runner(argv: Any, timeout: float) -> Result:
        seen.append(list(argv))
        answer = {
            'status': 401,
            'body': '{"detail": {"error": "session_expired"}}',
            'headers': {},
            't': 12.5,
        }
        return Result(0, 'noise\n' + json.dumps(answer) + '\n')

    stack = Stack('op-ch13-gate', fake_as(Path, None), fake_as(Path, None), runner)
    reply, ended = direct(
        stack,
        'api',
        2,
        8000,
        'GET',
        '/curation/auth/session',
        {'Cookie': 'x=y'},
        poll_until=401,
        poll_seconds=3,
    )
    assert (reply.status, reply.error, ended) == (401, 'session_expired', 12.5)
    assert seen[0][:7] == ['docker', 'compose', '-p', 'op-ch13-gate', 'exec', '-T', '--index']
    assert seen[0][7] == '2'


# --- data rows: jobs, quota, locked --------------------------------------------------------------------------

JOB = {
    'requested_by_is_a': True,
    'actor_is_a': True,
    'library_is_a': True,
    'key_revoked_within_tick': True,
}
JOBS_OK: dict[str, Any] = {
    'jobs': dict.fromkeys(jd.JOB_KINDS, JOB), 'removed': wire.NOT_A_MEMBER, 'disabled': wire.USER_NOT_ACTIVE,
}  # fmt: skip


def test_jobs_pass_and_fail_when_a_kind_is_missing_or_attributed_to_another() -> None:
    assert jd.judge_jobs(JOBS_OK)['verdict'] == 'pass'
    other = {**JOB, 'requested_by_is_a': False}
    assert (
        jd.judge_jobs({**JOBS_OK, 'jobs': {**JOBS_OK['jobs'], 'vlm': other}})['verdict'] == 'fail'
    )
    assert jd.judge_jobs({**JOBS_OK, 'jobs': {'bulk_ingest': JOB}})['verdict'] == 'fail'
    assert jd.judge_jobs({**JOBS_OK, 'removed': None})['verdict'] == 'fail'
    assert jd.judge_jobs({**JOBS_OK, 'disabled': 'x'})['verdict'] == 'fail'
    assert jd.judge_jobs({'jobs': {}})['verdict'] == 'not_measured'


QUOTA_OK: dict[str, Any] = {
    'quota_bytes': 100, 'over_status': 413, 'over_error': wire.QUOTA, 'kept_after_413': 0,
    'parallel_usage': 90, 'usage': 90, 'uploaded_sum': 90, 'folder_counted': False, 'erase_lowered': True,
}  # fmt: skip


def test_quota_pass_and_fail_on_each_break() -> None:
    assert jd.judge_quota(QUOTA_OK)['verdict'] == 'pass'
    for broken in ({'over_status': 200}, {'kept_after_413': 5}, {'parallel_usage': 101}, {'usage': 80},
                   {'folder_counted': True}, {'erase_lowered': False}):  # fmt: skip
        assert jd.judge_quota({**QUOTA_OK, **broken})['verdict'] == 'fail', broken
    assert jd.judge_quota({**QUOTA_OK, 'folder_counted': None})['verdict'] == 'not_measured'


LOCKED_OK: dict[str, Any] = {
    'leaks': {s: [] for s in jd.LOCKED_SURFACES}, 'locked_count': 30, 'unlocked_count': 30,
    'after_expiry': (403, wire.LOCKED), 'after_lock': (403, wire.LOCKED), 'file_status': 404,
    'moved_out_intact': True,
}  # fmt: skip


def test_locked_pass_and_fail_on_a_leak_a_missed_surface_or_a_wrong_answer() -> None:
    assert jd.judge_locked(LOCKED_OK)['verdict'] == 'pass'
    leaky = {**LOCKED_OK['leaks'], 'search': ['p-1']}
    assert jd.judge_locked({**LOCKED_OK, 'leaks': leaky})['verdict'] == 'fail'
    walked = {k: v for k, v in LOCKED_OK['leaks'].items() if k != 'prints'}
    assert jd.judge_locked({**LOCKED_OK, 'leaks': walked})['verdict'] == 'fail'
    for broken in ({'unlocked_count': 29}, {'after_expiry': (200, None)}, {'after_lock': (200, None)},
                   {'file_status': 200}, {'moved_out_intact': False}):  # fmt: skip
        assert jd.judge_locked({**LOCKED_OK, **broken})['verdict'] == 'fail', broken


def test_locked_ids_are_found_per_surface() -> None:
    found = jd.locked_ids_in({'search': 'x p-1 y', 'map': 'none'}, ['p-1', 'p-2'])
    assert found == {'search': ['p-1'], 'map': []}


def test_every_row_has_a_bar_and_a_function() -> None:
    from scripts.bench import accounts_eval
    from scripts.bench._accounts_bars import BARS, ROWS
    from scripts.bench._accounts_rows import ROW_FUNCS

    assert set(ROW_FUNCS) <= set(ROWS) == set(BARS)
    assert ROWS[-1] == 'limits'  # it stops Valkey: it runs last
    assert 'sessions' in accounts_eval.bars_text()


def test_an_installed_folder_is_checked_against_the_contract_of_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installed folder holds the deploy files only (no contracts/): the preflight reads the contract of
    the checkout the kit runs from, so it does not call every route missing (RR4 fe-passkeys, exit 8)."""
    from scripts.bench import accounts_eval

    installed = tmp_path / 'inst'
    installed.mkdir()
    (installed / 'docker-compose.yml').write_text('services: {}\n')
    seen: dict[str, Any] = {}

    def fake_ctx(_args: Any, _stack: Any, specs: list[dict[str, Any]]) -> object:
        seen['paths'] = {path for spec in specs for path in spec['paths']}
        return object()

    monkeypatch.setattr(accounts_eval, 'Stack', lambda *_a: object())
    monkeypatch.setattr(accounts_eval, 'make_ctx', fake_ctx)
    monkeypatch.setattr(
        accounts_eval, 'run_rows', lambda _ctx, rows: [{'row': r, 'verdict': 'pass'} for r in rows]
    )
    argv = ['--compose-project', 'p', '--work', str(tmp_path / 'w'), '--row', 'bootstrap']
    assert accounts_eval.main([*argv, '--install-dir', str(installed)]) == 0
    assert wire.LOGIN in seen['paths']


# --- single sign-on and passkeys -----------------------------------------------------------------------------

OIDC_OK: dict[str, Any] = dict.fromkeys(jc.OIDC_REQUIRED, True) | {
    'owed': ['quota_claim: not carried by this provider']
}


def test_oidc_passes_when_every_case_holds_and_lists_what_is_owed() -> None:
    out = jc.judge_oidc(OIDC_OK)
    assert out['verdict'] == 'pass'
    assert out['measured']['owed'] == ['quota_claim: not carried by this provider']


@pytest.mark.parametrize('case', jc.OIDC_REQUIRED)
def test_oidc_fails_when_any_case_breaks(case: str) -> None:
    assert jc.judge_oidc({**OIDC_OK, case: False})['verdict'] == 'fail'
    assert jc.judge_oidc({**OIDC_OK, case: None})['verdict'] == 'fail'


def test_the_passkeys_row_gives_the_live_preflight_a_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live tier reads the global health route as a signed-in caller before any test; the row passed only
    the passkey logins, so the preflight answered 401 and every test was skipped (RR13 fe-passkeys)."""
    from scripts.bench import _accounts_rows_sso as sso

    owner = Person('a', 'owner@example.test', 'owner-pw')
    ctx: Any = SimpleNamespace(
        people={'a': owner},
        work=tmp_path,
        options=SimpleNamespace(app_url='https://localhost:5284'),
    )
    (tmp_path / 'state').mkdir()
    monkeypatch.setattr(sso, 'add_person', lambda *_a: Person('k1', 'k1@example.test', 'k1-pw'))
    seen: dict[str, str] = {}

    def fake_run(*_a: Any, env: dict[str, str], **_k: Any) -> None:
        seen.update(env)

    monkeypatch.setattr(sso.subprocess, 'run', fake_run)
    sso.row_passkeys(ctx)
    assert seen['OP_LIVE_OWNER_EMAIL'] == owner.email
    assert Path(seen['OP_LIVE_OWNER_PASSWORD_FILE']).read_text() == owner.password


def test_passkeys_need_every_test_to_run_and_none_skipped() -> None:
    ok = {'tests': 4, 'failures': 0, 'errors': 0, 'skipped': 0}
    assert jc.judge_passkeys(ok)['verdict'] == 'pass'
    for broken in ({'failures': 1}, {'errors': 1}, {'skipped': 1}, {'tests': 2}):
        assert jc.judge_passkeys({**ok, **broken})['verdict'] == 'fail'
    assert jc.judge_passkeys({})['verdict'] == 'not_measured'


def test_a_junit_file_is_summed_and_a_missing_one_is_empty(tmp_path: Any) -> None:
    from scripts.bench._accounts_rows_sso import junit_counts

    path = tmp_path / 'j.xml'
    path.write_text(
        '<testsuites><testsuite tests="4" failures="1" errors="0" skipped="2"/></testsuites>'
    )
    assert junit_counts(path) == {'tests': 4, 'failures': 1, 'errors': 0, 'skipped': 2}
    assert junit_counts(tmp_path / 'none.xml') == {}


def test_dex_subject_is_the_base64url_protobuf_of_user_and_connector() -> None:
    sub = dex.subject('abc', 'local')
    raw = base64.urlsafe_b64decode(sub + '=' * (-len(sub) % 4))
    assert raw == b'\x0a\x03abc\x12\x05local'
    assert '=' not in sub


def test_the_login_snippet_parses() -> None:
    # it runs inside a container: at least it must parse
    assert compile(dex.SNIPPET, 'dex snippet', 'exec').co_filename == 'dex snippet'


def test_the_redirect_addresses_move_to_the_harness_origin() -> None:
    base = (REPO / 'docker/test/dex/config.yaml').read_text()
    moved = dex.with_origin(base, 'https://localhost:5438/')
    assert dex.DEFAULT_ORIGIN not in moved
    assert 'https://localhost:5438/curation/auth/oidc/callback' in moved
    assert 'https://localhost:5438/\n' in moved
    assert dex.with_origin(base, dex.DEFAULT_ORIGIN) == base
    with pytest.raises(ValueError, match='no https://localhost:5184'):
        dex.with_origin(moved, 'https://other.example.test')


def test_a_run_user_is_a_new_static_user_with_its_groups() -> None:
    import yaml

    base = (REPO / 'docker/test/dex/config.yaml').read_text()
    made = dex.with_run_user(
        base, email='run-0a1b@example.test', run='0a1b', password_hash='$2b$12$x', groups=['staff']
    )
    users = yaml.safe_load(made)['staticPasswords']
    assert len(users) == len(yaml.safe_load(base)['staticPasswords']) + 1
    assert users[-1] == {
        'email': 'run-0a1b@example.test',
        'hash': '$2b$12$x',
        'username': 'run-0a1b',
        'userID': '00000000-0000-4000-8000-000000000a1b',
        'groups': ['staff'],
    }
    assert (
        'groups'
        not in yaml.safe_load(
            dex.with_run_user(base, email='r@e.test', run='1', password_hash='h', groups=[])
        )['staticPasswords'][-1]
    )


def test_the_overlay_pins_dex_by_digest_publishes_nothing_and_reads_its_secrets_from_the_environment() -> (
    None
):
    import yaml

    overlay = yaml.safe_load((REPO / 'docker/test/compose.oidc.yml').read_text())
    provider = overlay['services']['dex']
    assert re.search(r'@sha256:[0-9a-f]{64}$', provider['image'])
    assert 'ports' not in provider
    assert provider['environment']['DEX_SESSIONS_ENABLED'] == 'true'
    assert overlay['secrets']['oidc_client_secret'] == {'environment': 'OP_TEST_OIDC_SECRET'}
    config = yaml.safe_load((REPO / 'docker/test/dex/config.yaml').read_text())
    assert all('hashFromEnv' in u and 'hash' not in u for u in config['staticPasswords'])
    assert [u['email'] for u in config['staticPasswords']] == [
        'a@example.test',
        'b@example.test',
        'c@example.test',
    ]
    assert 'sessions' in config  # the end-session endpoint
    assert config['staticClients'][0]['secretEnv'] == 'DEX_CLIENT_SECRET'
    assert set(overlay['services']['api']['environment']) == {'OP_OIDC_CLIENT_SECRET_FILE'}


# --- operations rows -------------------------------------------------------------------------------------------


def test_row_count_differences_ignore_new_tables_and_name_a_changed_one() -> None:
    before = {'photos': 10, 'claims': 5}
    assert jo.row_count_differences(before, {'photos': 10, 'claims': 5, 'users': 1}) == []
    assert jo.row_count_differences(before, {'photos': 9, 'claims': 5}) == ['photos: 10 -> 9']


UPGRADE_OK: dict[str, Any] = {
    'before_setup': (401, 'setup_required'), 'setup_link': True, 'count_differences': [],
    'projects_without_owner': 0, 'walk_ok': True,
}  # fmt: skip


def test_upgrade_passes_and_fails_on_each_break() -> None:
    assert jo.judge_upgrade(UPGRADE_OK)['verdict'] == 'pass'
    breaks: list[dict[str, Any]] = [
        {'before_setup': (401, 'not_signed_in')}, {'setup_link': False}, {'count_differences': ['x: 1 -> 0']},
        {'projects_without_owner': 2}, {'walk_ok': False},
    ]  # fmt: skip
    for broken in breaks:
        assert jo.judge_upgrade({**UPGRADE_OK, **broken})['verdict'] == 'fail', broken


def test_audit_wants_exactly_one_row_per_scenario_and_nothing_secret() -> None:
    kinds = ['sign_in', 'pin_set', 'rate_limited']
    ok: dict[str, Any] = {
        'counts': {'sign_in': 1, 'pin_set': 1, 'rate_limited': None},
        'mutation_refused': True,
        'secret_hits': 0,
        'log_hits': 0,
    }
    out = jo.judge_audit(ok, kinds)
    assert out['verdict'] == 'pass'
    assert out['measured']['owed_to_other_rows'] == ['rate_limited']
    breaks: list[dict[str, Any]] = [
        {'counts': {**ok['counts'], 'sign_in': 2}}, {'counts': {**ok['counts'], 'pin_set': 0}},
        {'counts': {'sign_in': 1, 'pin_set': 1}}, {'mutation_refused': False}, {'secret_hits': 1}, {'log_hits': 3},
    ]  # fmt: skip
    for broken in breaks:
        assert jo.judge_audit({**ok, **broken}, kinds)['verdict'] == 'fail', broken


def test_restore_needs_every_check_true_not_just_unfailed() -> None:
    ok = dict.fromkeys(('new_password_works', 'old_password_refused', 'revoked_key_stays_revoked', 'passkey_stays', 'sessions_ended', 'audit_kept', 'fresh_owner_signs_in'), True)  # fmt: skip
    assert jo.judge_restore(ok)['verdict'] == 'pass'
    assert jo.judge_restore({**ok, 'passkey_stays': None})['verdict'] == 'fail'


def test_header_problems_name_what_a_page_lacks() -> None:
    good = {
        'Strict-Transport-Security': 'max-age=1',
        'Content-Security-Policy': "default-src 'self'",
        'X-Content-Type-Options': 'nosniff',
    }
    assert jo.header_problems(good, hsts=True) == []
    assert (
        jo.header_problems(
            {k: v for k, v in good.items() if k != 'Strict-Transport-Security'}, hsts=False
        )
        == []
    )
    assert 'no Strict-Transport-Security' in jo.header_problems({}, hsts=True)
    assert "CSP allows 'unsafe-eval'" in jo.header_problems(
        {**good, 'Content-Security-Policy': "script-src 'unsafe-eval'"}, hsts=True
    )


def test_headers_judge_the_redirect_the_pages_and_the_console() -> None:
    ok = {'redirect': (301, 'https://lan:5184/'), 'pages': {'/': []}, 'csp_violations': {'/': []}}
    assert jo.judge_headers(ok)['verdict'] == 'pass'
    for broken in (
        {'redirect': (200, '')},
        {'redirect': (301, 'http://lan/')},
        {'pages': {'/': ['no X']}},
        {'csp_violations': {'/': ['blocked']}},
    ):
        assert jo.judge_headers({**ok, **broken})['verdict'] == 'fail', broken
    assert jo.judge_headers({**ok, 'pages': {}})['verdict'] == 'not_measured'


REPORT = {'site': [{'alerts': [
    {'pluginid': '10038', 'name': 'CSP missing', 'riskcode': '2'},
    {'pluginid': '40012', 'alert': 'XSS', 'riskcode': '3'},
    {'pluginid': '10049', 'name': 'Cache', 'riskcode': '1'},
]}]}  # fmt: skip


def test_zap_counts_high_and_medium_less_the_written_exceptions() -> None:
    alerts = jo.zap_alerts(REPORT)
    assert [a['risk'] for a in alerts] == [2, 3, 1]
    out = jo.judge_zap(alerts, {}, scans=2)
    assert (out['verdict'], out['measured']['high'], out['measured']['medium']) == ('fail', 1, 1)
    clean = jo.judge_zap(alerts, {'10038': 'reason', '40012': 'reason'}, scans=2)
    assert clean['verdict'] == 'pass'
    assert clean['measured']['excepted'] == ['10038', '40012']
    assert jo.judge_zap(alerts, {}, scans=1)['verdict'] == 'not_measured'


def test_bind_cost_bars_are_five_percent_on_reads_and_on_the_bulk_keep() -> None:
    old = [1.0] * 100
    reads = {'timeline': ([1.04] * 100, old)}
    keep = {'new_rows_per_s': 960.0, 'old_rows_per_s': 1000.0}
    assert jo.judge_bind_cost(reads, keep)['verdict'] == 'pass'
    assert jo.judge_bind_cost({'timeline': ([1.2] * 100, old)}, keep)['verdict'] == 'fail'
    assert (
        jo.judge_bind_cost(reads, {'new_rows_per_s': 900.0, 'old_rows_per_s': 1000.0})['verdict']
        == 'fail'
    )
    assert jo.judge_bind_cost(reads, {})['verdict'] == 'not_measured'


def test_gateway_wants_a_refusal_for_nobody_a_403_for_a_person_and_a_page_for_the_owner() -> None:
    ok = {p: {'anonymous': 401, 'person': 403, 'owner': 200} for p in ('/grafana/', '/mlflow/')}
    assert jo.judge_gateway(ok)['verdict'] == 'pass'
    assert (
        jo.judge_gateway({'/grafana/': {'anonymous': 302, 'person': 403, 'owner': 200}})['verdict']
        == 'pass'
    )
    for who, bad in (('anonymous', 200), ('person', 200), ('owner', 403)):
        assert jo.judge_gateway({'/grafana/': {**ok['/grafana/'], who: bad}})['verdict'] == 'fail'


def test_proxy_address_wants_each_real_address_and_ignores_a_forged_header() -> None:
    ok = jo.judge_proxy(
        ['10.0.0.2', '10.0.0.3'],
        ['10.0.0.3', '10.0.0.2'],
        '203.0.113.9',
        '10.0.0.2',
        ['10.0.0.2', '10.0.0.3'],
    )
    assert ok['verdict'] == 'pass'
    nginx = jo.judge_proxy(
        ['172.18.0.5', '172.18.0.5'], ['10.0.0.2', '10.0.0.3'], '203.0.113.9', '172.18.0.5', []
    )
    assert nginx['verdict'] == 'fail'
    trusted = jo.judge_proxy(
        ['10.0.0.2', '10.0.0.3'],
        ['10.0.0.2', '10.0.0.3'],
        '203.0.113.9',
        '203.0.113.9',
        ['10.0.0.2', '10.0.0.3'],
    )
    assert trusted['verdict'] == 'fail'


# --- the command line ------------------------------------------------------------------------------------------


def test_every_row_has_a_function_and_the_run_writes_one_json_per_row(tmp_path: Path) -> None:
    from scripts.bench import accounts_eval
    from scripts.bench._accounts_bars import ROWS
    from scripts.bench._accounts_ctx import Ctx, Options
    from scripts.bench._accounts_rows import ROW_FUNCS

    assert set(ROW_FUNCS) == set(ROWS)
    ctx = Ctx(
        Stack('op-ch13-gate', tmp_path, tmp_path),
        tmp_path,
        Options(tmp_path, 'https://app.test', 'https://app.test'),
        [],
        [],
    )
    results = accounts_eval.run_rows(ctx, ['anonymous'])
    written = json.loads((tmp_path / 'anonymous.json').read_text())
    assert results[0]['verdict'] == 'fail'  # no state file: the row could not run, and says so
    assert written['row'] == 'anonymous'
    assert {'bar', 'measured', 'verdict'} <= set(written)
    assert accounts_eval.exit_code(results) == 1
    assert accounts_eval.exit_code([{'verdict': 'not_measured'}]) == 8
    assert accounts_eval.exit_code([{'verdict': 'pass'}]) == 0


def test_the_preflight_names_a_route_or_field_the_contract_lacks() -> None:
    from scripts.bench import accounts_eval

    specs = [
        {
            'paths': {'/curation/auth/login': {}},
            'components': {'schemas': {'LoginRequest': {'properties': {'email': {}}}}},
        }
    ]
    missing = accounts_eval.preflight(specs)
    assert 'route /curation/auth/logout' in missing
    assert 'LoginRequest.password' in missing


def test_a_row_needing_a_flag_it_lacks_fails_naming_the_flag() -> None:
    from scripts.bench._accounts_ctx import Ctx, Options
    from scripts.bench._accounts_rows_ops import row_restore

    ctx = Ctx(
        Stack('op-ch13-gate', Path(), Path()),
        Path(),
        Options(Path(), 'https://a', 'https://a'),
        [],
        [],
    )
    with pytest.raises(RuntimeError, match='--backup-cmd'):
        row_restore(ctx)


# --- the wire as merged (lane c-ekkits) ------------------------------------------------------------------------


def test_a_public_id_is_the_user_id_or_the_key_id_at_any_of_two_levels() -> None:
    assert access._first_id({'user': {'user_id': 'u-1'}, 'setup_link': 'x'}) == 'u-1'
    assert access._first_id({'key': {'key_id': 'k-1'}, 'secret': 's'}) == 'k-1'
    with pytest.raises(RuntimeError):
        access._first_id({'key': {'name': 'x'}})


def test_a_key_call_carries_the_bearer_and_never_the_cookie() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={'set-cookie': f'{wire.COOKIE}=tok; Path=/'}, json={})

    client = front(handler)
    client.send('GET', '/a')
    client.send('GET', '/b', key='op_key')
    client.send('GET', '/c')
    assert 'cookie' not in seen[0].headers
    assert 'cookie' not in seen[1].headers
    assert seen[1].headers['authorization'] == 'Bearer op_key'
    assert wire.COOKIE in seen[2].headers['cookie']
    assert 'authorization' not in seen[2].headers


def make_ctx(
    tmp_path: Path,
    handler: Any,
    *,
    front_sessions: bool = False,
    quiet_remember: bool = False,
    **options: Any,
) -> Ctx:
    from scripts.bench._accounts_ctx import Options

    class _HandlerCtx(Ctx):
        def new_client(self) -> Client:
            return front(handler)

        def session(self, name: str) -> Client:
            return front(handler) if front_sessions else super().session(name)

        def remember(self, secret: str) -> None:
            if not quiet_remember:
                super().remember(secret)

    return _HandlerCtx(
        Stack('op-ch13-gate', tmp_path, tmp_path),
        tmp_path,
        Options(tmp_path, 'https://app.test', 'https://app.test', **options),
        [],
        [],
    )


def test_an_owner_who_is_set_up_signs_in_and_the_setup_link_is_not_used(tmp_path: Path) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == wire.STATUS:
            return httpx.Response(200, json={'setup_required': False})
        if request.url.path == wire.SESSION:
            return httpx.Response(200, json={'user': {'user_id': 'u-owner'}})
        return httpx.Response(200, json={})

    pw = tmp_path / 'pw'
    pw.write_text('owner-secret\n')
    ctx = make_ctx(tmp_path, handler, owner_email='o@x.test', owner_password_file=pw)
    owner = access.setup_owner(ctx)
    assert (owner.email, owner.password, owner.user_id) == ('o@x.test', 'owner-secret', 'u-owner')
    assert wire.LOGIN in paths
    assert not any('/setup/' in p for p in paths)


def test_an_owner_who_is_set_up_without_credentials_is_refused_by_name(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'setup_required': False})

    with pytest.raises(RuntimeError, match='--owner-email'):
        access.setup_owner(make_ctx(tmp_path, handler))


def test_a_pending_owner_redeems_the_setup_link(tmp_path: Path) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == wire.STATUS:
            return httpx.Response(200, json={'setup_required': True})
        if request.url.path == wire.SESSION:
            return httpx.Response(200, json={'user': {'user_id': 'u-new'}})
        return httpx.Response(200, json={})

    ctx = make_ctx(tmp_path, handler, setup_link='https://app.test/setup/TOKEN_9')
    assert access.setup_owner(ctx).user_id == 'u-new'
    assert wire.SETUP_PASSWORD.format(token='TOKEN_9') in paths


def test_the_library_wire_id_comes_from_the_key_page_by_display_name() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == wire.PROJECTS:
            return httpx.Response(
                200, json={'projects': [{'slug': 'ek13-a', 'display_name': 'EK13 A'}]}
            )
        return httpx.Response(
            200, json={'library_options': [{'label': 'EK13 A', 'value': 'lib-uuid'}]}
        )

    assert access.library_wire_id(front(handler), 'ek13-a') == 'lib-uuid'


# --- the key row searches a stream, never a whole dump in memory --------------------------------------------


def test_a_secret_split_across_two_chunks_is_found_once() -> None:
    from scripts.bench._accounts_stack import count_in_chunks

    chunks = [b'xx op_SECRET', b'_tail yy op_SEC', b'RET_tail zz', b'nothing']
    assert count_in_chunks(iter(chunks), ['op_SECRET_tail']) == 2
    assert (
        count_in_chunks(iter([b'aaa', b'aaa']), ['aa']) == 3
    )  # overlapping tail is not counted twice
    assert count_in_chunks(iter([b'abc']), []) == 0


def test_the_dump_is_streamed_through_the_streamer_and_bounded_by_its_timeout(
    tmp_path: Path,
) -> None:
    seen: list[Any] = []

    def streamer(argv: Any, timeout: float) -> Any:
        seen.append((list(argv), timeout))
        yield b'COPY api_keys ... hash $argon2id$ '
        yield b' leaked-pass'
        yield b'word '

    stack = Stack('op-ch13-gate', tmp_path, tmp_path, streamer=streamer)
    assert stack.dump_hits(['leaked-password', 'absent']) == 1
    argv, timeout = seen[0]
    assert argv[:4] == ['docker', 'compose', '-p', 'op-ch13-gate']
    assert 'pg_dump' in argv
    assert timeout > 0


def test_the_keys_row_holds_no_dump_in_memory() -> None:
    import inspect

    from scripts.bench import _accounts_rows_creds as creds

    source = inspect.getsource(creds.row_keys)
    assert 'pg_dump' not in source
    assert '.stdout' not in source


# --- the csrf row explains its verdict ---------------------------------------------------------------------------


def test_csrf_prints_the_status_of_every_case() -> None:
    cases = [
        {'name': 'a', 'expect': 'refused', 'status': 403, 'error': wire.CSRF, 'set_cookie': False,
         'acao': None, 'changed': False},
        {'name': 'b', 'expect': 'refused', 'status': 405, 'error': None, 'set_cookie': False,
         'acao': None, 'changed': False},
    ]  # fmt: skip
    out = judge.judge_csrf(cases)
    assert out['verdict'] == 'fail'
    assert [(c['name'], c['status'], c['error']) for c in out['measured']['statuses']] == [
        ('a', 403, wire.CSRF),
        ('b', 405, None),
    ]


# --- the locked row reads the file route that needs only a project and an image -----------------------------------


def test_the_file_route_is_the_one_with_only_project_and_image_placeholders(tmp_path: Path) -> None:
    from scripts.bench._accounts_rows_data import _file_status

    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200)

    ctx = make_ctx(tmp_path, handler)
    ctx.slugs['a_lib'] = 'lib-a'
    ctx.ops = [
        ('GET', '/curation/projects/{project}/library/albums/{album_id}/thumb/{image_id}'),
        ('GET', '/curation/projects/{project}/library/photos/{image_id}/original'),
    ]
    assert _file_status(ctx, front(handler), 'img-1') == 200
    assert paths == ['/curation/projects/lib-a/library/photos/img-1/original']


# --- the limiter after the timing row ----------------------------------------------------------------------


def _reply(status: int, retry_after: str | None = None) -> Reply:
    headers = httpx.Headers({'retry-after': retry_after} if retry_after else {})
    return Reply(status, headers, '')


def test_the_wait_after_the_timing_row_honours_each_retry_after_and_stops_at_a_free_answer() -> (
    None
):
    answers = iter([_reply(429, '4'), _reply(429, '2'), _reply(200)])
    waits: list[float] = []
    clock = {'now': 0.0}

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        clock['now'] += seconds

    waited = wait_out_limit(lambda: next(answers), sleep=sleep, clock=lambda: clock['now'])
    assert waits == [4.0, 2.0]
    assert waited == 6.0


def test_the_wait_is_bounded_and_a_missing_retry_after_is_one_second() -> None:
    assert retry_after_s(_reply(429)) == 1.0
    assert retry_after_s(_reply(429, 'Wed, 21 Oct 2026 07:28:00 GMT')) == 1.0
    clock = {'now': 0.0}

    def sleep(seconds: float) -> None:
        clock['now'] += seconds

    calls: list[int] = []

    def always_limited() -> Reply:
        calls.append(1)
        return _reply(429, '30')

    wait_out_limit(always_limited, bound_s=70, sleep=sleep, clock=lambda: clock['now'])
    assert clock['now'] == 60.0
    assert len(calls) == 3


# --- the library tool's failure ----------------------------------------------------------------------------


def test_a_failing_library_tool_names_its_stderr_and_hides_the_key() -> None:
    done = subprocess.CompletedProcess(
        ['x'],
        2,
        stdout='loading\n',
        stderr='Traceback ...\nValueError: op_abcd1234_SECRETSECRETSECRETSE',
    )
    text = access.tool_failure(
        ['run', '--project', 'lib'], done, 'op_abcd1234_SECRETSECRETSECRETSE'
    )
    assert 'exited 2' in text
    assert 'ValueError' in text
    assert 'SECRETSECRET' not in text
    assert '<key>' in text


# --- the quota person's source folders -----------------------------------------------------------------------


def _quota_ctx(roots: list[str], seen: list[httpx.Request]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith('/admin/source_roots'):
            return httpx.Response(
                200,
                json={'roots': [{'root_name': r, 'label': r, 'granted_count': 0} for r in roots]},
            )
        return httpx.Response(204)

    owner = Person('a', 'a@example.test', 'pw-a')
    return SimpleNamespace(session=lambda _name: front(handler), people={'a': owner})


def test_the_quota_person_is_granted_every_offered_source_folder_after_a_step_up() -> None:
    seen: list[httpx.Request] = []
    person = Person('q1', 'q1@example.test', 'pw', user_id='u-1')
    assert grant_source_roots(_quota_ctx(['family', 'work'], seen), person) is True
    assert [(r.method, r.url.path) for r in seen] == [
        ('GET', '/curation/admin/source_roots'),
        ('POST', '/curation/auth/reauth'),
        ('PUT', '/curation/admin/users/u-1/source_roots'),
    ]
    assert json.loads(seen[-1].content) == {'root_names': ['family', 'work']}


def test_an_install_that_offers_no_source_folder_leaves_the_folder_step_unmeasured() -> None:
    seen: list[httpx.Request] = []
    person = Person('q1', 'q1@example.test', 'pw', user_id='u-1')
    assert grant_source_roots(_quota_ctx([], seen), person) is False
    assert len(seen) == 1


# --- kit defects found on w26 (K13-1, K13-2, K13-3) ------------------------------------------------------------


def test_the_state_counter_ignores_the_read_clocks_of_sessions_and_keys() -> None:
    reads = {'n': 0}

    def handler(request: httpx.Request) -> httpx.Response:
        reads['n'] += 1
        if request.url.path.endswith('/stats'):
            return httpx.Response(200, json={'photos': 1})
        if request.url.path == wire.ACCOUNT_SESSIONS:
            return httpx.Response(
                200, json={'sessions': [{'session_id': 's1', 'last_seen_at': f't{reads["n"]}'}]}
            )
        if request.url.path == wire.ACCOUNT_KEYS:
            return httpx.Response(
                200,
                json={'keys': [{'key_id': 'k1', 'revoked_at': None, 'last_used_at': reads['n']}]},
            )
        return httpx.Response(200, json=[])

    read = access._counter(fake_as(Ctx, SimpleNamespace(slugs={'a_lib': 'lib-a'})), front(handler))
    assert read() == read()


def test_the_state_counter_still_sees_a_key_revoked() -> None:
    state: dict[str, str | None] = {'revoked': None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == wire.ACCOUNT_KEYS:
            return httpx.Response(
                200, json={'keys': [{'key_id': 'k1', 'revoked_at': state['revoked']}]}
            )
        return httpx.Response(200, json={})

    read = access._counter(fake_as(Ctx, SimpleNamespace(slugs={'a_lib': 'lib-a'})), front(handler))
    before = read()
    state['revoked'] = 'now'
    assert read() != before


def test_a_200_upload_with_a_failed_file_stores_nothing() -> None:
    from scripts.bench._accounts_rows_data import stored_image_ids

    lost = Reply(
        200,
        httpx.Headers(),
        json.dumps(
            {'results': [{'status': 'failed', 'error_kind': 'quota_exceeded', 'image_id': ''}]}
        ),
    )
    won = Reply(
        200, httpx.Headers(), json.dumps({'results': [{'status': 'success', 'image_id': 'i1'}]})
    )
    refused = Reply(413, httpx.Headers(), '{}')
    assert stored_image_ids(lost) == []
    assert stored_image_ids(won) == ['i1']
    assert stored_image_ids(refused) == []


def _usage_front(usages: list[int], sent: list[tuple[str, str]]) -> Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == wire.ACCOUNT_USAGE:
            return httpx.Response(
                200, json={'used': usages.pop(0) if len(usages) > 1 else usages[0]}
            )
        sent.append((request.method, request.url.path))
        return httpx.Response(200, json={})

    return front(handler)


def test_the_erase_probe_waits_for_the_usage_to_move(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.bench import _accounts_rows_data as data

    monkeypatch.setattr(data.time, 'sleep', lambda _s: None)
    sent: list[tuple[str, str]] = []
    client = _usage_front([500, 500, 500, 400], sent)  # the job ends a few reads after the erase
    assert data._erase_lowers(client, 'lib-a', ['img-1']) is True
    assert any(path.endswith('/trash/empty') for _m, path in sent)


def test_the_erase_probe_gives_up_after_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.bench import _accounts_rows_data as data

    clock = {'now': 0.0}
    monkeypatch.setattr(data.time, 'monotonic', lambda: clock['now'])
    monkeypatch.setattr(data.time, 'sleep', lambda s: clock.__setitem__('now', clock['now'] + s))
    assert data._erase_lowers(_usage_front([500], []), 'lib-a', ['img-1']) is False


def test_the_erase_probe_without_an_uploaded_photo_erases_nothing() -> None:
    from scripts.bench import _accounts_rows_data as data

    sent: list[tuple[str, str]] = []
    assert data._erase_lowers(_usage_front([500], sent), 'lib-a', []) is None
    assert sent == []
