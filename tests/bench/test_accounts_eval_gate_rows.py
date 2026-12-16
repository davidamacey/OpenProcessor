"""Chapter 13 evaluation kit, the gate-stack rows (lane c-kit13): the PIN cap, the gateway, proxy_address, restore, zap and
oidc_claims against recorded answers and a fake stack runner, no stack. The helpers are those of ``test_accounts_eval_rows``."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _accounts_judge_creds as jc,
    _accounts_judge_ops as jo,
    _accounts_wire as wire,
)
from scripts.bench._accounts_ctx import Person
from scripts.bench._accounts_stack import Stack, StackError
from tests.bench.test_accounts_eval_rows import LIMITS_OK, front, make_ctx


if TYPE_CHECKING:
    from pathlib import Path


# --- the PIN cumulative cap and the plain localhost address ------------------------------------------------


def _pin_ctx(
    tmp_path: Path, handler: Any, calls: list[list[str]], state: dict[str, Any] | None = None
) -> Any:
    from scripts.bench._accounts_stack import Result

    def runner(argv: Any, timeout: float) -> Result:
        calls.append(list(argv))
        text = ' '.join(argv)
        if 'update user_sessions' in text and state is not None:
            state['stepped_up'] = False  # the database now says the step-up is an hour old
        if 'psql' in text and 'select user_key' in text:
            return Result(0, '7\n')
        return Result(0, '3\n' if 'valkey-cli' in text else '1\n')

    ctx = make_ctx(tmp_path, handler)
    ctx.stack = Stack('op-ch13-gate', tmp_path, tmp_path, runner=runner)
    ctx.people = {'l1': Person('l1', 'l1@example.test', 'pw-l1')}
    return ctx


def _pin_server(capped: bool = True) -> tuple[Any, dict[str, Any]]:
    """The answers of the product: a wrong PIN is 403, the right one is refused at 15 wrong tries until a step-up."""
    state: dict[str, Any] = {'wrong': 0, 'stepped_up': False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == wire.REAUTH:
            state['stepped_up'] = True
            return httpx.Response(204)
        if request.url.path == wire.ACCOUNT_UNLOCK:
            if json.loads(request.content)['pin'] == '000000':
                state['wrong'] += 1
                return httpx.Response(403, json={'detail': {'error': 'pin_wrong'}})
            if capped and state['wrong'] >= 15 and not state['stepped_up']:
                return httpx.Response(403, json={'detail': {'error': 'pin_wrong'}})
            return httpx.Response(200, json={})
        return httpx.Response(204)

    return handler, state


def test_the_pin_cap_row_ages_the_step_up_and_passes_each_window_by_deleting_its_key(
    tmp_path: Path,
) -> None:
    from scripts.bench._accounts_rows_creds import pin_cumulative

    calls: list[list[str]] = []
    handler, state = _pin_server()
    ctx = _pin_ctx(tmp_path, handler, calls, state)
    out = pin_cumulative(ctx, front(handler), 'l1', '482913')
    assert out == {
        'wrong': [403] * 15,
        'right_refused': [403, 'pin_wrong'],
        'right_after_step_up': 200,
    }
    text = [' '.join(c) for c in calls]
    assert any("update user_sessions set reauth_at = now() - interval '1 hour'" in t for t in text)
    assert any('*LIMITER/7/5/15/minute' in t for t in text)
    assert (
        sum('valkey-cli' in t for t in text) == 3
    )  # between windows one and two, two and three, before the right PIN


def test_limits_fail_when_the_right_pin_is_not_refused_after_fifteen_wrong_tries() -> None:
    ok = {'wrong': [403] * 15, 'right_refused': [403, 'pin_wrong'], 'right_after_step_up': 200}
    assert jc.judge_limits({**LIMITS_OK, 'pin_cumulative': ok})['verdict'] == 'pass'
    for bad in (
        {**ok, 'right_refused': [200, None]},
        {**ok, 'right_after_step_up': 403},
        {**ok, 'wrong': [403] * 10 + [429] * 5},
    ):
        assert jc.judge_limits({**LIMITS_OK, 'pin_cumulative': bad})['verdict'] == 'fail'
    without = {k: v for k, v in LIMITS_OK.items() if k != 'pin_cumulative'}
    assert jc.judge_limits(without)['verdict'] == 'fail'


@pytest.mark.parametrize('pattern', ['*; rm -rf /', 'a b', '$(id)', ''])
def test_a_key_glob_with_anything_but_key_characters_is_refused(
    pattern: str, tmp_path: Path
) -> None:
    with pytest.raises(StackError):
        Stack('op-ch13-gate', tmp_path, tmp_path).valkey_forget(pattern)


def test_the_sessions_row_asks_the_plain_localhost_address_the_run_names(tmp_path: Path) -> None:
    from scripts.bench._accounts_rows_creds import LOCALHOST_URL, localhost_url

    assert localhost_url(make_ctx(tmp_path, lambda r: httpx.Response(200))) == LOCALHOST_URL
    named = make_ctx(
        tmp_path, lambda r: httpx.Response(200), extra={'localhost_url': 'http://localhost:14701'}
    )
    assert localhost_url(named) == 'http://localhost:14701'


# --- the gateway row: the owner's 200 needs an upstream, or the row says why it cannot be measured --------------


def _no_upstream(answers_owner: int = 502) -> dict[str, dict[str, int]]:
    return {
        p: {'anonymous': 302, 'person': 403, 'owner': answers_owner}
        for p in ('/grafana/', '/mlflow/')
    }


def test_a_gateway_without_upstreams_is_not_measured_and_names_why_never_a_pass() -> None:
    why = {
        '/grafana/': 'no running service "grafana"',
        '/mlflow/': 'no running service "curation-mlflow"',
    }
    out = jo.judge_gateway(_no_upstream(), why)
    assert out['verdict'] == 'not_measured'
    assert out['measured']['owner_not_measured'] == why


def test_a_502_for_the_owner_where_an_upstream_runs_is_a_fail_and_a_wrong_auth_answer_still_fails_a_skipped_row() -> (
    None
):
    assert (
        jo.judge_gateway(_no_upstream(), {'/grafana/': 'gone'})['verdict'] == 'fail'
    )  # /mlflow/ has its upstream
    broken = {'/grafana/': {'anonymous': 200, 'person': 403, 'owner': 502}}
    assert jo.judge_gateway(broken, {'/grafana/': 'gone'})['verdict'] == 'fail'


def test_the_missing_upstreams_are_the_services_nginx_proxies_to_that_do_not_run(
    tmp_path: Path,
) -> None:
    from scripts.bench._accounts_rows_ops import missing_upstreams
    from scripts.bench._accounts_stack import Result

    ctx = make_ctx(tmp_path, lambda r: httpx.Response(200))
    ctx.stack = Stack(
        'op-ch13-gate',
        tmp_path,
        tmp_path,
        runner=lambda argv, timeout: Result(0, 'api\ngrafana\nprometheus\n'),
    )
    assert list(missing_upstreams(ctx)) == ['/mlflow/']
    assert 'curation-mlflow' in missing_upstreams(ctx)['/mlflow/']
    ctx.stack = Stack(
        'op-ch13-gate', tmp_path, tmp_path, runner=lambda argv, timeout: Result(0, 'api\n')
    )
    assert sorted(missing_upstreams(ctx)) == ['/grafana/', '/mlflow/', '/prometheus/']


# --- proxy_address from two Docker networks -----------------------------------------------------------------


def _proxy_ctx(
    tmp_path: Path, sources: dict[str, str], audit: list[str], calls: list[list[str]], **extra: Any
) -> Any:
    from scripts.bench._accounts_stack import Result

    def runner(argv: Any, timeout: float) -> Result:
        calls.append(list(argv))
        text = ' '.join(argv)
        if 'psql' in text:
            return Result(0, '\n'.join(audit) + '\n')
        service = next(s for s in sources if f' {s} python ' in text)
        return Result(0, json.dumps({'source': sources[service], 'status': 200}) + '\n')

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'sessions': [{'ip': a} for a in sources.values()]})

    ctx = make_ctx(tmp_path, handler, front_sessions=True, extra=extra)
    ctx.stack = Stack('op-ch13-gate', tmp_path, tmp_path, runner=runner)
    ctx.people = {'px1': Person('px1', 'px1@example.test', 'pw')}
    return ctx


def test_proxy_address_signs_in_from_a_container_on_each_network_and_reads_each_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.bench import _accounts_rows_ops as rows_ops

    monkeypatch.setattr(rows_ops, 'add_person', lambda ctx, name: ctx.people['px1'])
    calls: list[list[str]] = []
    sources = {'api': '172.30.0.5', 'probe-client': '172.31.0.9'}
    # newest first: the forged sign-in (from the first client), then the second client, then the first
    ctx = _proxy_ctx(
        tmp_path,
        sources,
        ['172.30.0.5', '172.31.0.9', '172.30.0.5'],
        calls,
        client_services=['api', 'probe-client'],
    )
    out = rows_ops.row_proxy_address(ctx)
    assert out['verdict'] == 'pass', out['measured']
    assert out['measured']['expected'] == ['172.31.0.9', '172.30.0.5']
    logins = [c for c in calls if 'python' in c]
    assert len(logins) == 3  # one per network, then the forged header from the first
    assert 'https://app.test:8080' in logins[0][-1]  # the public name, the port inside the edge
    assert '203.0.113.9' in logins[2][-1]


def test_proxy_address_with_both_containers_on_one_network_is_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.bench import _accounts_rows_ops as rows_ops

    monkeypatch.setattr(rows_ops, 'add_person', lambda ctx, name: ctx.people['px1'])
    sources = {'api': '172.30.0.5', 'jobs-worker': '172.30.0.5'}
    ctx = _proxy_ctx(
        tmp_path, sources, ['172.30.0.5'] * 3, [], client_services=['api', 'jobs-worker']
    )
    assert rows_ops.row_proxy_address(ctx)['verdict'] == 'fail'


def test_a_refused_sign_in_is_a_failed_proxy_row() -> None:
    args = (
        ['10.0.0.2', '10.0.0.3'],
        ['10.0.0.3', '10.0.0.2'],
        '203.0.113.9',
        '10.0.0.2',
        ['10.0.0.2', '10.0.0.3'],
    )
    assert jo.judge_proxy(*args, statuses=[200, 200, 200])['verdict'] == 'pass'
    assert jo.judge_proxy(*args, statuses=[200, 429, 200])['verdict'] == 'fail'


# --- the restore row's three checks, the zap target and the claims row -----------------------------------------


def _restore_ctx(tmp_path: Path, calls: list[str], *, keeps: bool) -> Any:
    """A stack whose restore keeps (or loses) what was added after the backup point."""
    from scripts.bench._accounts_stack import Result

    state = {'passkeys': 0, 'audit': 3}

    def runner(argv: Any, timeout: float) -> Result:
        text = ' '.join(argv)
        calls.append(text)
        if 'insert into passkeys' in text:
            state['passkeys'] = 1
            return Result(0, '1\n')
        if "name = 'restore kit'" in text:
            return Result(0, f'{state["passkeys"]}\n')
        if 'from audit_events' in text:
            return Result(0, f'{state["audit"]}\n')
        if 'restore' in text and 'psql' not in text and not keeps:
            state['passkeys'] = 0
            state['audit'] = 1
        return Result(0, '')

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == wire.ACCOUNT_KEYS and request.method == 'POST':
            return httpx.Response(201, json={'key_id': 'k-1', 'secret': 'op_abcdefgh_' + 'x' * 24})
        if request.url.path == wire.LOGIN:
            ok = json.loads(request.content)['password'].endswith('Z9')
            return httpx.Response(200 if ok else 401, json={'detail': {'error': 'login_failed'}})
        if request.url.path in (wire.SESSION, wire.PROJECTS):
            return httpx.Response(401, json={'detail': {'error': 'not_signed_in'}})
        return httpx.Response(204)

    ctx = make_ctx(
        tmp_path,
        handler,
        front_sessions=True,
        quiet_remember=True,
        extra={'backup_cmd': 'backup', 'restore_cmd': 'restore', 'fresh_restore_cmd': 'fresh'},
    )
    ctx.stack = Stack('op-ch13-gate', tmp_path, tmp_path, runner=runner)
    ctx.people = {'a': Person('a', 'a@example.test', 'pw-a')}
    return ctx


def test_the_restore_row_measures_the_key_the_passkey_and_the_audit_rows_it_used_to_leave_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.bench import _accounts_rows_ops as rows_ops

    def person(ctx: Any, name: str) -> Person:
        ctx.people[name] = Person(name, f'{name}@example.test', 'pw-' + name + 'x')
        return ctx.people[name]

    monkeypatch.setattr(rows_ops, 'add_person', person)
    monkeypatch.setattr(rows_ops, 'make_key_with_id', lambda ctx, name, scopes: ('op_key', 'k-1'))
    monkeypatch.setattr(rows_ops, 'reauth', lambda client, who: None)
    calls: list[str] = []
    kept = rows_ops.row_restore(_restore_ctx(tmp_path, calls, keeps=True))
    assert {
        k: kept['measured'][k] for k in ('passkey_stays', 'audit_kept', 'revoked_key_stays_revoked')
    } == {
        'passkey_stays': True,
        'audit_kept': True,
        'revoked_key_stays_revoked': True,
    }
    lost = rows_ops.row_restore(_restore_ctx(tmp_path, [], keeps=False))
    assert lost['verdict'] == 'fail'
    assert 'passkey_stays' in lost['measured']['failed']
    assert 'audit_kept' in lost['measured']['failed']


def test_the_zap_row_scans_the_target_the_container_reaches_not_the_public_port(
    tmp_path: Path,
) -> None:
    from scripts.bench.accounts_eval import build_parser

    args = build_parser().parse_args(['--zap-target', 'https://gate.example.org:8080'])
    assert args.zap_target == 'https://gate.example.org:8080'


def test_the_claims_authorization_names_the_person_and_the_claims_after_the_apps_own_parameters() -> (
    None
):
    from urllib.parse import parse_qs, urlparse

    from scripts.bench._accounts_rows_claims import authorization_url

    url = authorization_url(
        'http://fake-oidc:5556/idp/authorize?state=s&nonce=n',
        'p@example.test',
        'sub-1',
        fake_aud='"x"',
    )
    query = parse_qs(urlparse(url).query)
    assert query['state'] == ['s']
    assert query['fake_email'] == ['p@example.test']
    assert query['fake_sub'] == ['sub-1']
    assert query['fake_aud'] == ['"x"']


def test_the_claims_row_refuses_to_run_against_another_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.bench import _accounts_rows_claims as claims
    from scripts.bench._accounts_rows_claims import row_oidc_claims

    monkeypatch.setattr(claims, 'set_provider', lambda *_a, **_k: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(303, headers={'location': 'http://dex:5556/dex/auth?state=s'})

    with pytest.raises(RuntimeError, match=r'compose\.oidc-claims\.yml'):
        row_oidc_claims(make_ctx(tmp_path, handler))


def test_the_claims_judge_needs_every_case_and_a_missing_one_is_a_miss() -> None:
    ok = dict.fromkeys(jc.OIDC_CLAIMS_REQUIRED, True)
    assert jc.judge_oidc_claims(ok)['verdict'] == 'pass'
    for case in jc.OIDC_CLAIMS_REQUIRED:
        assert jc.judge_oidc_claims({**ok, case: False})['verdict'] == 'fail'
        assert jc.judge_oidc_claims({k: v for k, v in ok.items() if k != case})['verdict'] == 'fail'
    assert jc.judge_oidc_claims({})['verdict'] == 'not_measured'


def test_the_claims_walk_records_each_forgery_as_refused_only_when_no_account_was_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.bench import _accounts_rows_claims as claims

    accounts = {'made': 0}
    monkeypatch.setattr(
        claims,
        '_login',
        lambda ctx, email, sub, **fake: (
            None,
            SimpleNamespace(
                status=303, set_cookies=[], headers={'location': '/login?error=oidc_failed'}
            ),
        ),
    )
    monkeypatch.setattr(claims, '_accounts', lambda ctx, email: accounts['made'])
    no_ctx: Any = None  # the stubbed _login and _accounts never read it
    walk = claims._forgery_walk(no_ctx)
    assert set(walk) == {f'{name}_refused' for name, _ in claims.FORGERIES}
    assert all(walk.values())
    accounts['made'] = 1  # a forged token that still made an account is not a refusal
    assert not any(claims._forgery_walk(no_ctx).values())


def test_the_kit_sets_the_provider_through_the_admin_settings_route_after_a_step_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as jsonlib

    from scripts.bench import _accounts_provider as provider
    from scripts.bench._accounts_ctx import Person

    seen: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = jsonlib.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, body))
        if request.url.path.endswith('/admin/settings') and request.method == 'GET':
            return httpx.Response(200, json={'revision': 4})
        return httpx.Response(200, json={})

    monkeypatch.setattr(provider.time, 'sleep', lambda _s: None)
    ctx = make_ctx(tmp_path, handler, front_sessions=True)
    ctx.people['a'] = Person('a', 'a@example.test', 'a password')
    provider.set_provider(ctx, 'http://fake-oidc:5556/idp', quota_claim='quota_gib')
    assert [(m, p.rsplit('/', 2)[-2:]) for m, p, _ in seen] == [
        ('POST', ['auth', 'reauth']),
        ('GET', ['admin', 'settings']),
        ('PATCH', ['admin', 'settings']),
    ]
    sent = seen[-1][2]
    assert sent['expected_revision'] == 4
    assert sent['sign_in']['oidc_issuer'] == 'http://fake-oidc:5556/idp'
    assert sent['sign_in']['oidc_quota_claim'] == 'quota_gib'
    assert sent['sign_in']['oidc_allow_http'] is True
