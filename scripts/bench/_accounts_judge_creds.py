"""Verdicts of the credential rows: sessions, limits, passwords, timing, keys (lane EK13). Pure; no network."""

from __future__ import annotations

import math
import re
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_bars import BARS
from scripts.bench._accounts_judge import SHOWN, verdict


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

REVOKE_SECONDS = 1.0
SIGN_IN_P95_MS = 500.0
LOAD_TOLERANCE = 1.10
FAILED_BEFORE_LIMIT = 5
_ARGON = re.compile(r'^\$(argon2[a-z]*)\$v=\d+\$m=(\d+),t=(\d+),p=(\d+)\$')


def cookie_problems(set_cookie: str | None) -> list[str]:
    """What is wrong with the session cookie of one ``Set-Cookie`` header (empty list: nothing)."""
    if not set_cookie:
        return ['no Set-Cookie']
    jar: SimpleCookie = SimpleCookie()
    jar.load(set_cookie)
    if wire.COOKIE not in jar:
        return [f'not named {wire.COOKIE}']
    morsel = jar[wire.COOKIE]
    problems = []
    if not morsel['secure']:
        problems.append('not Secure')
    if not morsel['httponly']:
        problems.append('not HttpOnly')
    if str(morsel['samesite']).lower() != 'lax':
        problems.append('SameSite is not Lax')
    if morsel['path'] != '/':
        problems.append('Path is not /')
    if morsel['domain']:
        problems.append('has a Domain')
    return problems


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def judge_sessions(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o``: cookie problems on https and on localhost, token changes, revoke latency, sign-out and disable."""
    failed = [k for k in ('cookie_https', 'cookie_localhost') if o.get(k) != []]
    failed += [
        k
        for k in (
            'new_token_after_sign_in',
            'new_token_after_step_up',
            'sign_out_in_database',
            'disabled_ended',
        )
        if o.get(k) is not True
    ]
    latency = o.get('revoke_latency_s')
    if latency is None or latency > REVOKE_SECONDS:
        failed.append('revoke_latency_s')
    return verdict(BARS['sessions'], dict(o) | {'failed': failed}, not failed, judged=bool(o))


def judge_limits(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o``: ``known`` and ``unknown`` are the six sign-in answers ``(status, error, retry_after)``; PIN and Valkey."""
    failed = []
    for who in ('known', 'unknown'):
        answers = o.get(who) or []
        first, last = answers[:FAILED_BEFORE_LIMIT], answers[FAILED_BEFORE_LIMIT:]
        if len(answers) != FAILED_BEFORE_LIMIT + 1 or any(
            (a[0], a[1]) != (401, wire.LOGIN_FAILED) for a in first
        ):
            failed.append(f'{who}: the first five are not 401')
        elif last[0][0] != 429 or last[0][1] != wire.TOO_MANY or not last[0][2]:
            failed.append(f'{who}: the sixth is not 429 with Retry-After')
    if o.get('pin_locked_after') != FAILED_BEFORE_LIMIT:
        failed.append('pin does not lock after 5 wrong tries')
    cap = o.get('pin_cumulative') or {}
    if (
        cap.get('wrong') != [403] * 3 * FAILED_BEFORE_LIMIT
        or cap.get('right_refused') != [403, 'pin_wrong']
        or cap.get('right_after_step_up') != 200
    ):
        failed.append(
            'pin: 15 wrong tries over three windows do not refuse the right PIN until a step-up'
        )
    down = o.get('valkey_down') or {}
    if (down.get('status'), down.get('error')) != (503, wire.LIMITER_DOWN) or down.get('cookie'):
        failed.append('valkey stopped: not 503 rate_limiter_unavailable without a cookie')
    if o.get('valkey_back') is not True:
        failed.append('valkey did not come back healthy')
    return verdict(
        BARS['limits'], dict(o) | {'failed': failed}, not failed, judged=bool(o.get('known'))
    )


def argon_params(encoded: str) -> dict[str, Any] | None:
    """Variant, memory (KiB), time and parallelism of an encoded Argon2 hash; the hash itself is not kept."""
    found = _ARGON.match(encoded)
    if not found:
        return None
    return {'variant': found[1], 'm': int(found[2]), 't': int(found[3]), 'p': int(found[4])}


def judge_passwords(o: Mapping[str, Any], expected: Mapping[str, Any]) -> dict[str, Any]:
    failed = []
    if (o.get('short') or (0, None))[1] != wire.PASSWORD_SHORT:
        failed.append('7 characters not refused as password_too_short')
    if 'common' in o and o['common'] is None:
        pass  # the install has no common-password list: nothing to refuse
    elif (o.get('common') or (0, None))[1] != wire.PASSWORD_COMMON:
        failed.append('a listed password not refused as password_common')
    if o.get('stored') != dict(expected):
        failed.append('stored hash parameters differ from the recorded ones')
    if o.get('after_rehash') != dict(expected):
        failed.append('an older hash was not re-hashed at sign-in')
    measured = dict(o) | {'expected': dict(expected), 'failed': failed}
    return verdict(BARS['passwords'], measured, not failed, judged=bool(o))


def judge_timing(
    sign_in_ms: Sequence[float],
    base_ms: Sequence[float],
    loaded_ms: Sequence[float],
    refused: int = 0,
    sign_in_refused: int = 0,
) -> dict[str, Any]:
    """p95 of one sign-in, and of the timeline read with and without 20 concurrent sign-ins."""
    if not (sign_in_ms and base_ms and loaded_ms):
        return verdict(BARS['timing'], {}, False, judged=False)
    p95, base, loaded = (percentile(v, 95) for v in (sign_in_ms, base_ms, loaded_ms))
    measured = {
        'sign_in_p95_ms': round(p95, 1),
        'sign_in_p50_ms': round(percentile(sign_in_ms, 50), 1),
        'timeline_p95_ms': round(base, 1),
        'timeline_p95_ms_with_sign_ins': round(loaded, 1),
        'ratio': round(loaded / base, 3),
        'sign_ins': len(sign_in_ms),
        'refused_while_loaded': refused,
        'sign_in_refused': sign_in_refused,
    }
    ok = p95 <= SIGN_IN_P95_MS and loaded <= base * LOAD_TOLERANCE and not sign_in_refused
    return verdict(BARS['timing'], measured, ok)


def judge_keys(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o``: statuses of the read, the writes, the other library, a revoked and an expired key, the account routes, dump hits."""
    failed = []
    if o.get('read') != 200:
        failed.append('the library.read key cannot read')
    writes = o.get('writes') or []
    if not writes or any(w != (403, wire.SCOPE_MISSING) for w in map(tuple, writes)):
        failed.append('a write with a read key is not 403 scope_missing')
    if o.get('other_library') != 404:
        failed.append('a one-library key does not get 404 elsewhere')
    if o.get('revoked') != 401 or o.get('expired') != 401:
        failed.append('a revoked or expired key is not 401')
    account = o.get('account') or []
    if not account or any(s != 403 for s in account):
        failed.append('a key reaches an /curation/account/ route')
    if o.get('dump_hits') != 0:
        failed.append('pg_dump holds an issued secret')
    return verdict(BARS['keys'], dict(o) | {'failed': failed[:SHOWN]}, not failed, judged=bool(o))


OIDC_REQUIRED = (
    'auto_create', 'role_up', 'role_down', 'owner_kept', 'replayed_state', 'wrong_nonce',
    'unbound_browser', 'end_session',
)  # fmt: skip
PASSKEY_TESTS = 4


def judge_oidc(o: Mapping[str, Any]) -> dict[str, Any]:
    """Every case of the provider's walk must hold; the cases this provider cannot carry are listed as owed."""
    failed = [c for c in OIDC_REQUIRED if o.get(c) is not True]
    owed = list(o.get('owed') or [])
    return verdict(
        BARS['oidc'], dict(o) | {'failed': failed, 'owed': owed}, not failed, judged=bool(o)
    )


OIDC_CLAIMS_REQUIRED = (
    'quota_on_auto_create',
    'quota_changes_with_the_claim',
    'quota_kept_when_absent',
    'quota_kept_when_negative',
    'quota_kept_when_boolean',
    'quota_kept_when_text',
    'quota_audited_once_per_change',
    'foreign_issuer_refused',
    'foreign_audience_refused',
    'several_audiences_without_azp_refused',
    'another_azp_refused',
    'expired_token_refused',
)


def judge_oidc_claims(o: Mapping[str, Any]) -> dict[str, Any]:
    """Every case of the claims walk must hold; a case the row did not record is a miss, not a pass."""
    failed = [c for c in OIDC_CLAIMS_REQUIRED if o.get(c) is not True]
    return verdict(BARS['oidc_claims'], dict(o) | {'failed': failed}, not failed, judged=bool(o))


def judge_passkeys(counts: Mapping[str, int]) -> dict[str, Any]:
    """The summary of the browser test's JUnit file: every test ran and none failed, errored or was skipped."""
    ok = (
        counts.get('tests', 0) >= PASSKEY_TESTS
        and not counts.get('failures')
        and not counts.get('errors')
        and not counts.get('skipped')
    )
    return verdict(BARS['passkeys'], dict(counts), ok, judged=bool(counts))
