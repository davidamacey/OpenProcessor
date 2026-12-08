"""Verdicts of the operations rows: upgrade, audit, restore, headers, zap, bind_cost, gateway, proxy_address (lane EK13). Pure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from scripts.bench._accounts_bars import BARS
from scripts.bench._accounts_judge import SHOWN, verdict
from scripts.bench._accounts_judge_creds import percentile


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SETUP_REQUIRED = 'setup_required'
BIND_TOLERANCE = 1.05
HIGH, MEDIUM = 3, 2  # ZAP's riskcode
GATEWAY_ANSWERS = {'anonymous': (401, 302, 303), 'person': (403,), 'owner': (200,)}
AUDIT_FORBIDDEN_NOTE = 'an UPDATE and a DELETE as op_app'


def row_count_differences(before: Mapping[str, int], after: Mapping[str, int]) -> list[str]:
    """Tables present before and after whose row count changed (tables only in ``after`` are the new ones)."""
    return [
        f'{t}: {n} -> {after[t]}' for t, n in sorted(before.items()) if t in after and after[t] != n
    ]


def judge_upgrade(o: Mapping[str, Any]) -> dict[str, Any]:
    failed = []
    if tuple(o.get('before_setup') or ()) != (401, SETUP_REQUIRED):
        failed.append('before setup the routes do not answer 401 setup_required')
    if not o.get('setup_link'):
        failed.append('no setup link was printed')
    if o.get('count_differences') != []:
        failed.append('row counts differ outside the new tables')
    if o.get('projects_without_owner') != 0:
        failed.append('a project has no owner member')
    if o.get('walk_ok') is not True:
        failed.append('the label-and-train walk is not green')
    return verdict(BARS['upgrade'], dict(o) | {'failed': failed}, not failed, judged=bool(o))


def judge_audit(o: Mapping[str, Any], kinds: Sequence[str]) -> dict[str, Any]:
    """``o['counts']`` maps each kind to the rows its scenario produced (``None``: owed to another row)."""
    counts = o.get('counts') or {}
    wrong = [f'{k}: {counts.get(k)}' for k in kinds if counts.get(k) not in (1, None)]
    missing = [k for k in kinds if k not in counts]
    failed = [*wrong, *(f'{k}: no scenario' for k in missing)]
    if o.get('mutation_refused') is not True:
        failed.append(f'{AUDIT_FORBIDDEN_NOTE} was not refused')
    if o.get('secret_hits') != 0:
        failed.append('an issued secret is in an audit row')
    if o.get('log_hits') != 0:
        failed.append('an issued secret is in an access log')
    owed = [k for k in kinds if k in counts and counts[k] is None]
    measured = dict(o) | {'failed': failed[:SHOWN], 'owed_to_other_rows': owed}
    return verdict(BARS['audit'], measured, not failed, judged=bool(counts))


def judge_restore(o: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        'new_password_works', 'old_password_refused', 'revoked_key_stays_revoked', 'passkey_stays',
        'sessions_ended', 'audit_kept', 'fresh_owner_signs_in',
    )  # fmt: skip
    failed = [k for k in keys if o.get(k) is not True]
    return verdict(BARS['restore'], dict(o) | {'failed': failed}, not failed, judged=bool(o))


def judge_headers(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o``: the redirect answer, per-page header findings (empty list: nothing missing) and the CSP violations."""
    failed = []
    redirect = o.get('redirect') or (0, '')
    if redirect[0] not in (301, 302, 307, 308) or not str(redirect[1]).startswith('https://'):
        failed.append('HTTP on a LAN address does not redirect to HTTPS')
    pages = o.get('pages') or {}
    failed += [f'{page}: {", ".join(problems)}' for page, problems in pages.items() if problems]
    violations = o.get('csp_violations') or {}
    failed += [f'{page}: {len(v)} CSP violations' for page, v in violations.items() if v]
    return verdict(
        BARS['headers'], dict(o) | {'failed': failed[:SHOWN]}, not failed, judged=bool(pages)
    )


def header_problems(headers: Mapping[str, str], *, hsts: bool) -> list[str]:
    """What an app page lacks: HSTS (when the certificate is a supplied one), a CSP without ``unsafe-eval``, ``nosniff``."""
    low = {k.lower(): v for k, v in headers.items()}
    problems = []
    if hsts and 'strict-transport-security' not in low:
        problems.append('no Strict-Transport-Security')
    csp = low.get('content-security-policy')
    if not csp:
        problems.append('no Content-Security-Policy')
    elif 'unsafe-eval' in csp:
        problems.append("CSP allows 'unsafe-eval'")
    if low.get('x-content-type-options', '').lower() != 'nosniff':
        problems.append('no X-Content-Type-Options: nosniff')
    return problems


def zap_alerts(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every alert of a ZAP JSON report as ``{id, name, risk}`` (``risk`` is ZAP's ``riskcode``: 3 high, 2 medium)."""
    return [
        {
            'id': str(a.get('pluginid')),
            'name': a.get('name') or a.get('alert'),
            'risk': int(a.get('riskcode', 0)),
        }
        for site in report.get('site', [])
        for a in site.get('alerts', [])
    ]


STANDING_ZAP_EXCEPTIONS: Final = {
    '10055': (
        "CSP style-src 'unsafe-inline' (frontend/nginx-csp.conf): the app and its libraries write inline styles. "
        'SvelteKit kit.csp adds hashes or nonces only to the scripts and <style> elements it generates itself '
        '(https://svelte.dev/docs/kit/configuration#csp); a style="..." attribute parsed from markup is allowed only by '
        "'unsafe-inline' or by 'unsafe-hashes' with one hash per value (MDN, Content-Security-Policy/style-src), while "
        'styles set through the CSSOM (Svelte style: directives, MapLibre) are not governed. Dropping the keyword needs '
        'a browser walk of every screen with the video player, the panorama viewer and the map, which no static check '
        "replaces. It is not 'unsafe-eval': the script policy is hash-only."
    )
}
"""A written exception that stands in every run (plugin id to reason); a hand-over file adds to it."""


def judge_zap(
    alerts: Sequence[Mapping[str, Any]], exceptions: Mapping[str, str], scans: int
) -> dict[str, Any]:
    """High and medium alerts, less the standing exceptions and the plugin ids the hand-over wrote as
    exceptions (each with its reason)."""
    exceptions = {**STANDING_ZAP_EXCEPTIONS, **exceptions}
    open_ = [a for a in alerts if a['risk'] >= MEDIUM and a['id'] not in exceptions]
    measured = {
        'scans': scans,
        'alerts': len(alerts),
        'high': sum(a['risk'] == HIGH for a in open_),
        'medium': sum(a['risk'] == MEDIUM for a in open_),
        'excepted': sorted(
            a['id'] for a in alerts if a['risk'] >= MEDIUM and a['id'] in exceptions
        ),
        'open': [f'{a["id"]} {a["name"]}' for a in open_][:SHOWN],
    }
    return verdict(BARS['zap'], measured, not open_, judged=scans >= 2)


def judge_bind_cost(
    reads: Mapping[str, tuple[Sequence[float], Sequence[float]]], keep: Mapping[str, float]
) -> dict[str, Any]:
    """``reads``: per read, ``(new_ms, old_ms)`` samples; ``keep``: bulk keep rows per second under each binding."""
    measured: dict[str, Any] = {}
    failed = []
    for name, (new, old) in reads.items():
        n, o = percentile(new, 95), percentile(old, 95)
        measured[name] = {
            'new_p95_ms': round(n, 3),
            'old_p95_ms': round(o, 3),
            'ratio': round(n / o, 3),
        }
        if n > o * BIND_TOLERANCE:
            failed.append(f'{name}: p95 {n / o:.3f} x the old binding')
    if keep:
        ratio = keep['new_rows_per_s'] / keep['old_rows_per_s']
        measured['bulk_keep'] = {**keep, 'ratio': round(ratio, 3)}
        if ratio < 1 / BIND_TOLERANCE:
            failed.append(f'bulk keep: {ratio:.3f} of the old rate')
    return verdict(
        BARS['bind_cost'],
        measured | {'failed': failed},
        not failed,
        judged=bool(reads) and bool(keep),
    )


def judge_gateway(
    answers: Mapping[str, Mapping[str, int]], missing: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """``answers``: per sub-path, the status for ``anonymous``, ``person`` and ``owner``. ``missing`` names, per
    sub-path, why the stack has no upstream behind it: the owner's 200 cannot be measured there, so the row is
    ``not_measured`` with that reason (a wrong answer anywhere else still fails it). A path that has an upstream
    always needs its 200."""
    gone = dict(missing or {})
    failed = [
        f'{path} as {who}: {status}'
        for path, by_who in answers.items()
        for who, status in by_who.items()
        if status not in GATEWAY_ANSWERS[who] and not (who == 'owner' and path in gone)
    ]
    skipped = {p: gone[p] for p in answers if p in gone}
    return verdict(
        BARS['gateway'],
        {'answers': dict(answers), 'failed': failed, 'owner_not_measured': skipped},
        not failed,
        judged=bool(answers) and (bool(failed) or not skipped),
    )


def judge_proxy(
    ips: Sequence[str],
    expected: Sequence[str],
    forged: str,
    forged_ip: str | None,
    sessions_ips: Sequence[str],
    statuses: Sequence[int] = (),
) -> dict[str, Any]:
    """Audit rows and the sessions list hold each real client address; a forged ``X-Forwarded-For`` changes nothing.
    ``expected`` must be two or more different addresses (one address proves nothing about telling clients apart),
    and every sign-in the row made must have been accepted."""
    ok = (
        len(set(ips)) == len(expected)
        and len(set(expected)) == len(expected) >= 2
        and set(ips) == set(expected)
        and set(expected) <= set(sessions_ips)
        and forged_ip is not None
        and forged_ip != forged
        and all(s == 200 for s in statuses)
    )
    measured = {
        'audit_ips': list(ips),
        'expected': list(expected),
        'sessions_ips': list(sessions_ips),
        'forged_row_ip': forged_ip,
        'sign_in_statuses': list(statuses),
    }
    return verdict(BARS['proxy_address'], measured, ok, judged=bool(ips))
