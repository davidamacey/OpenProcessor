"""The verdict of each row of the chapter 13 gate, as pure functions of what the row collected (lane EK13).

A verdict is ``{'bar': <the bar in words>, 'measured': {...}, 'verdict': 'pass' | 'fail' | 'not_measured'}``.
``not_measured`` means the row had nothing to judge (an empty walk is never a pass). Nothing here calls the
network, so every bar is tested on recorded answers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_bars import BARS


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

LOCAL_PROBES = ('/live', '/ready')  # the probes the app origin serves itself
SHOWN = 20  # entries of a failing list kept in the report


def verdict(bar: str, measured: dict[str, Any], ok: bool, *, judged: bool = True) -> dict[str, Any]:
    result = 'not_measured' if not judged else ('pass' if ok else 'fail')
    return {'bar': bar, 'measured': measured, 'verdict': result}


def _public(method: str, path: str) -> bool:
    return (method, path) in wire.PUBLIC_OPS


# --- anonymous, probes ---------------------------------------------------------------------------------------


def _expected_refusal(path: str) -> tuple[int, str | None, str | None]:
    """``(status, detail.error, top-level code)`` of a guarded operation with no credential at the app origin:
    the front answers a core route it does not proxy with its own 404, a link visitor's route is 404 ``share_not_found``, every other route is the app's 401."""
    if wire.not_proxied(path):
        return 404, None, wire.NOT_SERVED_HERE
    if path.startswith(
        wire.LINK_PREFIX
    ):  # a link visitor's route: no link cookie answers 404, never revealing the link
        return 404, wire.SHARE_NOT_FOUND, None
    return 401, wire.NOT_SIGNED_IN, None


def _as_expected(row: Mapping[str, Any]) -> bool:
    status, error, code = _expected_refusal(row['path'])
    return (row['status'], row['error'], row.get('code')) == (status, error, code)


def judge_anonymous(rows: Sequence[Mapping[str, Any]], placeholders: int) -> dict[str, Any]:
    """Every operation outside the public list answers 401 ``not_signed_in`` (404 ``not_served_here`` for a core
    route the app origin does not proxy); a public one answers below 500."""
    guarded = [r for r in rows if not _public(r['method'], r['path'])]
    public = [r for r in rows if _public(r['method'], r['path'])]
    unexpected = [
        f'{r["method"]} {r["path"]} -> {r["status"]} {r["error"] or r.get("code") or ""}'.strip()
        for r in guarded
        if not _as_expected(r)
    ]
    broken = [f'{r["method"]} {r["path"]} -> {r["status"]}' for r in public if r['status'] >= 500]
    measured = {
        'operations': len(rows),
        'guarded': len(guarded),
        'public': len(public),
        'path_placeholders': placeholders,
        'unexpected': unexpected[:SHOWN],
        'unexpected_total': len(unexpected),
        'public_errors': broken[:SHOWN],
    }
    return verdict(
        BARS['anonymous'],
        measured,
        not unexpected and not broken,
        judged=bool(guarded) or bool(broken),
    )


def judge_api_port(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The operations the app origin does not proxy, asked of the API process itself with no credential: 401
    ``not_signed_in`` (they are guarded there, not absent)."""
    wrong = [
        f'{r["method"]} {r["path"]} -> {r["status"]}'
        for r in rows
        if (r['status'], r['error']) != (401, wire.NOT_SIGNED_IN)
    ]
    measured = {'asked': len(rows), 'wrong': wrong[:SHOWN], 'wrong_total': len(wrong)}
    return verdict(BARS['anonymous'], measured, not wrong, judged=bool(rows))


def judge_probes(answers: Mapping[str, int]) -> dict[str, Any]:
    """At the app origin ``/live`` and ``/ready`` answer 200 with no credential; ``/health`` and ``/metrics``
    are the API port's and answer 404 here."""
    expected = {p: 200 if p in LOCAL_PROBES else 404 for p in (*wire.PROBES, wire.METRICS)}
    wrong = {p: answers.get(p) for p, want in expected.items() if answers.get(p) != want}
    return verdict(
        BARS['anonymous'],
        {'answers': dict(answers), 'wrong': wrong},
        not wrong,
        judged=bool(answers),
    )


# --- isolation -----------------------------------------------------------------------------------------------


def isolation_expectation(path: str) -> str:
    """What another person gets from ``path``: ``project_not_found`` (a project or a job), ``admin`` or ``skip``."""
    if path.startswith(f'{wire.ADMIN}/'):
        return 'admin'
    if '{project}' in path or path.startswith(f'{wire.API}/jobs/{{'):
        return 'project_not_found'
    return 'skip'


def judge_isolation(rows: Sequence[Mapping[str, Any]], leaks: Sequence[str]) -> dict[str, Any]:
    """Person B with A's real ids: 404 ``project_not_found`` (403 on an admin route), and none of A's ids anywhere."""
    wrong: list[str] = []
    checked = 0
    for r in rows:
        want = isolation_expectation(r['path'])
        if want == 'skip':
            continue
        checked += 1
        ok = (
            (r['status'], r['error']) == (404, wire.PROJECT_NOT_FOUND)
            if want == 'project_not_found'
            else r['status'] == 403
        )
        if want == 'project_not_found' and r['path'].startswith(f'{wire.API}/jobs/'):
            ok = r['status'] == 404
        if not ok:
            wrong.append(f'{r["method"]} {r["path"]} -> {r["status"]} {r["error"] or ""}'.strip())
    measured = {
        'checked': checked,
        'wrong': wrong[:SHOWN],
        'wrong_total': len(wrong),
        'leaked_ids': list(leaks)[:SHOWN],
    }
    return verdict(BARS['isolation'], measured, not wrong and not leaks, judged=checked > 0)


def find_leaks(text: str, ids: Sequence[str]) -> list[str]:
    """The ids of ``ids`` that occur in ``text``."""
    return [i for i in ids if i and i in text]


# --- csrf ----------------------------------------------------------------------------------------------------


def _csrf_ok(case: Mapping[str, Any]) -> bool:
    refused = case['status'] == 403 and case['error'] == wire.CSRF
    expect = case['expect']
    if expect == 'refused':
        return refused and not case['changed'] and not case['set_cookie']
    if expect == 'allowed':
        return not refused
    return case['acao'] is None  # no_allow: a preflight with no allow-origin header


def judge_csrf(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failed = [c['name'] for c in cases if not _csrf_ok(c)]
    measured = {
        'cases': len(cases),
        'refused_cases': sum(c['expect'] == 'refused' for c in cases),
        'failed': failed[:SHOWN],
        'failed_total': len(failed),
        'statuses': [
            {k: c[k] for k in ('name', 'expect', 'status', 'error', 'changed', 'set_cookie')}
            for c in cases
        ],
    }
    return verdict(BARS['csrf'], measured, not failed, judged=bool(cases))
