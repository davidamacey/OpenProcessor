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

SHOWN = 20  # entries of a failing list kept in the report


def verdict(bar: str, measured: dict[str, Any], ok: bool, *, judged: bool = True) -> dict[str, Any]:
    result = 'not_measured' if not judged else ('pass' if ok else 'fail')
    return {'bar': bar, 'measured': measured, 'verdict': result}


def _public(method: str, path: str) -> bool:
    return (method, path) in wire.PUBLIC_OPS


# --- anonymous, probes ---------------------------------------------------------------------------------------


def judge_anonymous(rows: Sequence[Mapping[str, Any]], placeholders: int) -> dict[str, Any]:
    """Every operation outside the public list answers 401 ``not_signed_in``; a public one answers below 500."""
    guarded = [r for r in rows if not _public(r['method'], r['path'])]
    public = [r for r in rows if _public(r['method'], r['path'])]
    not_401 = [
        f'{r["method"]} {r["path"]} -> {r["status"]} {r["error"] or ""}'.strip()
        for r in guarded
        if r['status'] != 401 or r['error'] != wire.NOT_SIGNED_IN
    ]
    broken = [f'{r["method"]} {r["path"]} -> {r["status"]}' for r in public if r['status'] >= 500]
    measured = {
        'operations': len(rows),
        'guarded': len(guarded),
        'public': len(public),
        'path_placeholders': placeholders,
        'not_401': not_401[:SHOWN],
        'not_401_total': len(not_401),
        'public_errors': broken[:SHOWN],
    }
    return verdict(
        BARS['anonymous'],
        measured,
        not not_401 and not broken,
        judged=bool(guarded) or bool(broken),
    )


def judge_probes(answers: Mapping[str, int]) -> dict[str, Any]:
    """``/live``, ``/ready`` and ``/health`` answer 200 with no credential; ``/metrics`` is 404 on the public port."""
    wrong = {p: answers.get(p) for p in wire.PROBES if answers.get(p) != 200}
    if answers.get(wire.METRICS) != 404:
        wrong[wire.METRICS] = answers.get(wire.METRICS)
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
