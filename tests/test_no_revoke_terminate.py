"""The platform never calls Celery's ``revoke``.

Cancel and pause are database writes only: the claim refuses a cancelled, paused or terminal row.
A revoke is remembered by workers, so a later ``send_task`` with the same task id (a resume, a
re-dispatch) would be skipped as well (spike S1 item 5, review RR-1). Any call named ``revoke``
in ``src/`` or ``scripts/`` that can be Celery's fails, ``terminate=`` or not (owner decision D-71):
a bare ``revoke(...)``, ``app.control.revoke(...)`` and a no-argument ``result.revoke()`` or any
``.revoke(terminate=...)``. A domain verb with its own arguments (``sessions.revoke(session, key, ...)``,
the phone credential port's ``revoke(caller, ref)``: chapter 13 and 16 end sessions and keys by that word)
is not Celery's and is not matched.
"""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNED_ROOTS = ('src', 'scripts')


def _could_be_celery(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return True  # a bare revoke(...): Celery's, imported by name
    if any(k.arg == 'terminate' for k in call.keywords):
        return True
    on_control = isinstance(func.value, ast.Attribute) and func.value.attr == 'control'
    return on_control or not call.args  # ``result.revoke()`` takes no argument


def revoke_calls(source: str) -> list[int]:
    """Line numbers of every call to something named ``revoke``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
            if name == 'revoke' and _could_be_celery(node):
                lines.append(node.lineno)
    return lines


def test_a_planted_revoke_is_found() -> None:
    planted = (
        'def cancel(app, job_id):\n'
        '    app.control.revoke(job_id)\n'
        '    revoke(job_id, terminate=True)\n'
    )
    assert revoke_calls(planted) == [2, 3]


def test_a_task_level_revoke_is_found() -> None:
    assert revoke_calls('result.revoke()\n') == [1]


def test_other_calls_are_not_flagged() -> None:
    assert revoke_calls('app.control.inspect().active()\nrevoked = 1\n') == []


def test_the_real_tree_never_calls_revoke() -> None:
    offenders = [
        f'{path.relative_to(REPO_ROOT)}:{line}'
        for root in SCANNED_ROOTS
        for path in (REPO_ROOT / root).rglob('*.py')
        for line in revoke_calls(path.read_text(encoding='utf-8'))
    ]
    assert offenders == []
