"""`round.sh --ui-judge anthropic`: the hosted judge of the UI acceptance sheets, and when it may run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.scripts.test_round_sh import full_plan, plan_lines, run_round, sandbox


if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['full_plan', 'sandbox']


def test_the_hosted_judge_runs_between_the_ui_stages_and_only_when_asked(
    sandbox: Path, tmp_path: Path, full_plan: str
) -> None:
    """Without --ui-judge the verdicts are a person's. With it the judge is told the photos are public only
    when the inputs file says so (judge_ui_sheets.py sends nothing otherwise)."""
    assert 'judge_ui_sheets.py' not in full_plan
    for public in ('', 'OP_UI_ACCEPTANCE_PUBLIC_DATA=1\n'):
        inputs = tmp_path / 'inputs.env'
        inputs.write_text(f'OP_UI_JUDGE_ENV_FILE=/keys/file\n{public}')
        args = ('--only', 'fe-ui-acceptance', '--ui-judge', 'anthropic', '--inputs', str(inputs))
        done = run_round(sandbox, '--dry-run', *args, check_returncode=True)
        lines = plan_lines(done.stdout, 'fe-ui-acceptance')
        labels = [ln.split('] ')[1].split(':')[0] for ln in lines]
        assert labels[-3:] == ['prepare', 'judge', 'apply']
        assert ('--public-data' in lines[-2]) == bool(public)
        assert '--env-file /keys/file' in lines[-2]
    refused = run_round(sandbox, '--dry-run', '--ui-judge', 'anthropic', '--ui-stage', 'apply')
    assert refused.returncode == 2
