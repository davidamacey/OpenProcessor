"""`--ui-judge` without what the judge needs (audit 28 Dec 2026, C3): tier fe-ui-acceptance would find out after an
hour of builds and installs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_real import Round, rnd


if TYPE_CHECKING:
    from pathlib import Path

__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(900)
JUDGE = ('--preflight', '--only', 'fe-ui-acceptance', '--ui-judge', 'anthropic')
NAMES = ('OP_UI_ACCEPTANCE_PUBLIC_DATA', 'OP_UI_JUDGE_ENV_FILE')


def test_the_judge_flag_without_its_inputs_is_refused_with_what_to_set(rnd: Round) -> None:
    done = rnd.run(*JUDGE)
    assert done.returncode == 3, done.stdout + done.stderr
    assert 'OP_UI_ACCEPTANCE_PUBLIC_DATA=1' in done.stderr
    assert 'set OP_UI_JUDGE_ENV_FILE' in done.stderr


def test_the_judge_inputs_that_are_set_are_not_asked_for(rnd: Round, tmp_path: Path) -> None:
    key_file = tmp_path / 'judge.env'
    key_file.write_text('')
    rnd.inputs.write_text(f'{NAMES[0]}=1\n{NAMES[1]}={key_file}\n')
    done = rnd.run(*JUDGE)
    assert not [n for n in NAMES if n in done.stderr], done.stderr


def test_a_round_without_the_flag_asks_for_neither(rnd: Round) -> None:
    done = rnd.run('--preflight', '--only', 'fe-ui-acceptance')
    assert not [n for n in NAMES if n in done.stderr], done.stderr
