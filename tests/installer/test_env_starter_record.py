"""E4a review item 8: a starter value the installer wrote in an earlier run is not taken for a person's value.

A starter name lives in ``.env`` beside what a person sets, so the installer records what it wrote in
``.install/state.json`` (``starter_values``) and ``env_set_default`` compares with that record. Each test runs the
installer helpers in separate bash processes, one per installer run, the way two runs of the installer see each other.
"""

from __future__ import annotations

import json
import shlex
from typing import TYPE_CHECKING

from installer_harness import GPU_HOST, REPO_ROOT, install
from test_shell_builtin_helpers import bash


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

TEMPLATE = '# starter\nSEGMENTER_GPU_ID=0\nEVALUATOR_GPU_ID=0\n'


def _install_dir(tmp_path: Path) -> Path:
    inst = tmp_path / 'inst'
    (inst / '.install').mkdir(parents=True)
    (inst / 'env.template').write_text(TEMPLATE)
    (inst / '.env').write_text(TEMPLATE)
    return inst


def _run(tmp_path: Path, inst: Path, body: str):
    """One installer run: the helpers sourced with the install's variables, then ``body``."""
    script = f"""
        source {shlex.quote(str(REPO_ROOT / 'scripts' / 'lib' / 'env_generator.sh'))}
        OP_DIR={shlex.quote(str(inst))}; OP_REAL_DIR="$OP_DIR"; ENV_FILE="$OP_DIR/.env"
        STATE_FILE="$OP_DIR/.install/state.json"; OP_PROJECT=t
        {body}
    """
    return bash(script, tmp_path)


def _env(inst: Path) -> dict[str, str]:
    return dict(
        line.split('=', 1)
        for line in (inst / '.env').read_text().splitlines()
        if '=' in line and not line.startswith('#')
    )


def test_a_starter_value_written_by_an_earlier_run_is_replaced(tmp_path: Path) -> None:
    inst = _install_dir(tmp_path)
    first = _run(tmp_path, inst, 'env_set SEGMENTER_GPU_ID 2; state_write')
    assert first.returncode == 0, first.stderr
    assert _env(inst)['SEGMENTER_GPU_ID'] == '2'
    second = _run(tmp_path, inst, 'env_set_default SEGMENTER_GPU_ID 1')
    assert second.returncode == 0, second.stderr
    assert _env(inst)['SEGMENTER_GPU_ID'] == '1'
    assert 'keeping your' not in second.stdout + second.stderr


def test_a_value_a_person_changed_after_the_installer_wrote_it_is_kept(tmp_path: Path) -> None:
    inst = _install_dir(tmp_path)
    assert _run(tmp_path, inst, 'env_set SEGMENTER_GPU_ID 2; state_write').returncode == 0
    (inst / '.env').write_text(
        (inst / '.env').read_text().replace('SEGMENTER_GPU_ID=2', 'SEGMENTER_GPU_ID=3')
    )
    again = _run(tmp_path, inst, 'env_set_default SEGMENTER_GPU_ID 1')
    assert again.returncode == 0, again.stderr
    assert _env(inst)['SEGMENTER_GPU_ID'] == '3'
    assert 'keeping your SEGMENTER_GPU_ID=3' in again.stdout + again.stderr


def test_the_record_lists_only_what_the_installer_wrote_and_survives_a_rewrite(
    tmp_path: Path,
) -> None:
    inst = _install_dir(tmp_path)
    assert _run(tmp_path, inst, 'env_set SEGMENTER_GPU_ID 2; state_write').returncode == 0
    # a later run writes another name and rewrites state.json: the earlier entry stays
    assert _run(tmp_path, inst, 'env_set EVALUATOR_GPU_ID 1; state_write').returncode == 0
    record = json.loads((inst / '.install' / 'state.json').read_text())['starter_values']
    assert record == {'SEGMENTER_GPU_ID': '2', 'EVALUATOR_GPU_ID': '1'}


def test_a_value_with_a_quote_or_backslash_round_trips(tmp_path: Path) -> None:
    inst = _install_dir(tmp_path)
    assert (
        _run(tmp_path, inst, r"""env_set SEGMENTER_GPU_ID 'a"b\c'; state_write""").returncode == 0
    )
    record = json.loads((inst / '.install' / 'state.json').read_text())['starter_values']
    assert record == {'SEGMENTER_GPU_ID': 'a"b\\c'}
    again = _run(tmp_path, inst, 'env_set_default SEGMENTER_GPU_ID 1')
    assert again.returncode == 0, again.stderr
    assert _env(inst)['SEGMENTER_GPU_ID'] == '1'


def test_a_computed_name_is_not_recorded(tmp_path: Path) -> None:
    inst = _install_dir(tmp_path)
    assert _run(tmp_path, inst, 'env_set GPU_PROFILE balanced; state_write').returncode == 0
    state = json.loads((inst / '.install' / 'state.json').read_text())
    assert 'GPU_PROFILE' not in state.get('starter_values', {})


def test_a_real_install_records_its_starter_values_and_a_rerun_keeps_a_person_value(
    shimmed: Shimmed,
) -> None:
    shimmed.gpus(GPU_HOST)
    done = install(shimmed, '--skip-models')
    assert done.returncode == 0, done.stderr[-2000:]
    inst = shimmed.root / 'inst'
    record = json.loads((inst / '.install' / 'state.json').read_text())['starter_values']
    env = _env(inst)
    assert record, 'the installer wrote starter names and recorded none'
    assert all(env.get(k) == v for k, v in record.items()), 'a recorded value is what .env holds'
    key = 'VLM_GPU_ID'
    assert key in record
    person = next(i for i in ('2', '1') if i != record[key])
    (inst / '.env').write_text((inst / '.env').read_text() + f'{key}={person}\n')
    again = install(shimmed, '--skip-models')
    assert again.returncode == 0, again.stderr[-2000:]
    assert _env(inst)[key] == person
