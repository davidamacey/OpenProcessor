"""scripts/test/lib/card_residency.sh: the real-engine harness stack runs the residency a fresh install picks for its
card (the installer's footprint rule), not a hand-picked preload list (round RR2: the 13-model hand list did not fit
the 12 GB RTX 3080 Ti, and the frame engine exited before the stack came up)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'scripts' / 'test' / 'lib' / 'card_residency.sh'


def _residency(tmp_path: Path, total: int, used: int) -> subprocess.CompletedProcess[str]:
    smi = tmp_path / 'nvidia-smi'
    smi.write_text(f'#!/bin/bash\necho "{total}, {used}"\n')
    smi.chmod(0o755)
    env = {**os.environ, 'OP_NVIDIA_SMI': str(smi), 'OP_HOST_MEM_MB': '515879'}
    return subprocess.run(
        ['bash', str(SCRIPT), '1'], cwd=REPO, env=env, capture_output=True, text=True, check=False
    )


def _footprint_lines(footprint: str, free_mib: int) -> dict[str, str]:
    out = subprocess.run(
        [
            'bash',
            '-c',
            f'source scripts/lib/host_sizing.sh && footprint_env_lines {footprint} {free_mib}',
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return dict(line.split('=', 1) for line in out.splitlines())


def _exported(text: str) -> dict[str, str]:
    out = subprocess.run(
        ['bash', '-c', f'{text}\nenv'], capture_output=True, text=True, check=True, env={}
    ).stdout
    return {
        k: v
        for k, v in (line.split('=', 1) for line in out.splitlines() if '=' in line)
        if k.startswith('OP_MODEL_')
    }


def test_an_8_gb_card_starts_with_its_footprints_preload(tmp_path: Path) -> None:
    done = _residency(tmp_path, 8192, 82)
    assert done.returncode == 0, done.stderr
    want = _footprint_lines('small', 8192 - 82)
    assert want['OP_MODEL_PRELOAD'] == 'pe_text_encoder'
    assert _exported(done.stdout) == {'OP_MODEL_PRELOAD': want['OP_MODEL_PRELOAD']}


def test_a_12_gb_card_keeps_the_overlays_list(tmp_path: Path) -> None:
    done = _residency(tmp_path, 12288, 82)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ''
    assert 'footprint small' in done.stderr


def test_a_48_gb_card_is_standard_and_keeps_the_overlays_list(tmp_path: Path) -> None:
    done = _residency(tmp_path, 49140, 11)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ''
    assert 'footprint standard' in done.stderr


@pytest.mark.parametrize('answer', ['', 'N/A, N/A'])
def test_no_memory_figures_refuses(tmp_path: Path, answer: str) -> None:
    smi = tmp_path / 'nvidia-smi'
    smi.write_text(f'#!/bin/bash\necho "{answer}"\n')
    smi.chmod(0o755)
    done = subprocess.run(
        ['bash', str(SCRIPT), '1'],
        cwd=REPO,
        env={**os.environ, 'OP_NVIDIA_SMI': str(smi)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert done.stdout == ''
