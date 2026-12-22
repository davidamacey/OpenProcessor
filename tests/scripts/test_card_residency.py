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


def test_a_12_gb_card_gets_the_small_footprints_preload_and_on_demand(tmp_path: Path) -> None:
    done = _residency(tmp_path, 12288, 82)
    assert done.returncode == 0, done.stderr
    want = _footprint_lines('small', 12288 - 82)
    assert _exported(done.stdout) == {
        'OP_MODEL_PRELOAD': want['OP_MODEL_PRELOAD'],
        'OP_MODEL_ON_DEMAND': want['OP_MODEL_ON_DEMAND'],
    }
    assert 'paddleocr_det_trt_uint8' not in want['OP_MODEL_PRELOAD']
    assert want['OP_MODEL_ON_DEMAND'] == 'true'


def test_the_free_memory_reaches_the_footprint_lines_in_mib(tmp_path: Path) -> None:
    """13,012 MiB free on the small footprint preloads OCR; a figure handed over in the wrong unit would not."""
    done = _residency(tmp_path, 13312, 300)
    assert done.returncode == 0, done.stderr
    assert 'footprint small' in done.stderr
    assert 'paddleocr_det_trt_uint8' in _exported(done.stdout)['OP_MODEL_PRELOAD']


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
