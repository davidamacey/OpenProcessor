"""The real segmenter of a round (plan 39, card msk-first-proof): beside the real engine when tier py-gpu runs, on a
card of its own, with the SAM 3 files named and checked before the round starts. Dry runs and shell functions only."""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_real import REPO
from tests.scripts.test_round_sh import command_lines, run_round, sandbox


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['sandbox']


def _lines(stdout: str) -> list[str]:
    return [ln.replace('\\', '') for ln in command_lines(stdout)]


def _line(lines: list[str], head: str) -> str:
    return next(ln for ln in lines if ln.startswith(head))


def test_the_stack_of_py_gpu_has_the_real_segmenter_on_its_own_card(
    sandbox: Path, tmp_path: Path
) -> None:
    sam3, coco = tmp_path / 'sam3', tmp_path / 'coco'
    sam3.mkdir()
    coco.mkdir()
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(f'OP_TEST_SAM3_DIR={sam3}\n[native_parity]\nOP_PARITY_COCO={coco}\n')
    done = run_round(
        sandbox, '--dry-run', '--only', 'py-gpu', '--inputs', str(inputs), check_returncode=True
    )
    lines = _lines(done.stdout)
    for head in ('[stack-gpu-up] up', '[py-gpu] pytest', '[stack-gpu-down] down'):
        line = _line(lines, head)
        assert (
            'VERIFY_COMPOSE_OVERLAYS=compose.media-gpu.yml,compose.real-segmenter.yml,compose.real-engine.yml '
            in line
        )
        assert f' OP_TEST_SAM3_DIR={sam3} SEGMENTER_GPU_ID=2 ' in line
        assert ' OP_TEST_GPU_ID=1 ' in line
    assert f'export OP_PARITY_COCO={coco} ' in _line(lines, '[py-gpu] pytest')


def test_the_stack_without_py_gpu_has_no_segmenter(sandbox: Path) -> None:
    done = run_round(sandbox, '--dry-run', '--only', 'rust-stack', check_returncode=True)
    up = _line(_lines(done.stdout), '[stack-gpu-up] up')
    assert 'compose.real-segmenter.yml' not in up
    assert 'OP_TEST_SAM3_DIR' not in up


@pytest.mark.parametrize(
    ('card', 'waits'), [('2', True), ('0', False)], ids=['the device card', 'another card']
)
def test_the_stack_waits_for_the_device_tests_only_when_the_segmenter_takes_their_card(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, card: str, waits: bool
) -> None:
    monkeypatch.setenv('OP_ROUND_SEGMENTER_CARD', card)
    done = run_round(sandbox, '--dry-run', check_returncode=True)
    node = _line(done.stdout.splitlines(), '== node stack-gpu ')
    assert ('gpu0' in node) is waits
    assert f' SEGMENTER_GPU_ID={card} ' in _line(_lines(done.stdout), '[stack-gpu-up] up')


def test_the_segmenter_never_takes_the_engines_card(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_ROUND_SEGMENTER_CARD', '1')
    done = run_round(sandbox, '--dry-run')
    assert done.returncode == 2
    assert "not the engine's card 1" in done.stderr


def _preflight(tmp_path: Path, script: str) -> str:
    """One function of round_preflight.sh with py-gpu alone selected, and the number of failures it counted."""
    bash = (
        f'set -u; OUT={tmp_path}; UPGRADE_CARD=2; tier_selected() {{ [[ $1 == py-gpu ]]; }}; '
        f'source scripts/test/lib/round_preflight.sh; {script} 2>&1; echo "fails=$PREFLIGHT_FAILS"'
    )
    done = subprocess.run(
        ['bash', '-c', bash],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return done.stdout


def test_the_preflight_names_each_sam3_file_that_is_missing_or_cut_short(tmp_path: Path) -> None:
    sam3 = tmp_path / 'sam3'
    sam3.mkdir()
    (sam3 / 'vocab.json').write_text('cut short')
    said = _preflight(tmp_path, f'input_value() {{ printf %s {sam3}; }}; pf_sam3_weights')
    assert 'fails=3' in said
    for name in ('model.safetensors', 'vocab.json', 'merges.txt'):
        assert f'has no {name} of ' in said


def test_the_preflight_takes_the_sam3_files_at_their_pinned_sizes(tmp_path: Path) -> None:
    sam3 = tmp_path / 'sam3'
    sam3.mkdir()
    sizes = subprocess.run(
        [
            'bash',
            '-c',
            'source scripts/lib/segmenter_weights.sh; printf "%s\\n" "${SAM3_FILES[@]}"',
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.split()
    for row in sizes:
        name, _, size = row.split('|')
        (sam3 / name).touch()
        os.truncate(sam3 / name, int(size))  # sparse: no block is written
    said = _preflight(tmp_path, f'input_value() {{ printf %s {sam3}; }}; pf_sam3_weights')
    assert 'fails=0' in said


def test_the_segmenters_card_needs_room_for_the_model(tmp_path: Path) -> None:
    smi = 'nvidia-smi() { [[ $2 == 2 ]] && echo "46000, 49140" || echo "90, 12288"; }'
    said = _preflight(tmp_path, f'{smi}; pf_card_room')
    assert 'fails=1' in said
    assert 'GPU 2 has 3140 MiB free and py-gpu needs 4096' in said
