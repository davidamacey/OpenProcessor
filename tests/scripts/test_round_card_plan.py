"""The GPU plan of every card cell of the round is one the installer accepts.

A card cell re-runs the installer with its own ``--gpu-plan`` on an install that keeps its tiers and its local
VLM, so the plan is given to the installer's own ``recommend_plan`` with those tiers: a placement that does not
hold them is refused with exit 4, hours into a round.
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_sh import REPO, _flag, make_sandbox, plan_lines, run_round


if TYPE_CHECKING:
    from collections.abc import Iterator


# the round's host, as gpu_normalize lists it: index, total MiB, used MiB
CARDS = '0 49140 0\n1 12288 0\n2 49140 0'
CATALOG = REPO / 'examples' / 'vlm' / 'catalog.tsv'
# a cell's install keeps the VLM it has: any catalog entry that was measured
TESTED_VLMS = [
    row['id']
    for row in csv.DictReader(
        (ln for ln in CATALOG.read_text().splitlines() if not ln.startswith('#')), delimiter='\t'
    )
    if row['status'] == 'tested'
]
PLACES = (
    'FRAME_ENGINE_GPU_ID', 'SEGMENTER_GPU_ID', 'MEDIA_GPU_ID', 'VLM_GPU_ID', 'EVALUATOR_GPU_ID', 'OP_TRAIN_GPU_ORDER',
)  # fmt: skip
ROOM = (REPO / 'scripts/test/lib/round_preflight.sh').read_text()


def _room_asked(cell: str) -> int:
    """The free MiB the preflight asks of the big card for the cell."""
    name = re.search(rf'^{cell} \S+ \$(PF_\w+)$', ROOM, re.MULTILINE)
    assert name, cell
    return int(re.findall(rf'^{name[1]}=(\d+)$', ROOM, re.MULTILINE)[0])


# cell -> the step that runs the installer on it
CELLS = {
    'fresh-card-24': 'reinstall',
    'upgrade-card-48': 'reinstall',
    'upgrade-card-12': 'reinstall',
    'install-trt': 'reinstall',
    'acceptance-upgrade': 'acceptance',
}


@pytest.fixture(scope='module', params=['', '0'], ids=['upgrade-card-2', 'upgrade-card-0'])
def full_plan(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('OP_ROUND_UPGRADE_CARD', request.param)
        patch.setenv('OP_ROUND_DEVICE_CARD', '')
        root = make_sandbox(tmp_path_factory.mktemp('plan') / 'repo')
        yield run_round(root, '--dry-run', check_returncode=True).stdout


def _step(plan: str, tier: str, label: str) -> str:
    return next(ln for ln in plan_lines(plan, tier) if f'] {label}:' in ln).replace('\\', '')


def _installed_tiers(plan: str, cell: str) -> str:
    """The tiers the cell's install has: the 0.7.0 install keeps the old installer's, the fresh one gets
    those of its last installer run (the wheel example adds a tier before the card cells)."""
    if cell in ('upgrade-card-48', 'upgrade-card-12', 'acceptance-upgrade'):
        prepare = _step(plan, 'installs-v070', 'prepare')
        return _flag(prepare.split('--old-install-args ')[1], '--tiers')
    return _flag(_step(plan, 'example-wheel', 'add-tiers'), '--tiers')


@pytest.mark.parametrize('vlm', TESTED_VLMS)
@pytest.mark.parametrize('cell', sorted(CELLS))
def test_the_installer_accepts_the_gpu_plan_of_a_card_cell(
    full_plan: str, cell: str, vlm: str
) -> None:
    line = _step(full_plan, cell, CELLS[cell])
    if cell == 'acceptance-upgrade':
        line = line.split('--installer-args ')[1]
    check = _step(full_plan, cell, 'cell')
    wanted = re.search(r'cell_state \S+ (\w+) (\w+) \w+', check)
    assert wanted, check
    footprint, profile = wanted.groups()
    gpu_plan = _flag(line, '--gpu-plan')
    tiers = _installed_tiers(full_plan, cell).split(',')
    options = [f'gpu_plan={gpu_plan}', f'footprint={footprint}', f'vlm_id={vlm}']
    if '--profile ' in line:
        options.append(f'profile={_flag(line, "--profile")}')
    libs = ' '.join(
        f'source "{REPO}/scripts/lib/{name}";'
        for name in ('vlm_catalog.sh', 'model_groups.sh', 'footprint.sh')
    )
    plans = []
    # the cards empty, then with another project's programs on the big card the cell does not use, then on its own
    own = dict(kv.split('=') for kv in gpu_plan.split(','))['trainer']
    other = '0' if own == '2' else '2'
    # as far as the preflight lets the round start
    held = 1000
    if cell != 'upgrade-card-12' and (vlm == 'qwen3-vl-4b' or cell == 'acceptance-upgrade'):
        held = 49140 - _room_asked(cell)
    for card, used in (('', 0), (other, 9000), (own, held)):
        cards = CARDS.replace(f'{card} 49140 0', f'{card} 49140 {used}')
        done = subprocess.run(
            [
                'bash',
                '-c',
                f'OP_SOURCE_ONLY=1 source "{REPO}/setup-openprocessor.sh"; {libs} recommend_plan "$@"',
                '_',
                cards,
                ' '.join(tiers),
                *options,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ},
        )
        assert done.returncode == 0, f'--gpu-plan {gpu_plan}:\n{done.stdout}'
        plans.append(
            dict(ln.split('=', 1) for ln in done.stdout.splitlines() if not ln.startswith('warn='))
        )
    planned = plans[0]
    # a service on a card that the cell does not name sits beside another project's programs, and moves with their load
    given = {kv.split('=')[1] for kv in gpu_plan.split(',')}
    for plan in plans:
        placed = {key: plan[key] for key in PLACES}
        assert set(placed.values()) <= given, (gpu_plan, placed)
        assert placed == {key: planned[key] for key in PLACES}
    engine = dict(kv.split('=') for kv in gpu_plan.split(','))['engine']
    assert planned['FRAME_ENGINE_GPU_ID'] == engine
    assert planned['GPU_PROFILE'] == profile
    assert sorted(planned['tiers'].split(',')) == sorted(tiers)
