"""Fixtures of the chapter 8 memories evaluation kit's tests: a prepared library and the fake stacks over it."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.bench import library_eval_memories as mem, library_eval_memories_life as life
from tests.scripts.identity_reference_fakes import stamped
from tests.scripts.life_eval_fakes import SEED, SERIES, LateStack, Stack, manifest


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


# what `scripts/test/round.sh` exports to its tiers from its own flags and for its acceptance runs, and the cards the
# person who starts it names in the environment
ROUND_FLAG_EXPORTS = (
    'ROUND_SCAN',
    'ROUND_SNAPSHOT_FROM',
    'ROUND_TRUE_FRESH',
    'ACC_POLL_S',
    'OP_ROUND_DEVICE_CARD',
    'OP_ROUND_SEGMENTER_CARD',
    'OP_ROUND_UPGRADE_CARD',
)


@pytest.fixture(scope='session', autouse=True)
def _outside_a_round(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """The offline tier runs inside a round, and the scripts under test read the flags that round exports:
    a final round (`--scan always`) would turn every sandboxed plan into a final one. A sandboxed preflight reads
    an idle host's load, not the load of this one."""
    idle = tmp_path_factory.mktemp('host') / 'loadavg'
    idle.write_text('0.00 0.00 0.00 1/1 1\n')
    with pytest.MonkeyPatch.context() as patch:
        for name in ROUND_FLAG_EXPORTS:
            patch.delenv(name, raising=False)
        patch.setenv('PREFLIGHT_LOADAVG_FILE', str(idle))
        yield


@pytest.fixture
def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Stack, Path]:
    work, fill = tmp_path / 'work', tmp_path / 'fill'
    work.mkdir()
    fill.mkdir()
    photos = manifest()
    for p in photos:
        (work / p['file']).write_bytes(b'x')
    (work / 'manifest.json').write_text(json.dumps(stamped(photos)))
    (work / 'calendar.ics').write_text(mem.calendar_ics(SERIES))
    names = [f'{i:012d}.jpg' for i in range(1200)]
    for n in names:
        (fill / n).write_bytes(b'f')
    life.prepare_life(work, fill, names, SEED, lambda path, taken: None)
    monkeypatch.setattr(mem, 'exclude', lambda *a, **k: (set(), {}, set()))
    monkeypatch.setattr(mem, 'set_memories_profile', lambda *a, **k: None)
    return Stack(work), work


@pytest.fixture
def late_stack(stack: tuple[Stack, Path]) -> tuple[LateStack, Path]:
    _fake, work = stack
    return LateStack(work), work


@pytest.fixture(autouse=True)
def _person_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripts under test send the person's key (`OP_API_KEY`); their fake APIs ignore it."""
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'c3' * 32)
