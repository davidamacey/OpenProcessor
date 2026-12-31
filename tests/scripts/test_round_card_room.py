"""The preflight's look at the free memory of the cards the round measures on (audit 28 Dec 2026, L7): a tier on a
card other programs hold fails hours in (503 model_memory_full), or silently tests a smaller footprint."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_real import REPO


if TYPE_CHECKING:
    from pathlib import Path

# (tier, card) with the default cards of the round
SMALL_CARD_TIERS = (
    ('py-gpu', 1),
    ('rust-stack', 1),
    ('vram-table', 1),
    ('installs-small', 1),
    ('acceptance-small', 1),
    ('vram-budget-small', 1),
    ('upgrade-card-12', 1),
    ('rust-gpu-device', 2),
    ('native-parity-real', 2),
)


def _room(tmp_path: Path, tier: str, used: int, total: int = 49140, device_card: int = 2) -> str:
    """The failures the check counts with `tier` alone selected, then the card it asked about and its message."""
    asked = tmp_path / 'asked'
    script = (
        f'set -u; OUT={tmp_path}; UPGRADE_CARD=2; DEVICE_CARD={device_card}; '
        f'tier_selected() {{ [[ $1 == {tier} ]]; }}; '
        f'nvidia-smi() {{ echo "$2" >> {asked}; echo "{used}, {total}"; }}; '
        'source scripts/test/lib/round_preflight.sh; pf_card_room 2>&1; echo "fails=$PREFLIGHT_FAILS"'
    )
    done = subprocess.run(
        ['bash', '-c', script], cwd=REPO, capture_output=True, text=True, check=True, timeout=60
    )
    return done.stdout + (asked.read_text() if asked.exists() else '')


@pytest.mark.parametrize(('tier', 'card'), SMALL_CARD_TIERS)
def test_a_tier_on_a_card_other_work_holds_is_refused_at_the_start(
    tmp_path: Path, tier: str, card: int
) -> None:
    said = _room(tmp_path, tier, used=45_000)
    assert 'fails=1' in said
    assert f'GPU {card} has 4140 MiB free and {tier} needs 11264' in said


@pytest.mark.parametrize(('tier', 'card'), SMALL_CARD_TIERS)
def test_a_free_card_of_the_small_class_is_enough(tmp_path: Path, tier: str, card: int) -> None:
    said = _room(tmp_path, tier, used=90, total=12_288)
    assert 'fails=0' in said
    assert said.rstrip().endswith(str(card))


def test_the_device_tiers_are_measured_on_the_device_card(tmp_path: Path) -> None:
    said = _room(tmp_path, 'rust-gpu-device', used=90, device_card=0)
    assert said.rstrip().endswith('0')
