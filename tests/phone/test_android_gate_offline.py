"""How the Android gate reaches a server given as ``https://localhost:PORT``: ports reversed into the emulator
(phone/e2e/android_phone.py), taken away with its network. ``adb`` is pretended; the emulator's own behavior is proved
only by the gate's run on the Mac."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'phone' / 'e2e'))
android_phone = importlib.import_module('android_phone')
android_gate = importlib.import_module('android_gate')

REVERSED = [('reverse', 'tcp:5284', 'tcp:5284'), ('reverse', 'tcp:5817', 'tcp:5817')]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    seen: list[tuple[str, ...]] = []

    def adb(self: Any, *args: str, **_: Any) -> str:
        seen.append(args)
        return ''

    monkeypatch.setattr(android_phone.Phone, 'adb', adb)
    monkeypatch.setattr(android_phone.time, 'sleep', lambda _: None)
    return seen


def reverses(calls: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return [call for call in calls if call[0] == 'reverse']


def test_a_phone_without_network_cannot_reach_the_reversed_ports(
    tmp_path: Path, calls: list[tuple[str, ...]]
) -> None:
    phone = android_phone.Phone('sim', tmp_path, [5284, 5817])
    phone.network(False)
    assert reverses(calls) == [('reverse', '--remove-all')]
    calls.clear()
    phone.network(True)
    assert reverses(calls) == REVERSED


def test_setting_the_clock_restarts_adbd_and_reverses_again(
    tmp_path: Path, calls: list[tuple[str, ...]]
) -> None:
    android_phone.Phone('sim', tmp_path, [5284, 5817]).clock(hours=7)
    restart = calls.index(('root',))
    assert reverses(calls[restart:]) == REVERSED


def test_a_server_on_the_network_needs_no_reverse(
    tmp_path: Path, calls: list[tuple[str, ...]]
) -> None:
    phone = android_phone.Phone('sim', tmp_path)
    phone.network(False)
    phone.network(True)
    phone.clock()
    assert reverses(calls) == []


def test_the_gate_reverses_the_ports_it_is_given_before_it_runs(
    tmp_path: Path, calls: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(android_gate, 'Server', lambda account: None)
    monkeypatch.setattr(android_gate.AndroidGate, 'run', lambda self: len(reverses(calls)))
    argv = ['android_gate.py', '--serial', 'sim', '--account', 'a', '--seed', str(tmp_path)]
    argv += ['--builds', 'b', '--out', str(tmp_path), '--reverse', '5284', '--reverse', '5817']
    monkeypatch.setattr(sys, 'argv', argv)
    assert android_gate.main() == 2
