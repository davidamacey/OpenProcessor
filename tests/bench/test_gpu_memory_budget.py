"""gpu_memory_budget.py: the row it prints, and its exits 3 (over budget) and 4 (forbidden model loaded)."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import gpu_memory_budget as gmb


if TYPE_CHECKING:
    from pathlib import Path


METRICS = """\
# HELP op_frame_engine_in_flight Requests admitted.
# TYPE op_frame_engine_in_flight gauge
op_frame_engine_in_flight 0
op_frame_engine_frame_pool_reserved_bytes 1048576
op_frame_engine_frame_pool_reserved_peak_bytes 2097152
op_frame_engine_ledger_bytes{kind="weights"} 3145728
op_frame_engine_ledger_bytes{kind="workspace"} 524288
op_frame_engine_model_device_bytes{model="det"} 1000
op_frame_engine_model_device_bytes{model="pe"} 2000
op_frame_engine_model_executor{model="det",executor="rust",reason="chosen"} 1
op_frame_engine_model_executor{model="pe",executor="tensorrt",reason="chosen"} 1
op_frame_engine_model_executor{model="old",executor="rust",reason="chosen"} 0
process_resident_memory_bytes 5000
"""
SMI = '4242, 3000\n999, 500\n'


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str], metrics: str = METRICS
) -> tuple[int, dict[str, Any]]:
    code = gmb.main(
        [*argv, '--pid', '4242', '--metrics-url', 'http://x/metrics'],
        read_metrics=lambda _url: metrics,
        read_smi=lambda _gpu: SMI,
    )
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def test_the_row_names_own_card_and_other_processes(capsys: pytest.CaptureFixture[str]) -> None:
    code, row = run([], capsys)
    assert code == 0
    assert row['own_mib'] == 3000
    assert row['card_mib'] == 3500
    assert row['other_processes_mib'] == {'999': 500}
    assert row['gauges']['op_frame_engine_frame_pool_reserved_bytes'] == 1048576
    assert row['ledger_bytes'] == {'weights': 3145728, 'workspace': 524288}
    assert row['model_device_bytes'] == {'det': 1000, 'pe': 2000}
    assert row['loaded_models'] == {'det': 'rust', 'pe': 'tensorrt'}


def test_over_the_profile_budget_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = tmp_path / 'p.json'
    profile.write_text(json.dumps({'vram_budget_mib': 2999}))
    code, row = run(['--profile-json', str(profile)], capsys)
    assert code == 3
    assert row['budget_mib'] == 2999
    assert row['over_budget'] is True


def test_at_the_budget_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile = tmp_path / 'p.json'
    profile.write_text(json.dumps({'vram_budget_mib': 3000}))
    code, row = run(['--profile-json', str(profile)], capsys)
    assert code == 0
    assert row['over_budget'] is False


def test_a_forbidden_loaded_model_exits_4(capsys: pytest.CaptureFixture[str]) -> None:
    code, row = run(['--forbid-models', 'pe,other'], capsys)
    assert code == 4
    assert row['forbidden_loaded'] == ['pe']


def test_an_unloaded_forbidden_model_passes(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(['--forbid-models', 'old'], capsys)
    assert code == 0


def test_a_process_missing_from_nvidia_smi_fails_closed(capsys: pytest.CaptureFixture[str]) -> None:
    code = gmb.main(
        ['--pid', '1', '--metrics-url', 'http://x/metrics'],
        read_metrics=lambda _url: METRICS,
        read_smi=lambda _gpu: SMI,
    )
    assert code == 2
    assert 'not on the card' in capsys.readouterr().err


def test_a_profile_without_a_budget_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = tmp_path / 'p.json'
    profile.write_text('{}')
    code, _ = run(['--profile-json', str(profile)], capsys)
    assert code == 2


def test_the_engine_of_a_container_with_init_is_the_process_on_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    top = subprocess.CompletedProcess([], 0, stdout='PID\n100\n4242\n')
    monkeypatch.setattr(gmb.subprocess, 'run', lambda *_a, **_k: top)
    assert gmb.engine_pid('engine', {4242: 3000, 999: 500}) == 4242


@pytest.mark.parametrize(('budget', 'expected'), [(2999, 3), (3000, 0)])
def test_a_bar_in_mib_stands_without_a_profile_file(
    budget: int, expected: int, capsys: pytest.CaptureFixture[str]
) -> None:
    code, row = run(['--budget-mib', str(budget)], capsys)
    assert code == expected
    assert row['budget_mib'] == budget
