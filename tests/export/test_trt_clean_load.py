"""export/trt/backend.py: an engine the builder wrote must load in a process that is not the builder.

TensorRT records ``NVIDIA_TF32_OVERRIDE`` in the plan and refuses to load it where the variable differs ("Myelin:
Inconsistent setting of NVIDIA_TF32_OVERRIDE env var at build 0 and at execution -1"). The frame engine sets none, so
the builder refuses a TF32 variable and proves the plan loads in a fresh process with none.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import backend as bk


def test_a_tf32_variable_in_the_builder_refuses_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', '0')
    with pytest.raises(bk.BuildError, match='NVIDIA_TF32_OVERRIDE'):
        bk.refuse_build_environment()


def test_a_clean_environment_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: a clean environment builds
    monkeypatch.delenv('NVIDIA_TF32_OVERRIDE', raising=False)
    bk.refuse_build_environment()


def test_the_load_check_runs_in_a_process_without_the_tf32_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', '0')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3')
    seen: dict[str, Any] = {}

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.update(cmd=cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(bk.subprocess, 'run', run)
    bk.verify_loads_in_clean_process(tmp_path / 'engine.plan')
    assert 'NVIDIA_TF32_OVERRIDE' not in seen['env']
    assert seen['env']['CUDA_VISIBLE_DEVICES'] == '3'
    assert seen['cmd'][-1] == str(tmp_path / 'engine.plan')
    assert seen['timeout'] > 0
    # not `-I`: isolated mode drops the user site, where the builder's tensorrt wheel is installed
    assert '-I' not in seen['cmd']
    assert seen['cwd'] == tmp_path


def test_a_plan_that_does_not_load_in_a_clean_process_fails_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd, 1, '', 'Myelin: Inconsistent setting of NVIDIA_TF32_OVERRIDE'
        )

    monkeypatch.setattr(bk.subprocess, 'run', run)
    with pytest.raises(bk.BuildError, match='Inconsistent setting'):
        bk.verify_loads_in_clean_process(tmp_path / 'engine.plan')


def test_the_load_check_keeps_the_users_site_packages_where_tensorrt_is_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The export image installs tensorrt for the user (~/.local); `python -I` drops that site and the check could
    # not import it ("No module named 'tensorrt'"), failing every engine it had just built. `-P` keeps the
    # current directory off the path, which is what the isolation was for.
    seen: dict[str, Any] = {}

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen['cmd'] = cmd
        return subprocess.CompletedProcess(cmd, 0, '', '')

    monkeypatch.setattr(bk.subprocess, 'run', run)
    bk.verify_loads_in_clean_process(tmp_path / 'engine.plan')
    assert '-I' not in seen['cmd']
    assert '-s' not in seen['cmd']
    assert '-P' in seen['cmd']
