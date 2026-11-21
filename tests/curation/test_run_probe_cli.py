"""Tests for the probe-inference backfill driver (``scripts/curation/run_probe.py``).

The resume and page-size plumbing of :mod:`src.services.curation.probe_predictions` is held by
``tests/curation/test_probe_predictions.py``; here the CLI wiring is proved with the service and the
project binding replaced.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from types import ModuleType

    import pytest

PROJECT = uuid.UUID(int=5)


def _load_script(monkeypatch: pytest.MonkeyPatch | None = None) -> ModuleType:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / 'scripts' / 'curation' / 'run_probe.py'
    spec = importlib.util.spec_from_file_location('curation_run_probe_cli_test', script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if monkeypatch is not None:

        async def without_engine(awaitable: Any, _name: str, **_: Any) -> Any:
            return await awaitable  # the service is replaced: no database engine is needed

        monkeypatch.setattr(module, 'run_with_engine', without_engine)
        monkeypatch.setattr('src.config.project_context.current_project_id', lambda: PROJECT)
        monkeypatch.setattr(
            'src.db.session.project_sessions', lambda project: ('sessions', project)
        )
    return module


def test_default_model_version():
    mod = _load_script()
    assert mod.default_model_version(Path('/runs/probe-3/weights/best.onnx')) == 'probe-3'
    assert mod.default_model_version(Path('/models/detector_v2.onnx')) == 'detector_v2'


def test_cli_defaults_to_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_async_main(args):
        captured['args'] = args
        return 0

    monkeypatch.setattr(mod, '_async_main', fake_async_main)
    monkeypatch.setattr(sys, 'argv', ['run_probe.py', '--model', 'm.onnx'])
    assert mod.main() == 0
    assert captured['args'].dry_run is True
    assert captured['args'].architecture == 'yolo26'


def test_cli_dry_run_counts_without_scoring(monkeypatch, tmp_path, capsys) -> None:
    mod = _load_script(monkeypatch)
    model = tmp_path / 'm.onnx'
    model.write_bytes(b'')
    counts: list[dict[str, Any]] = []

    async def count(open_session, project, **kwargs):
        counts.append({'open_session': open_session, 'project': project, **kwargs})
        return 2

    async def must_not_run(*_a, **_kw):
        raise AssertionError('dry-run must not load the model or write')

    monkeypatch.setattr(mod, 'count_probe_candidates', count)
    monkeypatch.setattr(mod, 'run_probe_inference', must_not_run)
    monkeypatch.setattr(sys, 'argv', ['run_probe.py', '--model', str(model)])

    assert mod.main() == 0
    assert 'candidates=2' in capsys.readouterr().out
    assert counts == [
        {
            'open_session': ('sessions', PROJECT),
            'project': PROJECT,
            'architecture': 'yolo26',
            'skip_version': None,
        }
    ]


def test_cli_apply_calls_the_service_with_resume(monkeypatch, tmp_path) -> None:
    mod = _load_script(monkeypatch)
    model = tmp_path / 'weights' / 'best.onnx'
    model.parent.mkdir()
    model.write_bytes(b'')
    calls: list[dict[str, Any]] = []

    async def count(_open_session, _project, **_kw):
        return 2

    async def fake_run(model_path, open_session, project, **kwargs):
        calls.append(
            {'model_path': model_path, 'open_session': open_session, 'project': project, **kwargs}
        )
        return 1

    monkeypatch.setattr(mod, 'count_probe_candidates', count)
    monkeypatch.setattr(mod, 'run_probe_inference', fake_run)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'run_probe.py',
            '--model',
            str(model),
            '--architecture',
            'yolov5_objectness',
            '--model-version',
            'run-7',
            '--resume',
            '--page-size',
            '64',
            '--limit',
            '10',
            '--apply',
        ],
    )

    assert mod.main() == 0
    assert len(calls) == 1
    call = calls[0]
    assert call['open_session'] == ('sessions', PROJECT)
    assert call['project'] == PROJECT
    assert call['architecture'] == 'yolov5_objectness'
    assert call['model_version'] == 'run-7'
    assert call['resume'] is True
    assert call['page_size'] == 64
    assert call['max_crops'] == 10


def test_cli_missing_model_fails(monkeypatch, tmp_path) -> None:
    mod = _load_script(monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['run_probe.py', '--model', str(tmp_path / 'nope.onnx')])
    assert mod.main() == 1
