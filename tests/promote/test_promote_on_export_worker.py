"""The `promote` job runs where PyTorch is: the export image's ``gpu_export`` consumer.

Only the export image carries PyTorch and Ultralytics, so a promote converts the trained checkpoint
there. These tests pin the routing, the export image's registration and its converter (a stub script
stands in for ``weights.yolo convert``), and the refusal while no export worker listens.
"""

from __future__ import annotations

import importlib
import sys
import textwrap
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.services.models.model_export import ExportWorkerUnavailableError
from src.services.training.promote_errors import EngineBuildError


if TYPE_CHECKING:
    from pathlib import Path


def _promote_tasks() -> Any:
    # export/ is on mypy_path under its bare module names, so a static `from export import` would
    # be a second name for the same file.
    return importlib.import_module('export.promote_tasks')


def test_the_promote_kind_is_routed_to_the_export_worker() -> None:
    assert KINDS['promote'].queue == TaskQueues.GPU_EXPORT
    assert ROUTES['op.promote.run'] == TaskQueues.GPU_EXPORT


def test_the_export_image_registers_the_promote_task() -> None:
    export_tasks = importlib.import_module('export.export_tasks')
    export_tasks.app.loader.import_default_modules()
    assert 'op.promote.run' in export_tasks.app.tasks


def test_the_convert_command_runs_the_yolo_converter(tmp_path: Path) -> None:
    promote_tasks = _promote_tasks()

    cmd = promote_tasks.convert_command(
        tmp_path / 'run' / 'best.pt', tmp_path / 'out', name='op_det', version=3
    )
    assert cmd[:4] == [sys.executable, '-m', 'weights.yolo', 'convert']
    assert cmd[4:] == [
        str(tmp_path / 'run' / 'best.pt'),
        '--out',
        str(tmp_path / 'out'),
        '--name',
        'op_det',
        '--version',
        '3',
        '--source-url',
        'training-run:run',
    ]


def test_the_convert_command_passes_the_callers_check_images(tmp_path: Path) -> None:
    from src.services.models import convert_run

    cmd = convert_run.convert_command(
        tmp_path / 'm.onnx',
        tmp_path / 'out',
        name='op_det',
        version=1,
        source_url='upload:op_det',
        check_images=tmp_path / 'photos',
    )
    assert cmd[-2:] == ['--check-images', str(tmp_path / 'photos')]
    plain = convert_run.convert_command(
        tmp_path / 'm.onnx', tmp_path / 'out', name='op_det', version=1, source_url='upload:op_det'
    )
    assert '--check-images' not in plain


STUB = textwrap.dedent(
    """
    import pathlib, sys
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    print("Converting", flush=True)
    if args["--version"] == "13":
        print("parse error: unsupported node", flush=True)
        sys.exit(1)
    out = pathlib.Path(args["--out"])
    out.mkdir()
    (out / "model.json").write_text("{}")
    """
)


@pytest.fixture
def stub_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    promote_tasks = _promote_tasks()

    script = tmp_path / 'stub_convert.py'
    script.write_text(STUB)

    def command(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> list[str]:
        return [sys.executable, str(script), '--out', str(out_dir), '--version', str(version)]

    monkeypatch.setattr(promote_tasks, 'convert_command', command)
    return promote_tasks


@pytest.mark.asyncio
async def test_the_converter_runs_the_command_and_leaves_the_model_folder(
    stub_convert: Any, tmp_path: Path
) -> None:
    (tmp_path / 'best.pt').write_bytes(b'the run checkpoint')
    await stub_convert.convert_native(tmp_path / 'best.pt', tmp_path / 'out', name='m', version=1)

    assert (tmp_path / 'out' / 'model.json').is_file()
    # the checkpoint stays with the model: its TensorRT engine is built from it
    assert (tmp_path / 'out' / 'source.pt').read_bytes() == b'the run checkpoint'


@pytest.mark.asyncio
async def test_a_failed_conversion_raises_with_the_output_tail(
    stub_convert: Any, tmp_path: Path
) -> None:
    with pytest.raises(EngineBuildError, match='unsupported node') as err:
        await stub_convert.convert_native(
            tmp_path / 'best.pt', tmp_path / 'out', name='m', version=13
        )
    assert 'exit 1' in str(err.value)
    assert not (tmp_path / 'out').exists()


@pytest.mark.asyncio
async def test_start_promote_refuses_while_no_export_worker_listens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from promote.conftest import make_plan

    from src.services.training import promote_job

    async def must_not_start(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('a promote nobody would run was queued')

    monkeypatch.setattr('src.services.models.model_export_jobs._consumer_listens', lambda: False)
    monkeypatch.setattr('src.services.training.promote_job.start_job', must_not_start)
    plan, payload = make_plan()

    with pytest.raises(ExportWorkerUnavailableError, match='gpu_export'):
        await promote_job.start_promote(
            cast('Any', None), uuid.uuid4(), plan, payload, requested_by='t'
        )


def test_the_convert_command_runs_the_yolo_converter_on_the_checkpoint(tmp_path: Path) -> None:
    promote_tasks = _promote_tasks()

    cmd = promote_tasks.convert_command(
        tmp_path / 'job-1' / 'best.pt', tmp_path / 'out', name='cars_det', version=2
    )

    assert cmd[:4] == [sys.executable, '-m', 'weights.yolo', 'convert']
    assert cmd[4:] == [
        str(tmp_path / 'job-1' / 'best.pt'),
        '--out',
        str(tmp_path / 'out'),
        '--name',
        'cars_det',
        '--version',
        '2',
        '--source-url',
        'training-run:job-1',
    ]


@pytest.mark.asyncio
async def test_the_converter_runs_in_export_and_a_failure_raises_with_the_output_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote_tasks = _promote_tasks()
    seen: dict[str, Any] = {}

    def command(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> list[str]:
        seen['args'] = (checkpoint, out_dir, name, version)
        script = (
            'import os, sys; print(os.getcwd()); print("FAILED: worst error above rtol", flush=True);'
            ' sys.exit(1)'
        )
        return [sys.executable, '-c', script]

    monkeypatch.setattr(promote_tasks, 'convert_command', command)

    with pytest.raises(EngineBuildError, match='worst error above rtol') as err:
        await promote_tasks.convert_native(
            tmp_path / 'best.pt', tmp_path / 'out', name='m', version=1
        )

    assert seen['args'] == (tmp_path / 'best.pt', tmp_path / 'out', 'm', 1)
    assert 'conversion of best.pt failed (exit 1)' in str(err.value)
    # weights is imported from export/, so the converter runs there
    from src.services.models import convert_run

    assert str(convert_run.EXPORT_DIR) in str(err.value)
