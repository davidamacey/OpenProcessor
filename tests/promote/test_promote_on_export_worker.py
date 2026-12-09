"""The `promote` job runs where TensorRT is: the export image's ``gpu_export`` consumer.

The shipped Triton image serves TensorRT plans only (``Dockerfile.triton``), so a promote builds
the engine of the trained ONNX; only the export image carries TensorRT. These tests pin the
routing, the export image's registration and its engine builder (a stub build script stands in
for ``yolo_trt_build.py``), and the refusal while no export worker listens.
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


def test_the_build_command_runs_the_engine_build_script(tmp_path: Path) -> None:
    promote_tasks = _promote_tasks()

    cmd = promote_tasks.build_command(
        tmp_path / 'a.onnx', tmp_path / 'a.plan', max_batch=8, input_size=640, fp16=True
    )
    assert cmd[:2] == [sys.executable, str(promote_tasks.BUILD_SCRIPT)]
    assert promote_tasks.BUILD_SCRIPT.name == 'yolo_trt_build.py'
    assert cmd[2:] == [
        '--onnx',
        str(tmp_path / 'a.onnx'),
        '--plan',
        str(tmp_path / 'a.plan'),
        '--max-batch',
        '8',
        '--input-size',
        '640',
    ]
    fp32 = promote_tasks.build_command(
        tmp_path / 'a.onnx', tmp_path / 'a.plan', max_batch=8, input_size=640, fp16=False
    )
    assert fp32[-1] == '--fp32'


STUB = textwrap.dedent(
    """
    import pathlib, sys
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    print("Building TensorRT engine", flush=True)
    if pathlib.Path(args["--onnx"]).read_bytes() != b"trained-onnx":
        sys.exit(3)
    if args["--max-batch"] == "13":
        print("parse error: unsupported node", flush=True)
        sys.exit(1)
    pathlib.Path(args["--plan"]).write_bytes(b"plan-bytes")
    """
)


@pytest.fixture
def stub_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    promote_tasks = _promote_tasks()

    script = tmp_path / 'stub_build.py'
    script.write_text(STUB)
    monkeypatch.setattr(promote_tasks, 'BUILD_SCRIPT', script)
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    onnx = run_dir / 'best.onnx'
    onnx.write_bytes(b'trained-onnx')
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    return promote_tasks, onnx, scratch


@pytest.mark.asyncio
async def test_the_builder_builds_from_a_copy_beside_the_plan(stub_build: Any) -> None:
    promote_tasks, onnx, scratch = stub_build
    plan = scratch / 'model.plan'

    await promote_tasks.build_engine(onnx, plan, max_batch=8, input_size=640, fp16=True)

    assert plan.read_bytes() == b'plan-bytes'
    # The run directory is mounted read-only and the FP16 bake writes beside its input.
    assert (scratch / 'model.onnx').read_bytes() == b'trained-onnx'
    assert sorted(p.name for p in onnx.parent.iterdir()) == ['best.onnx']


@pytest.mark.asyncio
async def test_a_failed_build_raises_with_the_output_tail(stub_build: Any) -> None:
    promote_tasks, onnx, scratch = stub_build

    with pytest.raises(EngineBuildError, match='unsupported node') as err:
        await promote_tasks.build_engine(
            onnx, scratch / 'model.plan', max_batch=13, input_size=640, fp16=True
        )
    assert 'exit 1' in str(err.value)
    assert not (scratch / 'model.plan').exists()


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
    assert str(promote_tasks.EXPORT_DIR) in str(err.value)
