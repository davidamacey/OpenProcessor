"""Promoter factory, class map and promoted-model directory builder shared by the promoter tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.services.models.engine_build import EngineBuild
from src.services.training.model_promote import ModelPromoter


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _promoter(models_dir: Path) -> ModelPromoter:
    return ModelPromoter(engine_models_dir=models_dir)


WEIGHTS_BYTES = b'FAKE-WEIGHTS'


@dataclass
class FakeConverter:
    """Stands in for the export image's ``weights.yolo convert``: writes the model folder, or raises ``fail``.

    ``repo_during_build`` records the model repository's entries while the conversion ran, so a
    test can prove nothing was placed in the repository before the converted model existed.
    """

    models_dir: Path | None = None
    fail: BaseException | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    repo_during_build: list[str] = field(default_factory=list)

    async def __call__(self, checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
        self.calls.append(
            {'checkpoint': checkpoint, 'out_dir': out_dir, 'name': name, 'version': version}
        )
        if self.models_dir is not None:
            self.repo_during_build = sorted(
                str(p.relative_to(self.models_dir)) for p in self.models_dir.rglob('*')
            )
        if self.fail is not None:
            raise self.fail
        out_dir.mkdir(parents=True)
        (out_dir / 'model.safetensors').write_bytes(WEIGHTS_BYTES)
        (out_dir / 'model.json').write_text('{"architecture": "yolo26"}')
        # the real converter keeps the checkpoint beside the weights (model_folder.keep_source)
        (out_dir / 'source.pt').write_bytes(b'FAKE-CHECKPOINT')


@dataclass
class FakeEngines:
    """Stands in for ``engine_build.build_model_engines``: records each call with what the repository held
    then (the model's config is written before its engines are built), returns ``built`` or raises ``fail``."""

    built: EngineBuild = field(default_factory=EngineBuild)
    fail: BaseException | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def __call__(
        self, name: str, models_dir: Path, *, cancelled: Any = None
    ) -> EngineBuild | None:
        model_dir = models_dir / name
        self.calls.append(
            {
                'name': name,
                'models_dir': models_dir,
                'config': (model_dir / 'config.pbtxt').is_file(),
                'source': sorted(
                    str(p.relative_to(model_dir)) for p in model_dir.rglob('source.*')
                ),
            }
        )
        if self.fail is not None:
            raise self.fail
        return self.built


CLASS_MAP = {0: 'pickup', 1: 'sedan'}


@dataclass
class FakeRecorder:
    """Stands in for the database recorder: hands the promoter the labels it would have stored."""

    class_id_to_name: dict[int, str]
    class_remap: dict[str, Any] | None = None
    recorded: list[tuple[str, int]] = field(default_factory=list)
    withdrawn: int = 0

    @property
    def labels(self) -> list[str]:
        return [self.class_id_to_name[i] for i in sorted(self.class_id_to_name)]

    async def record(self, *, served_name: str, served_version: int) -> FakeRecorder:
        self.recorded.append((served_name, served_version))
        return self

    async def withdraw(self) -> None:
        self.withdrawn += 1


def _make_promoted_model_dir(scratch_models_dir: Path, name: str = 'op_smoke_unload_v1') -> Path:
    model_dir = scratch_models_dir / name
    v1 = model_dir / '1'
    v1.mkdir(parents=True)
    (v1 / 'model.onnx').write_bytes(b'THROWAWAY-SMOKE-WEIGHTS')
    (model_dir / 'config.pbtxt').write_text('# throwaway smoke config')
    import _fake_model_registry

    fake = _fake_model_registry.current()
    if fake is not None:
        fake.promote(name, run_job_id='job-abc')
    return model_dir


def write_float_image_onnx(path: Path, out_dims: list[int | str] | None = None) -> None:
    """A tiny valid ONNX with a float32 ``images`` input and the NMS-free ``[300, 6]`` output
    of the trainer's ``best.onnx`` (``out_dims`` replaces the per-item output dims)."""
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node('Identity', ['images'], ['output0'])
    graph = helper.make_graph(
        [node],
        'toy',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['b', 3, 8, 8])],
        [
            helper.make_tensor_value_info(
                'output0', TensorProto.FLOAT, ['b', *(out_dims or [300, 6])]
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


class FakeEngineControl:
    """The engine's repository and tensor calls the promoter makes, recorded. ``install`` puts it in
    place of ``EngineControl`` where the promoter and the reload use it."""

    def __init__(
        self,
        *,
        ready: set[str] | None = None,
        refuse_load: set[str] | None = None,
        fail_infer: bool = False,
    ) -> None:
        self.ready = set(ready or ())
        self.known: set[str] = set(self.ready)
        self.refuse_load = set(refuse_load or ())
        self.fail_infer = fail_infer
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.infers: list[tuple[str, tuple[int, ...], str]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeEngineControl:
        for module in (
            'src.services.training.model_load',
            'src.services.training.model_reload',
            'src.clients.engine_control',  # residency loads through this one
        ):
            monkeypatch.setattr(f'{module}.EngineControl', lambda *_a, **_k: self)
        return self

    async def index(self) -> list[dict[str, str]]:
        return [
            {
                'name': n,
                'version': '1',
                'state': 'READY' if n in self.ready else 'UNAVAILABLE',
                'reason': '',
            }
            for n in sorted(self.known | self.ready)
        ]

    async def is_ready(self, name: str) -> bool:
        return name in self.ready

    async def load(self, name: str) -> None:
        from src.clients.engine_control import EngineControlError

        self.load_calls.append(name)
        if name in self.refuse_load:
            raise EngineControlError('refused', status='StatusCode.INVALID_ARGUMENT')
        self.known.add(name)
        self.ready.add(name)

    async def unload(self, name: str) -> None:
        self.unload_calls.append(name)
        self.ready.discard(name)

    async def infer(self, name: str, inputs: Any, outputs: Any) -> dict[str, Any]:
        from src.clients.engine_control import EngineControlError

        array = inputs['images']
        self.infers.append((name, tuple(array.shape), str(array.dtype)))
        if self.fail_infer:
            raise EngineControlError('infer failed', status='StatusCode.INTERNAL')
        return {}
