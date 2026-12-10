"""The TensorRT arm of the detector speed measurement (plan 05 section 4.2 step D0, section 5.3 level L3).

Times one built TensorRT plan through the TensorRT Python API the way the native arm is timed: the input already on
the device, one captured CUDA graph, CUDA events around the replay only, the median of ``--iters`` replays after
``--warmup`` replays, at each batch.

A plan with NMS inside (the ``end2end`` YOLO11, YOLOv8 and YOLOv5u plans) cannot be captured: the NVIDIA TensorRT
developer guide (CUDA graphs section, TensorRT 11.5) says layers that need host synchronization or have data-dependent
output shapes cannot be captured, and the capture fails with ``cudaErrorStreamCaptureInvalidated``. For such a plan the
arm times ``execute_async_v3`` directly on the stream (events around the enqueue, same warm-up and iterations) and the
row says so: ``method`` is ``enqueue_v3_no_graph`` and ``capture_error`` holds the capture error text. The two methods
are never mixed silently; graph rows keep ``method`` ``cuda_graph_device_input`` and ``capture_error`` null.

The input is real: ``--inputs`` names an ``.npz`` of preprocessed tensors (one array per input name, written by
``input_pin.py`` from COCO photos; the native arm is fed the same pin as ``yolors bench --inputs <pin>.f32``). A plan with NMS inside (the ``end2end`` detectors) does work that
depends on how many candidates the pixels produce, so random noise is refused for it unless ``--allow-random-input``
says the row is then a backbone-only figure. Integer inputs (the ``uint8`` face models) are filled with a fixed pattern,
never left uninitialised.

The row's ``precision`` is checked, not trusted: against the plan's entry in the models manifest (``--manifest``,
written by ``up.sh models``) and against the engine inspector's layer formats when the plan carries them; a label that
no source confirms is refused unless ``--allow-unverified-precision``. The card's PCI bus id is recorded.

Run it inside the export image that built the plan (``openprocessor-export:0.7.0`` for stack B, stack A's own export
image for A), on the card the window names (``CUDA_VISIBLE_DEVICES``), under the host lock:

    python -m scripts.research.detector_speed.trt_arm --plan model.plan --model yolo26s --precision fp16 \\
        --inputs pin_batch.npz --manifest models_manifest.json --batches 1 8 16 32 64 --out rows.jsonl

Each output line is one JSON row (see ``measure``). With ``--result-batch N`` the last stdout line is
``{"value": <median ms of batch N>, "unit": "ms", "raw": <that row>}`` for ``run_hold`` (L3 rows are one batch each). Docs: TensorRT Python API (``Runtime``, ``ICudaEngine``,
``IExecutionContext.execute_async_v3``, ``set_input_shape``) and PyTorch ``torch.cuda.CUDAGraph`` (capture on a side
stream, replay on the current one), ``torch.cuda.Event(enable_timing=True)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Protocol


DEFAULT_BATCHES = [1, 8, 16, 32, 64]
METHOD = 'cuda_graph_device_input'
METHOD_NO_GRAPH = 'enqueue_v3_no_graph'
RESULT_UNIT = 'ms'


@dataclass(frozen=True)
class Timing:
    """Per-iteration milliseconds, how they were taken, and why the graph was not used (None when it was)."""

    times: list[float]
    method: str = METHOD
    capture_error: str | None = None


def time_with_fallback(
    graph: Callable[[], list[float]], direct: Callable[[], list[float]]
) -> Timing:
    """Time by graph replay; when the capture fails, time the plain enqueue and record the capture error."""
    try:
        return Timing(graph())
    except (
        RuntimeError
    ) as exc:  # torch raises RuntimeError for a failed capture; other errors are real bugs
        return Timing(direct(), METHOD_NO_GRAPH, f'{type(exc).__name__}: {exc}')


class PrecisionError(SystemExit):
    """The row's precision label is not what the plan holds, or nothing confirms it."""


@dataclass(frozen=True)
class EngineFacts:
    """What the loaded engine says about itself (None: the plan carries no such information)."""

    bus_id: str
    layer_precisions: dict[str, int] | None
    has_nms: bool | None


class Session(Protocol):
    device: str
    trt_version: str
    facts: EngineFacts

    def time(self, batch: int, iters: int, warmup: int, inputs: dict[str, Any] | None) -> Timing:
        """Milliseconds of ``iters`` runs at ``batch`` after ``warmup`` runs: graph replays, else plain enqueues."""
        ...


class Backend(Protocol):
    def open(self, plan: Path) -> Session: ...


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--plan', type=Path, required=True, help='the built TensorRT plan (.plan)')
    ap.add_argument('--model', required=True, help='model name for the row, e.g. yolo26s')
    ap.add_argument('--precision', required=True, help='what the row claims: fp16, fp32, int8')
    ap.add_argument('--batches', type=_positive, nargs='+', default=DEFAULT_BATCHES)
    ap.add_argument('--iters', type=_positive, default=50)
    ap.add_argument('--warmup', type=_positive, default=10)
    ap.add_argument(
        '--inputs',
        type=Path,
        default=None,
        help='.npz of preprocessed tensors, one array per input name',
    )
    ap.add_argument(
        '--allow-random-input',
        action='store_true',
        help='time a plan with NMS on noise (backbone figure)',
    )
    ap.add_argument(
        '--manifest',
        type=Path,
        default=None,
        help='models_manifest.json that names this plan and its precision',
    )
    ap.add_argument('--allow-unverified-precision', action='store_true')
    ap.add_argument(
        '--result-batch',
        type=_positive,
        default=None,
        help="print run_hold's result line for this batch last",
    )
    ap.add_argument('--out', type=Path, default=None, help='JSON lines file; default stdout')
    return ap.parse_args(argv)


def count_precisions(inspector_json: str) -> dict[str, int] | None:
    """Layer counts by precision from ``IEngineInspector`` JSON, or None when the plan has no per-layer formats.

    Only an engine built with detailed profiling verbosity lists the format of each layer's tensors; otherwise the
    ``Layers`` entries are bare names.
    """
    try:
        layers = json.loads(inspector_json).get('Layers', [])
    except (ValueError, AttributeError):
        return None
    counts: dict[str, int] = {}
    for layer in layers:
        if not isinstance(layer, dict):
            return None
        text = json.dumps(layer.get('Outputs', [])).lower()
        for label, markers in (
            ('fp16', ('fp16', 'half')),
            ('fp32', ('fp32', 'float')),
            ('int8', ('int8',)),
        ):
            if any(m in text for m in markers):
                counts[label] = counts.get(label, 0) + 1
    return counts or None


def manifest_precision(manifest: Path, plan_sha256: str) -> str | None:
    """The precision a models manifest records for the plan with this SHA-256, or None when it does not list it."""
    doc = json.loads(manifest.read_text())
    for entry in (doc.get('plans') or {}).values():
        if entry.get('sha256') == plan_sha256:
            return str(entry['precision'])
    return None


def verify_precision(
    label: str, *, from_manifest: str | None, counts: dict[str, int] | None, allow_unverified: bool
) -> str:
    """Which source confirmed the label ('manifest', 'inspector' or 'unverified'); a contradiction always refuses."""
    source = 'unverified'
    if from_manifest is not None:
        if from_manifest != label:
            raise PrecisionError(
                f'--precision {label} but the models manifest built this plan as {from_manifest}'
            )
        source = 'manifest'
    if counts is not None:
        has_half = counts.get('fp16', 0) > 0
        if (label == 'fp16') != has_half and label in ('fp16', 'fp32'):
            raise PrecisionError(f'--precision {label} but the engine layers are {counts}')
        source = 'manifest+inspector' if source == 'manifest' else 'inspector'
    if source == 'unverified' and not allow_unverified:
        raise PrecisionError(
            f'nothing confirms --precision {label}: pass --manifest, or build the plan with detailed profiling '
            'verbosity, or say --allow-unverified-precision'
        )
    return source


def measure(
    plan: Path,
    model: str,
    precision: str,
    batches: list[int],
    iters: int,
    warmup: int,
    backend: Backend,
    *,
    inputs: dict[str, Any] | None = None,
    inputs_sha256: str | None = None,
    manifest: Path | None = None,
    allow_random_input: bool = False,
    allow_unverified_precision: bool = False,
) -> list[dict[str, Any]]:
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    session = backend.open(plan)
    facts = session.facts
    if facts.has_nms and inputs is None and not allow_random_input:
        raise SystemExit(
            f'{plan.name} has NMS inside: its time depends on the candidates the pixels make, so noise is not a '
            'valid input. Pass --inputs (real tensors) or --allow-random-input for a backbone-only figure.'
        )
    source = verify_precision(
        precision,
        from_manifest=manifest_precision(manifest, digest) if manifest else None,
        counts=facts.layer_precisions,
        allow_unverified=allow_unverified_precision,
    )
    rows = []
    for batch in batches:
        timing = session.time(batch, iters, warmup, inputs)
        times = timing.times
        mid = median(times)
        rows.append(
            {
                'arm': 'tensorrt',
                'model': model,
                'precision': precision,
                'precision_check': source,
                'plan': plan.name,
                'plan_sha256': digest,
                'trt_version': session.trt_version,
                'device': session.device,
                'bus_id': facts.bus_id,
                'method': timing.method,
                'capture_error': timing.capture_error,
                'input_kind': 'real' if inputs is not None else 'random',
                'inputs_sha256': inputs_sha256,
                'batch': batch,
                'iters': iters,
                'warmup': warmup,
                'median_ms': mid,
                'min_ms': min(times),
                'max_ms': max(times),
                'ms_per_image': mid / batch,
            }
        )
    return rows


def result_line(rows: list[dict[str, Any]], batch: int) -> str:
    """The ``{"value", "unit", "raw"}`` line run_hold reads: the median milliseconds of one batch's row."""
    row = next((r for r in rows if r['batch'] == batch), None)
    if row is None:
        raise SystemExit(f'--result-batch {batch} is not one of the measured batches')
    return json.dumps({'value': row['median_ms'], 'unit': RESULT_UNIT, 'raw': row})


class _TorchSession:
    """One deserialised engine and its execution context; tensors and the graph are made per batch."""

    def __init__(self, trt: Any, torch: Any, plan: Path) -> None:
        self.trt, self.torch = trt, torch
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None:
            raise SystemExit(
                f'TensorRT could not deserialise {plan}: built by a different TensorRT version?'
            )
        self.ctx = self.engine.create_execution_context()
        index = torch.cuda.current_device()
        self.device = torch.cuda.get_device_name(index)
        self.trt_version = trt.__version__
        info = self.engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        self.facts = EngineFacts(
            bus_id=str(getattr(torch.cuda.get_device_properties(index), 'pci_bus_id', '') or ''),
            layer_precisions=count_precisions(info),
            has_nms='nms' in info.lower(),
        )

    def _tensors(self, batch: int, inputs: dict[str, Any] | None) -> list[Any]:
        trt, torch = self.trt, self.torch
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        for name in names:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = list(self.engine.get_tensor_shape(name))
                self.ctx.set_input_shape(name, [batch, *shape[1:]])
        held = []
        for name in names:
            dtype = torch.from_numpy(
                trt.nptype(self.engine.get_tensor_dtype(name))(0).reshape(1)
            ).dtype
            t = torch.empty(tuple(self.ctx.get_tensor_shape(name)), dtype=dtype, device='cuda')
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._fill(t, name, batch, inputs)
            self.ctx.set_tensor_address(name, t.data_ptr())
            held.append(t)
        return held

    def _fill(self, t: Any, name: str, batch: int, inputs: dict[str, Any] | None) -> None:
        torch = self.torch
        if inputs is not None:
            if name not in inputs or len(inputs[name]) < batch:
                raise SystemExit(f'--inputs has no {batch} rows for input {name}')
            t.copy_(torch.from_numpy(inputs[name][:batch]).to(t.device, t.dtype))
        elif t.dtype.is_floating_point:
            gen = torch.Generator(device='cuda').manual_seed(0)
            t.uniform_(0.0, 1.0, generator=gen)
        else:
            pattern = torch.arange(t.numel(), device=t.device) % 251
            t.copy_(pattern.reshape(t.shape).to(t.dtype))

    def time(self, batch: int, iters: int, warmup: int, inputs: dict[str, Any] | None) -> Timing:
        held = self._tensors(batch, inputs)
        stream = self.torch.cuda.Stream()
        with self.torch.cuda.stream(stream):
            self.ctx.execute_async_v3(
                stream.cuda_stream
            )  # builds the kernels once, outside any capture
        stream.synchronize()
        timing = time_with_fallback(
            lambda: self._time_graph(stream, iters, warmup),
            lambda: self._time_enqueue(
                self.torch.cuda.Stream(), iters, warmup
            ),  # a fresh stream: the capture left the first one invalid
        )
        del held
        return timing

    def _time_graph(self, stream: Any, iters: int, warmup: int) -> list[float]:
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.ctx.execute_async_v3(stream.cuda_stream)
        return self._timed(stream, graph.replay, iters, warmup)

    def _time_enqueue(self, stream: Any, iters: int, warmup: int) -> list[float]:
        return self._timed(
            stream, lambda: self.ctx.execute_async_v3(stream.cuda_stream), iters, warmup
        )

    def _timed(self, stream: Any, run: Callable[[], Any], iters: int, warmup: int) -> list[float]:
        torch = self.torch
        times = []
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                run()
            stream.synchronize()
            for _ in range(iters):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                run()
                end.record()
                end.synchronize()
                times.append(float(start.elapsed_time(end)))
        return times


class _TorchBackend:
    def __init__(self, trt: Any, torch: Any) -> None:
        self.trt, self.torch = trt, torch

    def open(self, plan: Path) -> Session:
        return _TorchSession(self.trt, self.torch, plan)


def real_backend() -> Backend:
    try:
        import tensorrt as trt  # only the export image has TensorRT
        import torch  # the export image's torch supplies the device tensors and the graph
    except ImportError as exc:
        raise SystemExit(
            'trt_arm needs tensorrt and torch: run it inside the export image that built the plan'
        ) from exc
    return _TorchBackend(trt, torch)


def load_inputs(path: Path) -> tuple[dict[str, Any], str]:
    """The arrays of an ``.npz`` and the SHA-256 of the file (both arms must be fed the same file)."""
    import numpy as np

    with np.load(path) as archive:
        return {k: archive[k] for k in archive.files}, hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.plan.is_file():
        raise SystemExit(f'no such plan: {args.plan}')
    inputs, inputs_sha = load_inputs(args.inputs) if args.inputs else (None, None)
    rows = measure(
        args.plan, args.model, args.precision, args.batches, args.iters, args.warmup, real_backend(),
        inputs=inputs, inputs_sha256=inputs_sha, manifest=args.manifest,
        allow_random_input=args.allow_random_input, allow_unverified_precision=args.allow_unverified_precision,
    )  # fmt: skip
    text = ''.join(json.dumps(r) + '\n' for r in rows)
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    if args.result_batch is not None:
        sys.stdout.write(result_line(rows, args.result_batch) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
