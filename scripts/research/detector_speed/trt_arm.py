"""The TensorRT arm of the detector speed measurement (plan 05 section 4.2 step D0, section 5.3 level L3).

Times one built TensorRT plan through the TensorRT Python API the way the native arm is timed: the input already on
the device, one captured CUDA graph, CUDA events around the replay only, the median of ``--iters`` replays after
``--warmup`` replays, at each batch. The tensors are random: a detector's time does not depend on the pixels.

Run it inside the export image that built the plan (``openprocessor-export:0.7.0`` for stack B, stack A's own export
image for A), on the card the window names (``CUDA_VISIBLE_DEVICES``), under the host lock:

    python -m scripts.research.detector_speed.trt_arm --plan model.plan --model yolo26s --precision fp16 \\
        --batches 1 8 16 32 64 --out rows.jsonl

Each output line is one JSON row (see ``measure``). Docs: TensorRT Python API (``Runtime``, ``ICudaEngine``,
``IExecutionContext.execute_async_v3``, ``set_input_shape``) and PyTorch ``torch.cuda.CUDAGraph`` (capture on a side
stream, replay on the current one), ``torch.cuda.Event(enable_timing=True)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any, Protocol


DEFAULT_BATCHES = [1, 8, 16, 32, 64]
METHOD = 'cuda_graph_device_input'


class Session(Protocol):
    device: str
    trt_version: str

    def time_graph(self, batch: int, iters: int, warmup: int) -> list[float]:
        """Milliseconds of ``iters`` graph replays at ``batch``, after ``warmup`` replays."""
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
    ap.add_argument('--precision', required=True, help='label for the row: fp16, fp32, int8')
    ap.add_argument('--batches', type=_positive, nargs='+', default=DEFAULT_BATCHES)
    ap.add_argument('--iters', type=_positive, default=50)
    ap.add_argument('--warmup', type=_positive, default=10)
    ap.add_argument('--out', type=Path, default=None, help='JSON lines file; default stdout')
    return ap.parse_args(argv)


def measure(
    plan: Path,
    model: str,
    precision: str,
    batches: list[int],
    iters: int,
    warmup: int,
    backend: Backend,
) -> list[dict[str, Any]]:
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    session = backend.open(plan)
    rows = []
    for batch in batches:
        times = session.time_graph(batch, iters, warmup)
        mid = median(times)
        rows.append(
            {
                'arm': 'tensorrt',
                'model': model,
                'precision': precision,
                'plan': plan.name,
                'plan_sha256': digest,
                'trt_version': session.trt_version,
                'device': session.device,
                'method': METHOD,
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
        self.device = torch.cuda.get_device_name(torch.cuda.current_device())
        self.trt_version = trt.__version__

    def _tensors(self, batch: int) -> list[Any]:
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
            if (
                self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                and dtype.is_floating_point
            ):
                t.uniform_(0.0, 1.0)
            self.ctx.set_tensor_address(name, t.data_ptr())
            held.append(t)
        return held

    def time_graph(self, batch: int, iters: int, warmup: int) -> list[float]:
        torch = self.torch
        held = self._tensors(batch)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.ctx.execute_async_v3(
                stream.cuda_stream
            )  # builds the kernels once, outside the capture
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.ctx.execute_async_v3(stream.cuda_stream)
        times = []
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                graph.replay()
            stream.synchronize()
            for _ in range(iters):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(float(start.elapsed_time(end)))
        del held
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.plan.is_file():
        raise SystemExit(f'no such plan: {args.plan}')
    rows = measure(
        args.plan, args.model, args.precision, args.batches, args.iters, args.warmup, real_backend()
    )
    text = ''.join(json.dumps(r) + '\n' for r in rows)
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
