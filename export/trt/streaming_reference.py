"""AutoCast's FP32 reference run with memory bounded by one calibration sample, not all of them.

ModelOpt 0.48.0 ``ReferenceRunner.run`` marks every node output as a graph output, runs every calibration batch
through ``polygraphy`` ``Comparator.run`` (which keeps each batch's full results) and only afterwards reduces them
(``_aggregate_tensor_stats``) to one ``TensorStats(absmax, min_val, max_val, shape)`` per tensor. The node classifier
(``nodeclassifier.IORangeRule``: ``absmax > data_max``; ``DepthOfReductionRule``: the tensor ``shape``) reads nothing
else. The memory is therefore the activations of all nodes times the number of batches (PE-Core L/14-336 at 64 photos:
338 GiB observed). The guide ("AutoCast (ONNX)") and the ``convert_to_mixed_precision`` signature have no option that
streams or bounds it.

``StreamingReferenceRunner`` runs the same marked model in one ONNX Runtime session, one batch at a time, and folds
each batch into running extrema at once, so the peak is one batch's activations whatever the number of photos. The
result is the same ``TensorStats`` the aggregate would have produced (max of absmax, min of minimum, max of maximum,
shape of the first batch), so the classification is unchanged.

One batch's activations are still every node output at once (``MARK_ALL`` makes each a graph output, so ONNX Runtime
cannot free it; PE-Core L/14-336 at one photo: 6 GiB, 8.5 GiB on the card with the weights), more than a 12 GB card
or one shared with other work has free. The run is therefore made in passes: the outputs are cut, in graph order,
into groups whose measured size (ONNX Runtime's own profile of one run, ``output_type_shape`` of each node) fits the
card's free memory, and the model is run once per group with only that group marked, so the rest is freed as soon as
its last consumer has run. ``absmax``, ``min``, ``max`` and the shape of a tensor depend on that tensor alone, so the
statistics are the same under any split (``tests/export/test_streaming_passes.py``), given the same arithmetic: the
sessions run with graph optimisation off (``session_options``), because ONNX Runtime's fusions depend on which outputs
are marked and moved about a quarter of the PE tensors by about 1e-6 between a one-pass and a four-pass run; off, the
two runs are identical on all 4738 tensors. A card with room for everything
runs one pass, as before; a tensor that does not fit alone is refused, never run on the CPU.

Docs read: ONNX Runtime 1.30 "Profiling Tools" (``enable_profiling``, ``profile_file_prefix``, the node events'
``output_type_shape``) and "CUDA Execution Provider" (``arena_extend_strategy`` ``kNextPowerOfTwo`` extends by
powers of two, ``kSameAsRequested`` by the request: measured here, the second used more, 10.5 GiB against 8.5 GiB, so
the default stays; ``gpu_mem_limit`` bounds only the arena); PyTorch ``torch.cuda.mem_get_info``; ModelOpt 0.48.0 ``modelopt.onnx.autocast.referencerunner`` and ``nodeclassifier`` (source, export image),
``modelopt.onnx.quantization.calib_utils.CalibrationDataProvider`` (one batch per model-input batch size).
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import logging
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import numpy as np
    import onnx
    import onnxruntime as ort

logger = logging.getLogger(__name__)

#: Device memory kept back from the outputs of a pass: the CUDA context, cuBLAS and cuDNN handles and ONNX Runtime's
#: own buffers. Measured on GPU 1: a PE session holds 2.3 GiB before any output (1.2 GiB of weights, so 1.1 GiB beyond
#: them); at a simulated 6 GiB free a 1 GiB reserve peaked at 6.3 GiB, 1.5 GiB leaves room for the difference.
RESERVE_BYTES = 3 << 29
#: The default arena extends by powers of two, so what it holds can be up to twice what a pass asks for.
ARENA_FACTOR = 2

#: What an untimed ``Cast`` may hold (a scalar or a short shape vector in practice).
MAX_ELIDED_BYTES = 1 << 20

_ITEMSIZE = {
    'float': 4,
    'float16': 2,
    'bfloat16': 2,
    'double': 8,
    'int8': 1,
    'uint8': 1,
    'int16': 2,
    'uint16': 2,
    'int32': 4,
    'uint32': 4,
    'int64': 8,
    'uint64': 8,
    'bool': 1,
}
_KERNEL_EVENT = '_kernel_time'


class ReferenceMemoryError(RuntimeError):
    """The FP32 reference cannot be run in the card's free memory (never a CPU run instead)."""


def without_tf32(providers: Sequence[Any]) -> list[Any]:
    """``providers`` with ``use_tf32=0`` on every CUDA provider: a true FP32 reference run.

    ONNX Runtime CUDA EP option ``use_tf32`` (docs "CUDA Execution Provider", ORT 1.18+) turns TF32 off for float32
    matrix multiplications and convolutions of one session. ModelOpt's provider strings (``cuda:0``) carry no option
    and the process variable ``NVIDIA_TF32_OVERRIDE`` would be recorded in the TensorRT engine built afterwards.
    """
    out: list[Any] = []
    for entry in providers:
        name, options = (entry, {}) if isinstance(entry, str) else (entry[0], dict(entry[1]))
        out.append((name, {**options, 'use_tf32': 0}) if name == 'CUDAExecutionProvider' else entry)
    return out


def node_output_names(model: onnx.ModelProto) -> list[str]:
    """Every output of a node of ``model`` that is not a ``Constant``, in graph order: what ``polygraphy``
    ``MARK_ALL`` marks (``mark_layerwise``: "all non-constant node outputs"). A constant is no reference data: AutoCast
    would keep a ``Slice`` whose end is the ``int64`` maximum in FP32 if it were."""
    return [
        out for node in model.graph.node if node.op_type != 'Constant' for out in node.output if out
    ]


def with_outputs(model: onnx.ModelProto, names: Sequence[str]) -> onnx.ModelProto:
    """A copy of ``model`` whose graph outputs are exactly ``names`` (a type is inferred, as ``MARK_ALL`` leaves it)."""
    import onnx

    marked = onnx.ModelProto()
    marked.CopyFrom(model)
    del marked.graph.output[:]
    marked.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in names)
    return marked


def _initializer_size(init: onnx.TensorProto) -> int:
    import onnx

    return math.prod(init.dims) * onnx.helper.tensor_dtype_to_np_dtype(init.data_type).itemsize


def initializer_bytes(model: onnx.ModelProto) -> int:
    """The bytes of every initializer of ``model`` (the weights ONNX Runtime copies to the card)."""
    return sum(_initializer_size(init) for init in model.graph.initializer)


def session_options() -> ort.SessionOptions:
    """The options of every session of the reference: graph optimisation off and warnings quiet.

    With optimisation on, ONNX Runtime fuses nodes around the outputs that are not marked, so the float rounding of a
    tensor depends on which group it is in (measured on the PE graph, 4 photos: 1090 of 4738 tensors differ at about
    1e-6 between one pass and four). Off, one pass and four are identical (0 differ), and a session holds no copy of
    a fused weight.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    return options


def profile_output_bytes(
    model: onnx.ModelProto,
    feed: Mapping[str, np.ndarray],
    make_session: Callable[[onnx.ModelProto, Any], Any],
) -> dict[str, int]:
    """The bytes of each node output as ONNX Runtime ran it on ``feed``, from its own profile of the run.

    The session is made by ``make_session(model, options)`` with profiling on and ``session_options()``, so each
    node keeps its name and its outputs; only the outputs of the model are held, so this fits where the all-outputs
    run does not. A node ONNX Runtime did not time (a ``Constant``, folded into the initializers) has no entry.

    Raises:
        ReferenceMemoryError: A timed node's outputs do not match the node, or have a type of unknown size.
    """
    with tempfile.TemporaryDirectory(prefix='ort-profile-') as scratch:
        options = session_options()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(scratch) / 'profile')
        session = make_session(model, options)
        session.run(None, dict(feed))
        events = json.loads(Path(session.end_profiling()).read_text(encoding='utf-8'))
        del session
    return sizes_from_profile(model, events)


def sizes_from_profile(
    model: onnx.ModelProto, events: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    """The bytes of each node output of ``model`` named by the node events of an ONNX Runtime profile.

    The ``Memcpy`` nodes ONNX Runtime adds between the card and the CPU are not in the graph and hold only copies of
    tensors it has timed, so they are skipped.

    Raises:
        ReferenceMemoryError: A timed node's outputs do not match the node, or have a type of unknown size.
    """
    outputs = {node.name: [o for o in node.output if o] for node in model.graph.node if node.name}
    sizes: dict[str, int] = {}
    for event in events:
        name = str(event.get('name', ''))
        args = event.get('args', {})
        if event.get('cat') != 'Node' or not name.endswith(_KERNEL_EVENT):
            continue
        if str(args.get('op_name', '')).startswith('Memcpy'):
            continue
        shapes = args.get('output_type_shape', [])
        names = outputs.get(name.removesuffix(_KERNEL_EVENT))
        if names is None or len(names) != len(shapes):
            raise ReferenceMemoryError(f'the profile of node {name!r} does not match the graph')
        for out, shape in zip(names, shapes, strict=True):
            ((kind, dims),) = shape.items()
            if kind not in _ITEMSIZE:
                raise ReferenceMemoryError(f'{out}: output type {kind!r} has no known size')
            sizes[out] = math.prod(dims) * _ITEMSIZE[kind]
    return sizes


def complete_sizes(model: onnx.ModelProto, profiled: Mapping[str, int]) -> dict[str, int]:
    """``profiled`` for every output of ``node_output_names`` in graph order, with one kind ONNX Runtime does not time:
    a ``Cast`` it elides when the input already has the target type (the shape arithmetic of an exported model: a
    ``Cast`` of an ``int64`` scalar to ``int64``), bounded by 8 bytes an input byte and by ``MAX_ELIDED_BYTES``.

    Raises:
        ReferenceMemoryError: Any other untimed output, or a larger ``Cast``, has no measured size.
    """
    known = {init.name: _initializer_size(init) for init in model.graph.initializer}
    sizes: dict[str, int] = {}
    for node in model.graph.node:
        if node.op_type == 'Constant':
            known.update(dict.fromkeys(node.output, 0))
            continue
        for out in node.output:
            if not out:
                continue
            if out in profiled:
                sizes[out] = profiled[out]
            elif node.op_type == 'Cast' and all(i in sizes or i in known for i in node.input):
                sizes[out] = 8 * sum(sizes.get(i, known.get(i, 0)) for i in node.input)
                if sizes[out] > MAX_ELIDED_BYTES:
                    raise ReferenceMemoryError(
                        f'{out}: node {node.name!r} has no measured output size'
                    )
            else:
                raise ReferenceMemoryError(f'{out}: node {node.name!r} has no measured output size')
    return sizes


def group_budget(free_bytes: int, weights_bytes: int) -> int:
    """The bytes of outputs one pass may hold on a card with ``free_bytes`` free and ``weights_bytes`` of weights to
    load: what is left after the weights and the reserve, halved for the arena's rounding.

    Raises:
        ReferenceMemoryError: Nothing is left: the weights and the reserve do not fit in what is free.
    """
    room = free_bytes - weights_bytes - RESERVE_BYTES
    if room <= 0:
        raise ReferenceMemoryError(
            f'{free_bytes >> 20} MiB free on the card; the reference needs the {weights_bytes >> 20} MiB of '
            f'weights and {RESERVE_BYTES >> 20} MiB more'
        )
    return room // ARENA_FACTOR


def plan_groups(sizes: Mapping[str, int], budget: int) -> list[list[str]]:
    """``sizes`` cut, in order, into groups of at most ``budget`` bytes each.

    Raises:
        ReferenceMemoryError: One tensor alone is larger than ``budget``.
    """
    groups: list[list[str]] = [[]]
    held = 0
    for name, size in sizes.items():
        if size > budget:
            raise ReferenceMemoryError(
                f'{name}: one output of {size >> 20} MiB does not fit the {budget >> 20} MiB a pass may hold'
            )
        if held + size > budget:
            groups.append([])
            held = 0
        groups[-1].append(name)
        held += size
    return [group for group in groups if group]


def cuda_device_of(providers: Sequence[Any]) -> int | None:
    """The ``device_id`` of the first CUDA provider of an ONNX Runtime provider list, ``None`` without one."""
    for entry in providers:
        name, options = (entry, {}) if isinstance(entry, str) else (entry[0], entry[1])
        if name == 'CUDAExecutionProvider':
            return int(options.get('device_id', 0))
    return None


def device_free_bytes(device: int) -> int:
    """Free device memory of CUDA device ``device`` now (``torch.cuda.mem_get_info``)."""
    import torch

    return int(torch.cuda.mem_get_info(device)[0])


def reference_stats(
    model: onnx.ModelProto,
    feeds: Sequence[Mapping[str, np.ndarray]],
    groups: Sequence[Sequence[str]],
    open_runner: Callable[[onnx.ModelProto], Any],
) -> RunningStats:
    """The statistics of every node output over every feed, one pass per group of outputs.

    ``open_runner(marked)`` is a context manager yielding ``infer(feed) -> {name: array}`` for the model marked with
    one group. Each pass folds its group's tensors batch by batch; a tensor is in one group only, so the passes'
    statistics are disjoint and nothing is merged.

    Raises:
        ReferenceMemoryError: ``groups`` do not cover every node output of the model.
    """
    missing = [
        name for name in node_output_names(model) if name not in {n for g in groups for n in g}
    ]
    if missing:
        raise ReferenceMemoryError(
            f'the passes miss {len(missing)} outputs, among them {missing[0]}'
        )
    stats = RunningStats()
    for number, group in enumerate(groups, 1):
        logger.info('reference pass %d of %d: %d outputs', number, len(groups), len(group))
        with open_runner(with_outputs(model, group)) as infer:
            for feed in feeds:
                stats.add({**feed, **infer(dict(feed))})
    return stats


class RunningStats:
    """Per-tensor extrema folded in one batch at a time."""

    def __init__(self) -> None:
        self._stats: dict[str, list[Any]] = {}

    def add(self, batch: Mapping[str, np.ndarray]) -> None:
        import numpy as np

        for name, data in batch.items():
            if data.size:
                low, high = float(np.min(data)), float(np.max(data))
                peak = float(np.max(np.abs(data)))
            else:
                low = high = peak = 0.0
            seen = self._stats.get(name)
            if seen is None:
                self._stats[name] = [peak, low, high, tuple(data.shape)]
            else:
                seen[0], seen[1], seen[2] = (
                    max(seen[0], peak),
                    min(seen[1], low),
                    max(seen[2], high),
                )

    def items(self) -> Iterator[tuple[str, tuple[float, float, float, tuple[int, ...]]]]:
        yield from ((name, (s[0], s[1], s[2], s[3])) for name, s in self._stats.items())


def streaming_runner_class() -> type:
    """``ReferenceRunner`` with a ``run`` that keeps one batch of activations at a time (imports ModelOpt)."""
    from collections import OrderedDict

    from modelopt.onnx import utils as onnx_utils
    from modelopt.onnx.autocast.referencerunner import ReferenceRunner, TensorStats

    class StreamingReferenceRunner(ReferenceRunner):
        def _prepare_ep_list_with_trt_plugin_path(
            self, providers: Any, trt_plugins: Any
        ) -> list[Any]:
            return without_tf32(
                super()._prepare_ep_list_with_trt_plugin_path(providers, trt_plugins)
            )

        def _session(self, model: Any, options: Any) -> Any:
            import onnxruntime as ort

            if onnx_utils.check_model_uses_external_data(
                model
            ) or onnx_utils.is_model_too_large_for_protobuf(model):
                with tempfile.TemporaryDirectory(prefix='ort-session-') as scratch:
                    path = str(Path(scratch) / 'model.onnx')
                    onnx_utils.save_onnx(model, path, save_as_external_data=True)
                    return ort.InferenceSession(path, options, providers=self.providers)
            return ort.InferenceSession(
                model.SerializeToString(), options, providers=self.providers
            )

        @contextlib.contextmanager
        def _open(self, marked: Any) -> Iterator[Callable[[dict[str, Any]], Any]]:
            session = self._session(marked, session_options())
            names = [out.name for out in session.get_outputs()]
            yield lambda feed: dict(zip(names, session.run(names, feed), strict=True))

        def _groups(self, model: Any, first: Any) -> list[list[str]]:
            names = node_output_names(model)
            device = cuda_device_of(self.providers)
            if device is None:
                return [names]
            budget = group_budget(device_free_bytes(device), initializer_bytes(model))
            sizes = complete_sizes(model, profile_output_bytes(model, first, self._session))
            groups = plan_groups(sizes, budget)
            logger.info(
                'reference: %d outputs, %d MiB, %d MiB a pass may hold: %d pass(es)',
                len(names),
                sum(sizes.values()) >> 20,
                budget >> 20,
                len(groups),
            )
            return groups

        def run(self, inputs: Any = None) -> OrderedDict[str, Any]:
            model = copy.deepcopy(self.model)
            onnx_utils.clear_stale_value_info(model)
            feeds = [
                {name: batch[name] for name in self.input_names}
                for batch in self._load_inputs(inputs)
            ]
            stats = reference_stats(model, feeds, self._groups(model, feeds[0]), self._open)
            return OrderedDict(
                (name, TensorStats(absmax=peak, min_val=low, max_val=high, shape=shape))
                for name, (peak, low, high, shape) in stats.items()
            )

    return StreamingReferenceRunner


@contextlib.contextmanager
def streaming_reference() -> Iterator[None]:
    """Make ``convert_to_mixed_precision`` use ``StreamingReferenceRunner`` for the length of the block."""
    convert: Any = importlib.import_module('modelopt.onnx.autocast.convert')

    original = convert.ReferenceRunner
    convert.ReferenceRunner = streaming_runner_class()
    try:
        yield
    finally:
        convert.ReferenceRunner = original
