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

Docs read: ModelOpt 0.48.0 ``modelopt.onnx.autocast.referencerunner`` and ``nodeclassifier`` (source, export image),
``modelopt.onnx.quantization.calib_utils.CalibrationDataProvider`` (one batch per model-input batch size).
"""

from __future__ import annotations

import contextlib
import copy
import importlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np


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
    from polygraphy import constants
    from polygraphy.backend.onnx import ModifyOutputs

    class StreamingReferenceRunner(ReferenceRunner):
        def _prepare_ep_list_with_trt_plugin_path(
            self, providers: Any, trt_plugins: Any
        ) -> list[Any]:
            return without_tf32(
                super()._prepare_ep_list_with_trt_plugin_path(providers, trt_plugins)
            )

        def run(self, inputs: Any = None) -> OrderedDict[str, Any]:
            model = copy.deepcopy(self.model)
            onnx_utils.clear_stale_value_info(model)
            runners, scratch = self._get_ort_runner(
                ModifyOutputs(model, outputs=constants.MARK_ALL)
            )
            stats = RunningStats()
            try:
                with runners[0] as runner:
                    for batch in self._load_inputs(inputs):
                        feed = {name: batch[name] for name in self.input_names}
                        stats.add({**feed, **runner.infer(feed_dict=feed)})
            finally:
                if scratch is not None:
                    scratch.cleanup()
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
