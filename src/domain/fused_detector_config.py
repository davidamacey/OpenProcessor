"""``config.pbtxt`` of a fused detector: uint8 ``images`` in, one ``[300, 6]`` out.

The frame engine reads this config from the model repository (``engine/crates/frame_engine/src/repository/``)
for a shipped detector and for one a promote converted from a trained run
(``src/services/training/model_promote.py``). Both write this one config, so a promoted model serves
exactly like a shipped one.
"""

from __future__ import annotations

from collections.abc import Sequence


FUSED_OUTPUT_NAME = 'output0'
# One row per detection, [x1, y1, x2, y2, score, class], top 300 per image.
FUSED_OUTPUT_DIMS = (300, 6)
FUSED_INPUT_SIZE = 640
# The ONNX export batch of the trainer (docker/trainer/job_spec.py DEFAULT_EXPORT_BATCH) and the
# ``max_batch_size`` of a promoted or released detector's plan.
DEFAULT_MAX_BATCH = 8


def render_fused_config(
    served_name: str,
    max_batch: int,
    output_name: str = FUSED_OUTPUT_NAME,
    output_dims: Sequence[int] = FUSED_OUTPUT_DIMS,
    *,
    input_size: int = FUSED_INPUT_SIZE,
) -> str:
    """The ``config.pbtxt`` of an engine that takes uint8 pixels and returns the fused tensor.

    The output is FP32: its last column is the class index, which must stay integral
    (``tests/export/test_family_matrix.py``).

    Raises:
        ValueError: ``max_batch`` or ``input_size`` is not positive.
    """
    if max_batch < 1:
        raise ValueError(f'max_batch must be at least 1, got {max_batch}')
    if input_size < 1:
        raise ValueError(f'input_size must be positive, got {input_size}')
    preferred = [size for size in (8, 16, 32, 64) if size <= max_batch] or [1]
    preferred_str = ', '.join(str(b) for b in preferred)
    dims_str = ', '.join(str(d) for d in output_dims)
    return f"""name: "{served_name}"
platform: "tensorrt_plan"
max_batch_size: {max_batch}

input [
  {{
    name: "images"
    data_type: TYPE_UINT8
    dims: [ 3, {input_size}, {input_size} ]
  }}
]

# One row per detection, [x1, y1, x2, y2, score, class], in letterboxed input pixels
output [
  {{
    name: "{output_name}"
    data_type: TYPE_FP32
    dims: [ {dims_str} ]
  }}
]

dynamic_batching {{
  preferred_batch_size: [ {preferred_str} ]
  max_queue_delay_microseconds: 5000
}}

instance_group [
  {{
    count: 2
    kind: KIND_GPU
    gpus: [ 0 ]
  }}
]
"""
