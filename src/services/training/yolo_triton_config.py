"""The promote defaults and the ``labels.txt`` of a promoted YOLO26 model.

A promoted model is served as a TensorRT plan built from the trained run's ONNX (the shipped
Triton image carries the TensorRT backend only, ``Dockerfile.triton``); its ``config.pbtxt`` is the
fused-detector config every served detector uses (``src/domain/fused_detector_config.py``).

YOLO26's one-to-one (NMS-free) head gives a single output tensor ``(N, 300, 6)`` per batch row,
``[x1, y1, x2, y2, score, class_id]``, with NMS inside the forward pass. An 8.4.x export writes
the raw one-to-many head unless ``nms=False`` is passed (https://docs.ultralytics.com/modes/export/),
so the trainer exports with ``src.domain.model_families.export_kwargs``; promote refuses any ONNX
whose output is not ``[300, 6]`` (``onnx_head.py``). ``class_id`` is float-encoded; clients cast
it to int.
"""

from __future__ import annotations

from src.domain.fused_detector_config import FUSED_INPUT_SIZE


DEFAULT_INPUT_SIZE = FUSED_INPUT_SIZE
# The trainer's ONNX export batch (docker/trainer/job_spec.py DEFAULT_EXPORT_BATCH).
DEFAULT_MAX_BATCH = 8


def render_labels_file(class_id_to_name: dict[int, str]) -> str:
    """Render the ``labels.txt`` file: one class name per line, in id order.

    YOLO26 outputs class ids as floats in ``output0[..., 5]``; the
    ``/detect`` route's name lookup reads this file to map an id to a
    human-readable label. For a subset-trained model where the original
    registry ids were renumbered to ``0..N-1`` contiguous, the caller
    is responsible for passing the *renumbered* mapping.
    """
    if not class_id_to_name:
        return ''
    max_id = max(class_id_to_name.keys())
    lines: list[str] = []
    for i in range(max_id + 1):
        name = class_id_to_name.get(i, '')
        if not name:
            # Treat gaps as "unknown_<id>" so a misconfigured model
            # serving doesn't return a blank label.
            name = f'unknown_{i}'
        lines.append(name)
    return '\n'.join(lines) + '\n'


__all__ = [
    'DEFAULT_INPUT_SIZE',
    'DEFAULT_MAX_BATCH',
    'render_labels_file',
]
