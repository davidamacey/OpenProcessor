"""The fused Ultralytics ONNX of the DeepStream video tier: ``output0 [batch, 300, 6]``.

The photo stack no longer exports ONNX for an engine (the converters in ``weights/`` read the
checkpoint itself); this is what is left of that export, used only by ``video_models.py`` while the
DeepStream video engine stays. It goes with that tier (plan P7.5).

``YOLO(pt).export(format='onnx', ...)`` with the ``nms`` argument selects the head that is served
(https://docs.ultralytics.com/modes/export/): the NMS-free one-to-one head of YOLO26 and YOLOv10
(``nms=False``), or NMS embedded in the graph for every other family (``nms=True``). Both end in
the same tensor of ``[x1, y1, x2, y2, score, class]`` rows in letterboxed input pixels
(``src/domain/model_families.py`` holds the recipes). A graph that is not that tensor is refused.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import model_store
import onnx

from src.domain.model_families import MAX_DET, export_kwargs, head_kind_of


if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger(__name__)

IMG_SIZE = 640
# ``dynamic=True`` only traces on the CPU, and the video engine builds its FP16 engine from this FP32
# graph; the main environment's CUDA torch would otherwise pick the GPU and half precision.
DEVICE = 'cpu'

#: The one built-in model the video export starts from (the pinned weights file the download fetches).
YOLO26_SMALL_PT = str(model_store.SOURCE_DIR / 'yolo26s.pt')
YOLO26_SMALL_NAME = 'yolo26_small'


def load_model(pt_file: str) -> YOLO:
    """The Ultralytics model of a ``.pt`` file."""
    from ultralytics import YOLO

    return YOLO(pt_file)


def validate_pt_file(pt_file: str) -> str | None:
    """Why ``pt_file`` cannot be exported, or ``None`` when it is a non-empty file."""
    path = Path(pt_file)
    if not path.is_file():
        return f'Model file not found: {pt_file}'
    if path.stat().st_size == 0:
        return f'Model file is empty: {pt_file}'
    return None


def extract_class_names(model: YOLO) -> list[str]:
    """The class names of a loaded model in index order (``model.names``: a dict or a list)."""
    names = getattr(model, 'names', None)
    if isinstance(names, dict) and names:
        return [names.get(i, f'class_{i}') for i in range(max(names) + 1)]
    if isinstance(names, list):
        return names
    logger.warning('Could not extract class names from model')
    return []


def save_labels_file(class_names: list[str], model_dir: Path) -> Path | None:
    """Write ``labels.txt`` (one class name a line) into ``model_dir``; ``None`` when there are none."""
    if not class_names:
        return None
    labels_path = model_dir / 'labels.txt'
    labels_path.write_text(''.join(f'{name}\n' for name in class_names))
    logger.info(f'Saved {len(class_names)} class names to: {labels_path}')
    return labels_path


def inspect_fused_output(onnx_path: Path) -> tuple[str, list[int]]:
    """Return the fused output tensor's (name, per-item dims).

    The fused export emits exactly one output shaped ``(batch, max_det, 6)``. Anything else is
    refused: the raw one-to-many head would be served and decoded as if it were NMS-free.
    """
    graph = onnx.load(str(onnx_path)).graph
    outputs = list(graph.output)
    if len(outputs) != 1:
        raise RuntimeError(
            f'Expected a single fused output, got {[o.name for o in outputs]} — '
            'is this really a YOLO26 (end2end) export?'
        )
    out = outputs[0]
    dims = [d.dim_value if d.dim_value > 0 else -1 for d in out.type.tensor_type.shape.dim[1:]]
    if dims != [MAX_DET, 6]:
        raise RuntimeError(
            f'Output {out.name!r} has per-item dims {dims}, expected [{MAX_DET}, 6]: raw '
            'one-to-many head: the export did not select the NMS-free head (nms=False)'
        )
    logger.info(f'Fused output: name={out.name} per-item dims={dims}')
    return out.name, dims


def export_fused_onnx(
    model: YOLO, name: str, max_batch: int, out_dir: Path
) -> tuple[Path, str, tuple[str, list[int]]]:
    """Export the fused ONNX to ``{out_dir}/{name}/1/model.onnx``.

    Returns the path, the model's head kind and the checked output (name, per-item dims). The
    export ``batch`` is ``max_batch``: with NMS in the graph it is a hard cap on the images
    answered per call (the NMS is unrolled for it).
    """
    kind = head_kind_of(
        cast('Any', model.model).model[-1]
    )  # ultralytics types YOLO.model as str | Module | None
    logger.info(f'Exporting fused ONNX ({kind} head, imgsz={IMG_SIZE}, batch={max_batch})...')
    exported = Path(
        model.export(
            format='onnx',
            imgsz=IMG_SIZE,
            dynamic=True,
            simplify=True,
            device=DEVICE,
            **export_kwargs(kind, max_batch),
        )
    )
    target = out_dir / name / '1' / 'model.onnx'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(exported, target)
    logger.info(f'ONNX saved: {target}')
    return target, kind, inspect_fused_output(target)
