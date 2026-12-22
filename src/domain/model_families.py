"""What export a detection head needs, in one place the API and the trainer both read.

Standard library only: the trainer image carries ``src/domain`` and nothing of the web stack.

Ultralytics' ``nms`` export argument picks the head that is served
(https://docs.ultralytics.com/modes/export/): ``True`` embeds NMS for a head that needs it,
``False`` selects the NMS-free one-to-one head, and the default (``None``) exports the raw
one-to-many head, which this repository never serves. Both served exports end in the same
``[batch, 300, 6]`` tensor (``x1, y1, x2, y2, score, class``).
"""

from __future__ import annotations

import pickletools  # nosec B403 - only disassembles a pickle stream, never loads it
import zipfile
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pathlib import Path


ONE2ONE = 'one2one'
NMS = 'nms'

MAX_DET = 300
NMS_IOU = 0.7
NMS_CONF = 0.25


# The ``architecture`` names a converted detector's manifest carries that the native engine builds a
# template for (``engine/crates/yolors/src/arch/spec.rs``, ``ARCHITECTURES``). An upload whose architecture
# is not here is refused ``family_not_served``. ``scripts/codegen/yolo_architectures_contract.py`` renders this
# tuple to ``contracts/json/yolo_architectures.json``; a Rust test holds the two lists equal.
SERVED_ARCHITECTURES: tuple[str, ...] = (
    'yolo26',
    'yolo11',
    'yolov8',
    'yolov8-p6',
    'yolov5u',
    'yolov5u-p6',
    'yolov5',
    'yolov5-p6',
    'yolov5-v5',
)


# The tasks a model can have, read from its head and never typed by a person. ``detect`` is served in this release;
# the others are named so that a refusal and a screen can say what is not in it.
MODEL_TASKS: tuple[str, ...] = ('detect', 'classify', 'embed', 'segment', 'ocr')
SERVED_TASKS: tuple[str, ...] = ('detect',)
# The longest sentence a person may give for what an uploaded model is for.
PURPOSE_MAX_CHARS = 256


@dataclass(frozen=True)
class FamilySpec:
    """One detection family: how it is probed and decoded."""

    name: str
    # The ``architecture`` a probe request names for this family; ``None`` when it is not
    # selectable there (the Ultralytics loader dispatches on the checkpoint, so the named
    # architectures are the ones the probe has always accepted).
    probe_architecture: str | None
    # ``fused``: the served output is the ``[batch, 300, 6]`` tensor. ``objectness``: the raw
    # original-YOLOv5 ``[anchors, 5 + nc]`` output, decoded in Python.
    decoder: str


# ``yolov5_original`` is last so ``PROBE_ARCHITECTURES`` keeps its documented order. It is the original
# YOLOv5 ONNX, which is probed and decoded but never converted.
FAMILIES: tuple[FamilySpec, ...] = (
    FamilySpec('yolov5u', None, 'fused'),
    FamilySpec('yolov8', None, 'fused'),
    FamilySpec('yolo11', 'yolo11', 'fused'),
    FamilySpec('yolo26', 'yolo26', 'fused'),
    FamilySpec('yolov5_original', 'yolov5_objectness', 'objectness'),
)

PROBE_ARCHITECTURES: tuple[str, ...] = tuple(
    spec.probe_architecture for spec in FAMILIES if spec.probe_architecture is not None
)


def probe_decoder(architecture: str) -> str:
    """``fused`` or ``objectness`` for a probe architecture; an unknown name is refused."""
    for spec in FAMILIES:
        if spec.probe_architecture == architecture:
            return spec.decoder
    raise ValueError(
        f'unknown probe architecture {architecture!r} (expected one of {PROBE_ARCHITECTURES})'
    )


def head_kind_of(head_module: object) -> str:
    """``one2one`` for the NMS-free head (YOLO26, YOLOv10), else ``nms``.

    Only ``one2one_cv2`` identifies the branch: ``model.end2end`` reads ``False`` for a loaded
    YOLO26 checkpoint, and 8.4 heads expose a ``one2one`` property whether or not the branch
    exists.
    """
    return ONE2ONE if hasattr(head_module, 'one2one_cv2') else NMS


def export_kwargs(head_kind: str, max_batch: int) -> dict[str, Any]:
    """The ``model.export`` arguments that select the served head, for ``format='onnx'``.

    ``max_batch`` is the frame engine ``max_batch_size``: the export batch caps the dynamic axis, and
    an NMS export returns empty rows for images past it.
    """
    if head_kind == ONE2ONE:
        return {'nms': False, 'batch': max_batch}
    if head_kind == NMS:
        return {
            'nms': True,
            'agnostic_nms': True,
            'iou': NMS_IOU,
            'conf': NMS_CONF,
            'max_det': MAX_DET,
            'batch': max_batch,
        }
    raise ValueError(f'no export recipe for head kind {head_kind!r}')


_YOLOV5_REPO_MODULES = ('models.yolo', 'models.common', 'models.experimental')


def is_original_yolov5(path: Path) -> bool:
    """True when the checkpoint pickles classes from the original ``ultralytics/yolov5`` repo.

    The Ultralytics library cannot load such a file; ``weights/yolov5_pt.py`` of the export image reads it
    without running that repository's code. The pickle stream is only disassembled (``pickletools``), never
    executed.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            member = next((n for n in archive.namelist() if n.endswith('data.pkl')), None)
            if member is None:
                return False
            data = archive.read(member)
    except (OSError, zipfile.BadZipFile):
        return False
    try:
        return any(
            isinstance(arg, str) and arg.startswith(_YOLOV5_REPO_MODULES)
            for _, arg, _ in pickletools.genops(data)
        )
    except (ValueError, EOFError, IndexError):  # a stream pickletools cannot read
        return False
