"""Probe model loading and class-posterior extraction.

Builds a predict function for a probe checkpoint that returns a real
per-class posterior (top-1 class, confidence, entropy, margin) instead of
post-NMS detections. See :mod:`src.services.curation.probe_predictions` for
why the posterior matters and how the probe job uses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.logging import get_logger
from src.domain.model_families import probe_decoder


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


logger = get_logger(__name__)


# =============================================================================
# Raw (pre-NMS) prediction plumbing
# =============================================================================


class _RawPreds:
    """Wraps one image's raw pre-NMS prediction tensor.

    ``BasePredictor.stream_inference``/``write_results`` do bookkeeping
    attribute assignments on each result object post-postprocess (e.g.
    ``speed``, and ultralytics 8.4.x's ``save_dir``) -- deliberately NOT
    ``__slots__``-restricted: a fixed attribute tuple is exactly what
    broke against a newer ultralytics release setting attributes this
    module never anticipated (``'_RawPreds' object has no attribute
    'save_dir' and no __dict__ for setting new attributes``).
    """

    def __init__(self, tensor: Any) -> None:
        self.tensor = tensor
        self.speed: dict[str, float] | None = None


def _use_class_score_head(model: Any) -> None:
    """Switch an end-to-end (NMS-free) model to its one-to-many head.

    An end-to-end head (e.g. YOLO26) returns post-selection rows
    ``(max_det, 6)`` = box, confidence, class id, with no per-class scores.
    Its one-to-many branch returns the ``(4 + nc, anchors)`` class-score
    tensor the posterior is built from. Models without the toggle are left
    alone.
    """
    inner = getattr(model, 'model', None)
    if inner is not None and getattr(inner, 'end2end', False):
        inner.end2end = False


def _build_raw_predictor(model: Any) -> Any:
    """Construct a ``DetectionPredictor`` bound to ``model`` whose
    ``postprocess`` is patched to skip NMS and return the raw pre-NMS
    per-anchor tensor per image (see module docstring).

    Mirrors ``ultralytics.engine.model.Model.predict``'s own predictor
    construction so preprocessing (letterbox/normalize) and the
    ``AutoBackend`` wrapping stay identical to the high-level API — only
    the postprocess step differs.
    """
    import types

    from ultralytics.models.yolo.detect import DetectionPredictor

    args = {
        **model.overrides,
        'conf': 1e-6,  # irrelevant post-fix (no NMS filtering runs), kept low defensively
        'batch': 1,
        'mode': 'predict',
        'rect': True,
        'verbose': False,
        # Explicit, not left to ultralytics' own default (``save`` was
        # True by default in 8.4.161): any of these routes through
        # ``BasePredictor.write_results``, which calls ``result.verbose()``
        # and sets ``result.save_dir`` unconditionally -- neither of which
        # ``_RawPreds`` needs, and this pass never wants disk/window output.
        'save': False,
        'save_txt': False,
        'save_crop': False,
        'show': False,
    }
    _use_class_score_head(model)
    # Typed Any: the next lines replace the instance's ``postprocess`` method, which the class declares as a
    # method that mypy refuses to assign to.
    predictor: Any = DetectionPredictor(overrides=args, _callbacks=model.callbacks)
    predictor.setup_model(model=model.model, verbose=False)

    def _raw_postprocess(
        _self: Any, preds: Any, _img: Any, _orig_imgs: Any, **_kwargs: Any
    ) -> list[_RawPreds]:
        batch = preds[0] if isinstance(preds, (list, tuple)) else preds
        return [_RawPreds(batch[i]) for i in range(batch.shape[0])]

    predictor.postprocess = types.MethodType(_raw_postprocess, predictor)
    return predictor


def _summarize_prediction_raw(
    raw_results: list[_RawPreds], model: Any
) -> tuple[str | None, float, float, float]:
    """Pull top-1 class, confidence, entropy, and margin from a raw
    (pre-NMS) prediction tensor.

    Returns ``(class_name, confidence, entropy, margin)``. Empty/degenerate
    predictions return ``(None, 0.0, 0.0, 0.0)``.
    """
    import torch

    if not raw_results:
        return None, 0.0, 0.0, 0.0
    tensor = raw_results[0].tensor
    if tensor is None or tensor.ndim != 2 or tensor.shape[1] == 0 or tensor.shape[0] <= 4:
        return None, 0.0, 0.0, 0.0
    names = getattr(model, 'names', {})
    if names and tensor.shape[0] != 4 + len(names):
        # Not a (4 + nc, anchors) class-score tensor, e.g. end-to-end
        # post-selection rows; reading it as one would invent a posterior.
        logger.warning(
            'probe_raw_tensor_shape_mismatch',
            shape=tuple(tensor.shape),
            expected_rows=4 + len(names),
        )
        return None, 0.0, 0.0, 0.0

    cls_scores = tensor[4:, :]  # (nc, num_anchors) — per-class sigmoid scores
    if cls_scores.shape[0] == 0:
        return None, 0.0, 0.0, 0.0

    # Same box-selection criterion as ultralytics' own NMS best-class-only
    # path (`conf, j = cls.max(1, keepdim=True)`): per-anchor top-1 class
    # confidence, then the single highest-confidence anchor overall (NMS
    # would keep exactly this box as the top detection in its cluster; we
    # skip the cluster-dedup step since we only want one box per crop).
    top1_per_anchor, _ = cls_scores.max(dim=0)
    best_anchor = int(torch.argmax(top1_per_anchor).item())
    raw_row = cls_scores[:, best_anchor]  # (nc,)

    # Per-class scores are independent sigmoids; normalize by their sum. A
    # softmax over values already in [0, 1] flattens every row toward uniform.
    probs = raw_row.clamp_min(0.0)
    total = float(probs.sum().item())
    if total <= 0.0:
        return None, 0.0, 0.0, 0.0
    probs = probs / total
    top1_prob, top1_idx = torch.max(probs, dim=0)
    sorted_probs, _ = torch.sort(probs, descending=True)
    top2_prob = float(sorted_probs[1].item()) if probs.shape[0] > 1 else 0.0
    margin = float(top1_prob.item()) - top2_prob
    entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())

    cls_id = int(top1_idx.item())
    cls_name = (
        names.get(cls_id)
        if isinstance(names, dict)
        else (names[cls_id] if cls_id < len(names) else None)
    )
    return cls_name, float(top1_prob.item()), entropy, margin


# =============================================================================
# Second-architecture-family raw prediction plumbing
# =============================================================================


# Used only when the ONNX declares dynamic spatial dims (the official yolov5 export.py
# --dynamic); a static export dictates its own size.
YOLOV5_OBJ_DYNAMIC_INPUT_SIZE = 1280
YOLOV5_OBJ_LETTERBOX_PAD_VALUE = 114


class ProbeModelShapeError(RuntimeError):
    """The ONNX input or output is not the original-YOLOv5 ``(1, 3, S, S)`` -> ``(1, N, 5 + nc)``."""


def _letterbox_yolov5_objectness(img: Any, target: int) -> Any:
    """Letterbox (gray-pad) a PIL image to ``target x target`` -> NCHW
    float32 ``[0, 1]``.

    Mirrors the ingest pipeline's own letterbox convention (bilinear
    resize, centered pad, value 114) so this probe path sees the same
    preprocessing production inference already applies for this
    checkpoint family — not a second, potentially-drifted implementation.
    """
    from PIL import Image

    orig_w, orig_h = img.size
    scale = min(target / orig_h, target / orig_w)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new(
        'RGB',
        (target, target),
        (
            YOLOV5_OBJ_LETTERBOX_PAD_VALUE,
            YOLOV5_OBJ_LETTERBOX_PAD_VALUE,
            YOLOV5_OBJ_LETTERBOX_PAD_VALUE,
        ),
    )
    pad_w = (target - new_w) / 2.0
    pad_h = (target - new_h) / 2.0
    canvas.paste(resized, (int(pad_w), int(pad_h)))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
    return chw.astype(np.float32, copy=False)


def _summarize_prediction_yolov5_objectness_raw(
    raw_output: Any, class_names: dict[int, str]
) -> tuple[str | None, float, float, float]:
    """Pull top-1 class, confidence, entropy, and margin from the
    second-architecture-family's raw (pre-NMS) output: ``(num_anchors, 5 +
    nc)`` = cx,cy,w,h,obj_conf, +nc per-class sigmoid scores (already
    activated in-graph).

    Box-selection uses ``obj_conf * max(cls_conf)`` per anchor — the same
    criterion that family's own NMS applies (``x[:, 5:] *= x[:, 4:5]`` then
    best-class-only ``.max(1)``) — but the posterior itself is the anchor's
    *raw* (not objectness-scaled) per-class row normalized by its sum, matching this
    module's class-posterior convention (entropy/margin need a genuine
    distribution, not a detection score).

    Returns ``(class_name, confidence, entropy, margin)``. Empty/degenerate
    predictions return ``(None, 0.0, 0.0, 0.0)``.
    """
    if raw_output.ndim != 2 or raw_output.shape[0] == 0 or raw_output.shape[1] <= 5:
        return None, 0.0, 0.0, 0.0

    obj_conf = raw_output[:, 4]
    cls_conf = raw_output[:, 5:]
    if cls_conf.shape[1] == 0:
        return None, 0.0, 0.0, 0.0

    combined_top = obj_conf * cls_conf.max(axis=1)
    best_anchor = int(np.argmax(combined_top))
    raw_row = cls_conf[best_anchor].astype(np.float64)

    # Same sum-normalization of independent sigmoid scores as above.
    clipped = np.clip(raw_row, 0.0, None)
    total = clipped.sum()
    if total <= 0:
        return None, 0.0, 0.0, 0.0
    probs = clipped / total

    top1_idx = int(np.argmax(probs))
    top1_prob = float(probs[top1_idx])
    sorted_probs = np.sort(probs)[::-1]
    top2_prob = float(sorted_probs[1]) if probs.shape[0] > 1 else 0.0
    margin = top1_prob - top2_prob
    entropy = float(-(probs * np.log(np.clip(probs, 1e-12, None))).sum())

    cls_name = class_names.get(top1_idx)
    return cls_name, top1_prob, entropy, margin


@dataclass(frozen=True)
class ProbePredictor:
    """A probe checkpoint ready to score crops: ``predictor(crop)`` is ``(class_name, confidence, entropy,
    margin)``; ``class_names`` are the checkpoint's own output names in index order and ``input_size`` the long side
    it letterboxes a crop to."""

    run: Callable[[Any], tuple[str | None, float, float, float]]
    class_names: tuple[str, ...]
    input_size: int

    def __call__(self, crop: Any) -> tuple[str | None, float, float, float]:
        return self.run(crop)


def _model_class_names(model: Any) -> list[str]:
    names = getattr(model, 'names', {})
    return list(names.values()) if isinstance(names, dict) else list(names)


def _predictor_input_size(predictor: Any) -> int:
    """The long side the ultralytics predictor letterboxes to (its ``imgsz``: one number or a
    height and width)."""
    imgsz = predictor.args.imgsz
    return int(max(imgsz)) if isinstance(imgsz, list | tuple) else int(imgsz)


def _build_yolo11_predictor(model_path: Path) -> tuple[ProbePredictor, str]:
    """``(predict_fn, default_version_tag)`` for an ultralytics-family probe
    checkpoint (the primary, validated path)."""
    from ultralytics import YOLO

    model = YOLO(str(model_path), task='detect')
    raw_predictor = _build_raw_predictor(model)

    def predict(crop: Any) -> tuple[str | None, float, float, float]:
        raw_results = raw_predictor(source=crop)
        return _summarize_prediction_raw(raw_results, model)

    return (
        ProbePredictor(
            predict, tuple(_model_class_names(model)), _predictor_input_size(raw_predictor)
        ),
        model_path.name,
    )


class ProbeLabelsMissingError(RuntimeError):
    """No model-index -> name label source for this checkpoint.

    Per the class identity invariant, a probe's dense output index is
    local to that checkpoint and must never stand in for the project
    registry's class_id. Raised instead of guessing (e.g. reusing the
    registry's own, possibly gapped, id space as if it were the model's
    dense order).
    """


def _onnx_metadata_names(session: Any) -> dict[int, str] | None:
    """Class names from an Ultralytics ONNX export's ``names`` metadata.

    Ultralytics writes a Python-literal dict (``"{0: 'a', 1: 'b'}"``),
    keyed by the model's own dense output index -- never the project
    registry's id space, which is append-only and gets gaps as classes
    are deprecated/merged. Any other ONNX export has no such metadata.
    """
    import ast

    try:
        raw = session.get_modelmeta().custom_metadata_map.get('names')
        names = ast.literal_eval(raw) if raw else None
    except (AttributeError, SyntaxError, ValueError):
        return None
    if isinstance(names, dict):
        try:
            return {int(k): str(v) for k, v in names.items()}
        except (TypeError, ValueError):
            return None
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return None


def _probe_input_size(shape: list[Any]) -> int:
    """The square network input size an ONNX declares for ``(N, 3, H, W)``, or the dynamic
    fallback when ``H`` and ``W`` are symbolic."""
    spatial = shape[2:] if len(shape) == 4 else None
    if spatial is None:
        raise ProbeModelShapeError(f'expected a 4-D NCHW image input, got shape {shape}')
    fixed = [d for d in spatial if isinstance(d, int) and d > 0]
    if not fixed:
        return YOLOV5_OBJ_DYNAMIC_INPUT_SIZE
    if len(fixed) != 2 or fixed[0] != fixed[1]:
        raise ProbeModelShapeError(
            f'the probe letterboxes to a square, but the model input is {shape}; '
            'export it with a square --imgsz'
        )
    return fixed[0]


def _check_probe_output(shape: list[Any], num_names: int) -> None:
    """Refuse an output that is not ``[.., N, 5 + nc]`` with ``nc`` equal to the number of names."""
    width = shape[-1] if len(shape) >= 2 else None
    if isinstance(width, int) and width != 5 + num_names:
        raise ProbeModelShapeError(
            f'output width {width} does not match 5 + nc for the {num_names} names in the ONNX '
            'metadata: this is not an original-YOLOv5 [.., N, 5 + nc] export'
        )


def _build_yolov5_objectness_predictor(model_path: Path) -> tuple[ProbePredictor, str]:
    """``(predict_fn, default_version_tag)`` for the second (non-ultralytics)
    architecture family.

    Class names come from the checkpoint's own embedded ``names`` metadata
    (dense model-output order) -- never from the project class registry,
    whose id space is sparse/gapped by design (append-only, deprecated
    entries stay in place). Reusing the registry keyed by its own
    ``class_id`` as if it were the model's dense output-index table would
    silently mismap whenever the registry has a gap. The caller
    (:func:`src.services.curation.probe_predictions.run_probe_inference`)
    resolves the registry id afterward, by the *name* this predictor
    returns -- so no registry lookup belongs in here at all.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    model_input = session.get_inputs()[0]
    input_name = model_input.name
    output_name = session.get_outputs()[0].name
    input_size = _probe_input_size(list(model_input.shape))

    class_names = _onnx_metadata_names(session)
    if not class_names:
        raise ProbeLabelsMissingError(
            f'{model_path} has no embedded Ultralytics "names" ONNX metadata -- '
            "cannot determine this checkpoint's model-output-index -> class-name "
            'mapping. Re-export with the label metadata intact, or supply an '
            "explicit class-names list; the project class registry's id space "
            "must never be used as a stand-in for the model's own dense order."
        )

    _check_probe_output(list(session.get_outputs()[0].shape), len(class_names))

    def predict(crop: Any) -> tuple[str | None, float, float, float]:
        chw = _letterbox_yolov5_objectness(crop, input_size)
        raw = session.run([output_name], {input_name: chw})[0]
        raw = raw[0] if raw.ndim == 3 else raw  # strip batch dim -> (num_anchors, 85)
        return _summarize_prediction_yolov5_objectness_raw(raw, class_names)

    return ProbePredictor(predict, tuple(class_names.values()), input_size), model_path.name


def _build_predictor(model_path: Path, architecture: str) -> tuple[ProbePredictor, str]:
    """Dispatch to the architecture-specific predictor builder.

    A dedicated (non-underscore-internal) seam so tests can monkeypatch the
    whole thing and avoid loading a real model file.

    ``yolo11`` and ``yolo26`` share a builder: both are ultralytics-family
    checkpoints loaded generically via ``ultralytics.YOLO(..., task='detect')``,
    which dispatches on the checkpoint's own saved architecture rather than
    on anything this code passes in. YOLO26 is the only trained family
    (G-22), so the router/job default names it explicitly.
    """
    if probe_decoder(architecture) == 'fused':
        return _build_yolo11_predictor(model_path)
    return _build_yolov5_objectness_predictor(model_path)
