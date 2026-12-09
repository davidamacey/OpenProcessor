"""Side-by-side comparison of a freshly trained run against the incumbent.

After a run finishes, the trainer can evaluate whichever model is *currently*
served (by the frame engine for a native family, by Triton for any other) on the same frozen test split the candidate was scored on, and
emit a per-class delta. The frontend renders that as a "does this beat what we
serve today?" panel.

This is **informational, not a promote gate** -- the real gate lives in
``src/services/training/triton_promote.py``. The evaluator here is deliberately
lightweight (greedy IoU matching at a fixed score threshold, no 101-point COCO
interpolation), and it samples at most
:data:`COMPARE_MAX_IMAGES` test images so a 50k holdout doesn't turn into an
hour of inference.

Configuration (all optional; comparison is skipped entirely when the incumbent
list is empty, which is the default):

``OP_TRAIN_INCUMBENT_MODELS``
    Comma-separated model names to probe, in preference order. The first
    one reported ``READY`` by the server that holds it (Triton's repository index, or the
    engine's ``ModelReady``) is used. Unset means "no
    incumbent configured" -- the comparison is skipped and ``compare`` stays
    ``null``, which is what a fresh deployment with nothing to compare against
    should see.
``OP_TRITON_HTTP_URL``
    Triton HTTP endpoint. Default ``http://triton-server:8000``.
``OP_TRITON_MODEL_REPO``
    Triton model repository, if it is mounted into the trainer container. Used
    only to read the incumbent's ``labels.txt`` so per-class rows carry names
    instead of bare ids. Default ``/models``; a missing dir is not an error.
``OP_TRAIN_COMPARE_MAX_IMAGES``
    Cap on test images swept. Default 200.
``OP_TRAIN_COMPARE_INPUT_SIZE``
    Square letterbox size fed to the incumbent. Default 640.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from src.clients.model_server import ModelServer, engine_url_for, server_for


if TYPE_CHECKING:
    import numpy as np


log = logging.getLogger('incumbent_compare')


def _env_models() -> tuple[str, ...]:
    raw = os.environ.get('OP_TRAIN_INCUMBENT_MODELS', '')
    return tuple(tok.strip() for tok in raw.split(',') if tok.strip())


TRITON_HTTP_URL = os.environ.get('OP_TRITON_HTTP_URL', 'http://triton-server:8000')
TRITON_MODEL_REPO = Path(os.environ.get('OP_TRITON_MODEL_REPO', '/models'))
COMPARE_MAX_IMAGES = int(os.environ.get('OP_TRAIN_COMPARE_MAX_IMAGES', '200'))
COMPARE_INPUT_SIZE = int(os.environ.get('OP_TRAIN_COMPARE_INPUT_SIZE', '640'))

# Detection filtering for the lightweight evaluator.
IOU_MATCH_THRESHOLD = 0.5
SCORE_THRESHOLD = 0.25

_LETTERBOX_FILL = 114


#: Seconds a readiness or metadata read and one inference may take over gRPC.
READY_TIMEOUT_S = 10.0
INFER_TIMEOUT_S = 30.0


class IncumbentInferenceError(RuntimeError):
    """The incumbent could not be scored; the comparison must fail, not read as "no detections"."""


def _require_feedable(model: str, datatype: str | None) -> None:
    if datatype not in ('FP32', 'UINT8'):
        raise IncumbentInferenceError(
            f'{model} takes {datatype} images; only FP32 and UINT8 can be fed'
        )


def incumbent_input_datatype(triton_model: str, http_url: str = TRITON_HTTP_URL) -> str:
    """Datatype of the incumbent's ``images`` input from Triton's model metadata.

    KServe v2 ``GET /v2/models/{name}`` lists each input's ``datatype``
    (KServe v2 inference protocol, "Model Metadata", as served by Triton). The in-graph-normalised
    engines this repo builds take ``UINT8`` pixels; an older engine takes ``FP32`` 0..1.
    """
    import requests

    try:
        resp = requests.get(f'{http_url}/v2/models/{triton_model}', timeout=10)
        resp.raise_for_status()
        inputs = {t['name']: t['datatype'] for t in resp.json()['inputs']}
        datatype = inputs['images']
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        raise IncumbentInferenceError(
            f'cannot read the input metadata of {triton_model}: {exc}'
        ) from exc
    _require_feedable(triton_model, datatype)
    return str(datatype)


# ---------------------------------------------------------------------------
# Candidate-side metric extraction (Ultralytics artifacts)
# ---------------------------------------------------------------------------


def read_results_csv_last_row(results_csv: Path) -> dict[str, str] | None:
    """Return the final row of Ultralytics' ``results.csv`` keyed by header.

    ``None`` if the file is missing or unparseable. Ultralytics names the
    columns slightly differently across versions (``metrics/mAP50(B)`` vs
    ``metrics/mAP_0.5``); callers should accept both spellings.
    """
    if not results_csv.is_file():
        return None
    try:
        lines = [ln for ln in results_csv.read_text(encoding='utf-8').splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        header = [h.strip() for h in lines[0].split(',')]
        last = [v.strip() for v in lines[-1].split(',')]
    except OSError as exc:
        log.warning('eval: failed to parse results.csv: %s', exc)
        return None
    return dict(zip(header, last, strict=False))


def extract_top_level_metrics(row: dict[str, str]) -> dict[str, float]:
    """Pull mAP50 / mAP50-95 out of a ``results.csv`` row.

    Accepts either the new ``metrics/mAP50(B)`` or the legacy
    ``metrics/mAP_0.5`` spelling.
    """
    out: dict[str, float] = {}
    map50 = row.get('metrics/mAP50(B)') or row.get('metrics/mAP_0.5')
    map5095 = row.get('metrics/mAP50-95(B)') or row.get('metrics/mAP_0.5:0.95')
    if map50 is not None:
        with contextlib.suppress(ValueError):
            out['map50'] = float(map50)
    if map5095 is not None:
        with contextlib.suppress(ValueError):
            out['map50_95'] = float(map5095)
    return out


def extract_test_summary(val_results: Any) -> dict[str, float]:
    """Pull overall mAP50 / mAP50-95 / precision / recall off a fresh ``val()`` pass.

    Unlike :func:`extract_top_level_metrics` (which reads ``results.csv``'s
    last row -- the training-time *validation* split), this reads Ultralytics'
    ``DetMetrics.box`` properties directly off the object returned by
    ``model.val(..., split='test')`` -- ``map50``, ``map`` (mAP50-95), ``mp``
    (mean precision), ``mr`` (mean recall). Returns ``{}`` if ``val_results``
    has no usable ``box`` (older Ultralytics or a failed pass) so callers can
    fall back to the training-time validation numbers instead.
    """
    box = getattr(val_results, 'box', None)
    if box is None:
        return {}
    out: dict[str, float] = {}
    for key, attr in (
        ('map50', 'map50'),
        ('map50_95', 'map'),
        ('precision', 'mp'),
        ('recall', 'mr'),
    ):
        value = getattr(box, attr, None)
        if value is None:
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def per_class_from_val_results(val_results: Any) -> list[dict[str, Any]]:
    """Convert Ultralytics' ``DetMetrics`` object into our per-class shape.

    Ultralytics exposes per-class P/R/F1/AP50 via ``box.p``, ``box.r``,
    ``box.f1``, ``box.ap50`` indexed by ``ap_class_index``. ``names`` maps class
    id to display name; ``nt_per_class`` is the per-class support (number of
    ground-truth instances on the eval split).

    Returns ``[]`` if the validator object lacks the expected attributes (older
    Ultralytics) so callers can fall through gracefully.
    """
    out: list[dict[str, Any]] = []
    box = getattr(val_results, 'box', None)
    if box is None:
        return out
    try:
        ap_class_index = list(getattr(box, 'ap_class_index', []))
        precision = list(getattr(box, 'p', []))
        recall = list(getattr(box, 'r', []))
        f1 = list(getattr(box, 'f1', []))
        ap50 = list(getattr(box, 'ap50', []))
        names = getattr(val_results, 'names', {}) or {}
        nt_per_class = getattr(val_results, 'nt_per_class', None)
    except (AttributeError, TypeError) as exc:
        log.warning('eval: per-class extraction failed: %s', exc)
        return out

    for i, cls_id in enumerate(ap_class_index):
        try:
            cid = int(cls_id)
        except (TypeError, ValueError):
            continue
        support = 0
        if nt_per_class is not None:
            try:
                support = int(nt_per_class[cid])
            except (IndexError, TypeError, ValueError):
                support = 0
        out.append(
            {
                'class_id': cid,
                'name': str(names.get(cid, str(cid))),
                'precision': float(precision[i]) if i < len(precision) else 0.0,
                'recall': float(recall[i]) if i < len(recall) else 0.0,
                'f1': float(f1[i]) if i < len(f1) else 0.0,
                'ap50': float(ap50[i]) if i < len(ap50) else 0.0,
                'support': support,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Incumbent-side: Triton probe + inference + lightweight scoring
# ---------------------------------------------------------------------------


def _engine_ready(model: str) -> bool:
    """Whether the frame engine serves ``model`` now; an engine that cannot be asked is "not ready"."""
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException

    url = engine_url_for(model)
    try:
        return bool(
            grpcclient.InferenceServerClient(url=url).is_model_ready(
                model, client_timeout=READY_TIMEOUT_S
            )
        )
    except (InferenceServerException, OSError) as exc:
        log.warning('compare: frame engine readiness probe of %s failed: %s', model, exc)
        return False


def _triton_ready_names(http_url: str) -> set[str] | None:
    """The models Triton lists READY; ``None`` when it cannot be asked."""
    try:
        import requests
    except ImportError:  # pragma: no cover - requests is in the trainer image
        return None
    try:
        resp = requests.post(f'{http_url}/v2/repository/index', timeout=5)
        resp.raise_for_status()
        return {entry.get('name') for entry in resp.json() if entry.get('state') == 'READY'}
    except (requests.RequestException, ValueError) as exc:  # a failed probe means "no incumbent"
        log.warning('compare: triton repository probe failed: %s', exc)
        return None


def resolve_incumbent_model_name(http_url: str = TRITON_HTTP_URL) -> str | None:
    """Return the first configured incumbent that its server reports as READY.

    A model is asked of the server that holds it: the frame engine for a native family
    (:func:`src.clients.model_server.server_for`), Triton otherwise. ``None`` when no incumbent is
    configured, a server cannot be asked, or none of the candidates is loaded.
    """
    candidates = _env_models()
    if not candidates:
        log.info('compare: no OP_TRAIN_INCUMBENT_MODELS configured; skipping comparison')
        return None
    on_triton = [c for c in candidates if server_for(c) is ModelServer.TRITON]
    triton_ready = _triton_ready_names(http_url) if on_triton else set()
    for cand in candidates:
        if server_for(cand) is ModelServer.ENGINE:
            if _engine_ready(cand):
                return cand
        elif triton_ready is not None and cand in triton_ready:
            return cand
    log.info('compare: no incumbent model is READY (tried %s)', list(candidates))
    return None


def fetch_incumbent_class_names(
    triton_model: str,
    model_repo: Path = TRITON_MODEL_REPO,
) -> dict[int, str]:
    """Read the incumbent's ``labels.txt`` from the Triton model repository.

    Triton's HTTP API does not serve ``labels.txt``, so this only works when the
    model repo is mounted into the trainer container (``OP_TRITON_MODEL_REPO``).
    Returns ``{}`` when it isn't -- per-class rows then carry numeric ids, which
    is a cosmetic degradation, not an error.
    """
    labels_path = model_repo / triton_model / 'labels.txt'
    if not labels_path.is_file():
        return {}
    try:
        lines = labels_path.read_text(encoding='utf-8').splitlines()
    except OSError as exc:
        log.warning('compare: labels.txt read failed for %s: %s', triton_model, exc)
        return {}
    return {i: line.strip() for i, line in enumerate(lines) if line.strip()}


def list_test_images(data_yaml_path: Path) -> tuple[list[Path], list[Path]]:
    """Return ``(image_paths, label_paths)`` from the test split of a data.yaml.

    Falls back to ``val`` if ``test`` is missing -- Ultralytics does the same
    redirection internally during ``val()``.
    """
    try:
        import yaml
    except ImportError:
        return [], []
    if not data_yaml_path.is_file():
        return [], []
    try:
        with data_yaml_path.open('r', encoding='utf-8') as fh:
            doc = yaml.safe_load(fh) or {}
    except (OSError, ValueError) as exc:
        log.warning('compare: data.yaml read failed: %s', exc)
        return [], []
    images_dir_raw = doc.get('test') or doc.get('val')
    if not images_dir_raw:
        return [], []
    images_dir = Path(images_dir_raw)
    if not images_dir.is_dir():
        return [], []
    image_paths: list[Path] = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG'):
        image_paths.extend(sorted(images_dir.glob(ext)))
    # Ultralytics convention: parallel labels/{split}/<stem>.txt next to
    # images/{split}/<stem>.<ext>.
    label_paths = [
        Path(str(img).replace('/images/', '/labels/', 1)).with_suffix('.txt') for img in image_paths
    ]
    return image_paths, label_paths


Detection = tuple[float, float, float, float, float, int]


class _Incumbent(Protocol):
    """One incumbent over one transport: the pixel type it takes and one inference."""

    datatype: str

    def infer(self, chw: np.ndarray) -> np.ndarray:
        """The fused ``output0`` rows of one image, ``[rows, 6]``."""
        ...


class _HttpIncumbent:
    """Triton's HTTP v2 ``infer`` with a JSON envelope, so the trainer image needs no gRPC client for it."""

    def __init__(self, model: str, http_url: str) -> None:
        self.model = model
        self.url = f'{http_url}/v2/models/{model}/infer'
        self.datatype = incumbent_input_datatype(model, http_url)

    def infer(self, chw: np.ndarray) -> np.ndarray:
        import numpy as np
        import requests

        payload = {
            'inputs': [
                {
                    'name': 'images',
                    'shape': list(chw.shape),
                    'datatype': self.datatype,
                    'data': chw.flatten().tolist(),
                }
            ],
            'outputs': [{'name': 'output0'}],
        }
        resp = requests.post(self.url, json=payload, timeout=INFER_TIMEOUT_S)
        resp.raise_for_status()
        outputs_by_name = {o['name']: o for o in resp.json().get('outputs', [])}
        if 'output0' not in outputs_by_name:
            raise IncumbentInferenceError(f'{self.model} returned no output0 tensor')
        return np.asarray(outputs_by_name['output0']['data'], dtype=np.float64).reshape(-1, 6)


class _EngineIncumbent:
    """The frame engine's tensor ``ModelInfer`` (KServe v2 gRPC): the engine has no HTTP front."""

    def __init__(self, model: str) -> None:
        import tritonclient.grpc as grpcclient
        from tritonclient.utils import InferenceServerException

        self.model = model
        self._grpc = grpcclient
        self._client = grpcclient.InferenceServerClient(url=engine_url_for(model))
        try:
            metadata = self._client.get_model_metadata(model, client_timeout=READY_TIMEOUT_S)
        except InferenceServerException as exc:
            raise IncumbentInferenceError(
                f'cannot read the input metadata of {model}: {exc}'
            ) from exc
        datatype = {t.name: t.datatype for t in metadata.inputs}.get('images')
        _require_feedable(model, datatype)
        self.datatype = str(datatype)

    def infer(self, chw: np.ndarray) -> np.ndarray:
        import numpy as np
        from tritonclient.utils import InferenceServerException

        tensor = self._grpc.InferInput('images', list(chw.shape), self.datatype)
        tensor.set_data_from_numpy(chw)
        try:
            result = self._client.infer(
                self.model,
                [tensor],
                outputs=[self._grpc.InferRequestedOutput('output0')],
                client_timeout=INFER_TIMEOUT_S,
            )
        except InferenceServerException as exc:
            raise IncumbentInferenceError(f'{self.model} infer failed: {exc}') from exc
        output = result.as_numpy('output0')
        if output is None:
            raise IncumbentInferenceError(f'{self.model} returned no output0 tensor')
        return np.asarray(output, dtype=np.float64).reshape(-1, 6)


def _open_incumbent(model: str, http_url: str) -> _Incumbent:
    """The transport of the server that holds ``model``."""
    if server_for(model) is ModelServer.ENGINE:
        return _EngineIncumbent(model)
    return _HttpIncumbent(model, http_url)


def run_incumbent_inference(
    image_paths: list[Path],
    triton_model: str,
    http_url: str = TRITON_HTTP_URL,
    max_images: int = COMPARE_MAX_IMAGES,
) -> list[list[Detection]]:
    """Run the incumbent over a sample of the test images.

    Returns per-image detections as ``[(x1, y1, x2, y2, score, class_id), ...]``
    in the *original* image's pixel space. The call goes to the server that holds the model (the
    frame engine over gRPC for a native family, Triton over its HTTP v2 ``infer`` otherwise), and
    sends the pixels in the datatype the incumbent's metadata declares. Any inference error raises
    :class:`IncumbentInferenceError`. Reads the fused ``output0`` tensor (``[1, 300, 6]`` rows
    ``x1, y1, x2, y2, score, class`` in letterbox pixels, zero-padded) this repo's
    promote path emits.
    """
    try:
        import cv2
        import numpy as np
        import requests
    except ImportError as exc:
        raise IncumbentInferenceError(f'missing deps for incumbent inference: {exc}') from exc

    incumbent = _open_incumbent(triton_model, http_url)
    out: list[list[Detection]] = []
    sample = image_paths[:max_images]

    for img_path in sample:
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                out.append([])
                continue
            orig_h, orig_w = img.shape[:2]
            scale = min(COMPARE_INPUT_SIZE / orig_h, COMPARE_INPUT_SIZE / orig_w, 1.0)
            new_w, new_h = round(orig_w * scale), round(orig_h * scale)
            resized = cv2.resize(img, (new_w, new_h))
            canvas = np.full(
                (COMPARE_INPUT_SIZE, COMPARE_INPUT_SIZE, 3), _LETTERBOX_FILL, dtype=np.uint8
            )
            pad_w = (COMPARE_INPUT_SIZE - new_w) // 2
            pad_h = (COMPARE_INPUT_SIZE - new_h) // 2
            canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            if incumbent.datatype == 'UINT8':
                chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
            else:
                chw = np.ascontiguousarray(
                    np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
                )
            rows = incumbent.infer(chw)
            dets: list[Detection] = [
                (
                    (row[0] - pad_w) / scale,
                    (row[1] - pad_h) / scale,
                    (row[2] - pad_w) / scale,
                    (row[3] - pad_h) / scale,
                    float(row[4]),
                    int(row[5]),
                )
                for row in rows
                if row[4] > 0.0
            ]
            out.append(dets)
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise IncumbentInferenceError(f'incumbent infer failed for {img_path}: {exc}') from exc
    return out


def read_yolo_labels(
    label_path: Path, img_w: int, img_h: int
) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO label file into ``[(class_id, x1, y1, x2, y2), ...]``.

    Coordinates are pixel-space. Returns ``[]`` if the file is missing or empty
    (a background image with no boxes).
    """
    if not label_path.is_file():
        return []
    out: list[tuple[int, float, float, float, float]] = []
    try:
        lines = label_path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return []
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except (ValueError, IndexError):
            continue
        out.append(
            (
                cls,
                (cx - w / 2) * img_w,
                (cy - h / 2) * img_h,
                (cx + w / 2) * img_w,
                (cy + h / 2) * img_h,
            )
        )
    return out


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Standard IoU between two ``(x1, y1, x2, y2)`` boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def per_class_from_predictions(
    image_paths: list[Path],
    label_paths: list[Path],
    predictions: list[list[Detection]],
    class_names: dict[int, str],
    iou_thresh: float = IOU_MATCH_THRESHOLD,
    score_thresh: float = SCORE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Compute per-class P/R/F1/support from raw predictions + ground truth.

    This is a lightweight evaluator -- it does NOT match Ultralytics' COCO-AP
    implementation byte-for-byte (no 101-point interpolation; thresholded P/R
    instead of curve area). It is good enough to surface a regression flag in
    the side-by-side panel. ``ap50`` is reported as the F1 stand-in so the
    delta table stays computable against the candidate's real AP50 column.
    """
    try:
        import cv2
    except ImportError:
        return []
    per_class: dict[int, dict[str, int]] = {}

    for img_path, lbl_path, dets in zip(image_paths, label_paths, predictions, strict=False):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = read_yolo_labels(lbl_path, w, h)

        gt_by_class: dict[int, list[tuple[float, float, float, float]]] = {}
        for cls, x1, y1, x2, y2 in gts:
            gt_by_class.setdefault(cls, []).append((x1, y1, x2, y2))
            per_class.setdefault(cls, {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0})
            per_class[cls]['support'] += 1

        pred_by_class: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = {}
        for x1, y1, x2, y2, score, cls in dets:
            if score < score_thresh:
                continue
            pred_by_class.setdefault(cls, []).append((score, (x1, y1, x2, y2)))
            per_class.setdefault(cls, {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0})

        # Per-image, per-class greedy matching (mirrors Ultralytics' val).
        for cls in set(gt_by_class) | set(pred_by_class):
            gts_c = gt_by_class.get(cls, [])
            preds_c = sorted(pred_by_class.get(cls, []), key=lambda t: -t[0])
            matched_gt: set[int] = set()
            for _, pbox in preds_c:
                best_iou = 0.0
                best_gt = -1
                for gi, gbox in enumerate(gts_c):
                    if gi in matched_gt:
                        continue
                    iou = box_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt = gi
                if best_iou >= iou_thresh and best_gt >= 0:
                    matched_gt.add(best_gt)
                    per_class[cls]['tp'] += 1
                else:
                    per_class[cls]['fp'] += 1
            per_class[cls]['fn'] += len(gts_c) - len(matched_gt)

    out: list[dict[str, Any]] = []
    for cls, counts in per_class.items():
        tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append(
            {
                'class_id': cls,
                'name': class_names.get(cls, str(cls)),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                # No AP50 is available from threshold counts; F1 stands in so
                # the deltas remain computable.
                'ap50': float(f1),
                'support': int(counts['support']),
            }
        )
    return sorted(out, key=lambda r: r['class_id'])


def per_class_delta(
    candidate: list[dict[str, Any]],
    incumbent: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute ``candidate - incumbent`` deltas keyed by class name.

    Classes present on only one side report a ``status`` marker instead of a
    delta (``1.0`` = new in candidate, ``-1.0`` = dropped) so the frontend can
    surface them as new / removed capabilities.
    """
    by_name_inc = {row['name']: row for row in incumbent}
    by_name_cand = {row['name']: row for row in candidate}
    deltas: dict[str, dict[str, float]] = {}
    metric_keys = ('precision', 'recall', 'f1', 'ap50')
    for name in set(by_name_cand) | set(by_name_inc):
        c = by_name_cand.get(name)
        i = by_name_inc.get(name)
        if c is None:
            deltas[name] = {'status': -1.0}  # removed
            continue
        if i is None:
            deltas[name] = {'status': 1.0}  # new in candidate
            continue
        deltas[name] = {k: float(c.get(k, 0.0)) - float(i.get(k, 0.0)) for k in metric_keys}
    return deltas


def build_compare_block(
    *,
    save_dir: Path,
    candidate_per_class: list[dict[str, Any]],
    candidate_summary: dict[str, float],
    data_yaml_path: Path,
) -> dict[str, Any] | None:
    """Evaluate the incumbent on the candidate's test split; return the block.

    Returns ``None`` (leaving ``status.compare`` null) when no incumbent is
    configured/reachable or the test split is empty. Mirrors the result onto
    ``save_dir/compare.json`` for offline post-mortems.
    """
    incumbent_name = resolve_incumbent_model_name()
    if not incumbent_name:
        return None
    image_paths, label_paths = list_test_images(data_yaml_path)
    if not image_paths:
        log.warning('compare: empty test set; leaving compare=None')
        return None

    log.info(
        'compare: evaluating incumbent=%s on %d test image(s)', incumbent_name, len(image_paths)
    )
    incumbent_names = fetch_incumbent_class_names(incumbent_name)
    predictions = run_incumbent_inference(image_paths=image_paths, triton_model=incumbent_name)
    incumbent_per_class = per_class_from_predictions(
        image_paths=image_paths,
        label_paths=label_paths,
        predictions=predictions,
        class_names=incumbent_names,
    )

    def _avg(key: str) -> float:
        if not incumbent_per_class:
            return 0.0
        result: float = sum(r[key] for r in incumbent_per_class) / len(incumbent_per_class)
        return result

    inc_avg_ap50 = _avg('ap50')
    inc_summary = {
        'precision': _avg('precision'),
        'recall': _avg('recall'),
        'f1': _avg('f1'),
        'ap50': inc_avg_ap50,
    }
    delta_per_metric: dict[str, float] = {}
    if candidate_summary.get('map50') is not None:
        delta_per_metric['map50'] = float(candidate_summary['map50']) - inc_avg_ap50

    compare_block: dict[str, Any] = {
        'incumbent_name': incumbent_name,
        'test_images_evaluated': len(image_paths),
        'incumbent': {'summary': inc_summary, 'per_class': incumbent_per_class},
        'candidate': {
            'summary': {
                'map50': candidate_summary.get('map50'),
                'map50_95': candidate_summary.get('map50_95'),
            },
            'per_class': candidate_per_class,
        },
        'delta_per_metric': delta_per_metric,
        'delta_per_class': per_class_delta(candidate_per_class, incumbent_per_class),
    }
    try:
        (save_dir / 'compare.json').write_text(
            json.dumps(compare_block, indent=2, default=str), encoding='utf-8'
        )
    except OSError as exc:
        log.warning('compare: failed to write compare.json: %s', exc)
    return compare_block
