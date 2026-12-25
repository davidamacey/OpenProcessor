"""Probe inference (active-learning wave).

The "probe" is a small/fast model (typically a `profile='probe'`
quick-smoke training run — see :mod:`src.services.training.profiles`)
exported ONNX-without-NMS-baked-in. We run it across every non-holdout
item and write one ``probe_predictions`` row per item, under the run's analyser
(``kind='probe'``, the run's version):

- ``class_name`` — top-1 class name predicted on the crop; ``None`` when the item carries a class
  the probe cannot predict (a probe trained on a class subset has no opinion on it, so it cannot
  disagree with it).
- ``class_id_hint`` — that name's class-registry id (``None`` when the
  registry has no active class of that name).
- ``confidence`` — top-1 posterior probability, ``p(ŷ)``.
- ``entropy`` — real Shannon entropy of the class posterior.
- ``margin`` — ``p(top1) - p(top2)`` (feeds the ``mistakenness`` score).

A person's "keep my label" is a claim and is never cleared by a run: it lapses by itself when the
new row names another class (``review_tabs``).

**Class-posterior fix:** naively calling a high-level ``model.predict()``
runs NMS (``ultralytics.utils.nms.non_max_suppression``) before this module
ever sees a result — NMS collapses the raw ``(4+nc, num_anchors)``
per-anchor tensor to top-1 via ``conf, j = cls.max(1, keepdim=True)`` BEFORE
returning. Entropy computed downstream of that call is therefore entropy
over per-*detection* box confidences (already-collapsed top-1 scores across
different boxes), not a real class posterior ``p(y|x)``.

The fix (:func:`_build_raw_predictor` / :func:`_summarize_prediction_raw`)
builds a ``DetectionPredictor`` the same way ``Model.predict()`` does
internally (same preprocessing, same ``AutoBackend``) but replaces its
``postprocess`` with one that returns the RAW pre-NMS per-anchor tensor
instead of running NMS. We then apply the exact same box-selection
criterion ultralytics' own NMS uses (``cls.max(1)`` — best class per
anchor, then the globally highest-confidence anchor) to pick one box per
crop, and normalize its full ``nc``-length class-score row into a
posterior. The YOLO head already applies a per-class **sigmoid** (each
class an independent Bernoulli), so the row is divided by its sum; that
keeps the top-1 class and the scores' relative strength. A softmax over
values already in [0, 1] would flatten every row toward uniform (a 0.9 vs
0.05 row would read as ~0.37 confidence). This is a documented
approximation, not a hidden one.

This module is intentionally importable in tests **without** ultralytics or
onnxruntime installed — those heavy imports happen inside
:py:func:`_build_yolo11_predictor` / :py:func:`_build_yolov5_objectness_predictor`, invoked
lazily from :py:func:`run_probe_inference` only when the function is
actually called.

**Second architecture family (``architecture='yolov5_objectness'``):** some deployments
already have an alternate (non-ultralytics) detector checkpoint deployed
in production (e.g. a YOLOv5-fork export) and would rather reuse it as the
probe than train a fresh ultralytics checkpoint. That family's raw export
shape is ``(num_anchors, 4 + 1 + nc)`` — cx,cy,w,h, a separate
**objectness** channel, then nc already-sigmoid'ed per-class scores —
versus YOLO11's ``(4 + nc, num_anchors)`` with no objectness channel. This
module therefore loads that family directly via onnxruntime (CPU only) and
applies the fork's own box-selection criterion (``x[:, 5:] *= x[:, 4:5]``
then best-class-only ``.max(1)``) to pick one anchor per crop, then
sum-normalizes that anchor's per-class row into a posterior — the same
convention ``_summarize_prediction_raw`` uses above.
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from src.clients import photo_path_keys
from src.clients.storage.roots import RootNotConfiguredError
from src.core.logging import get_logger
from src.db.repos import analysers, results, score_reads
from src.services.curation.derived_files import (
    CropCut,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_keys,
    derived_bytes,
)
from src.services.curation.probe_models import ProbePredictor, _build_predictor
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.session import OpenSession


logger = get_logger(__name__)


# =============================================================================
# Probe inference
# =============================================================================


async def _registry_labels() -> tuple[dict[str, int], dict[int, frozenset[str]]]:
    """``(a probe's label -> the id of the class it means, class id -> every key the class has or
    had)`` from the bound project's registry (an unreadable registry raises, so a probe never runs
    with no class names). A label is an active class's name, or a name a rename took from one that
    no class holds now: a probe trained before the rename still answers it."""
    from src.services.classes.registry import get_class_registry

    reg = await get_class_registry().snapshot()
    from src.services.curation.ingest_policy import registry_name_index
    from src.services.curation.region_class import item_classes

    index = registry_name_index(reg)
    class_ids = {
        spelled: index[key][0]
        for c in reg.classes
        for spelled in c.former_names
        if (key := normalize_class_name(spelled)) in index
    }
    class_ids.update({c.class_name: c.class_id for c in item_classes(reg.classes)})
    class_keys = {
        c.class_id: frozenset(map(normalize_class_name, (c.class_name, *c.former_names)))
        for c in reg.classes
    }
    return class_ids, class_keys


@dataclass(frozen=True)
class _Candidate:
    """One item the probe scores: its photo (opened by the photo's key), its box and its class."""

    item_key: int
    crop_id: str
    image_id: str
    image_path: str
    storage_key: str
    bbox: tuple[float, float, float, float]
    class_name: str | None
    class_id: int | None = None


_Prediction = tuple[str, float, float, float]
#: Why a photo's crops cannot be made: the file is gone or unreadable, or a box the key rule
#: refuses. A busy engine is not in the list: it stops the run (a retry resumes it).
_UNREADABLE = (FileNotFoundError, DerivedRenderError, ValueError, OSError)


def _predict_crops(
    group: Sequence[_Candidate], keys: Sequence[str], predict_fn: ProbePredictor
) -> dict[int, _Prediction]:
    """Run the probe on each derived crop (blocking: decode and inference). The probe model runs
    in this process, so it needs decoded pixels of the crop the engine already cut; no original is
    opened. A crop that cannot be decoded, or that the probe makes no prediction for, is left out."""
    found: dict[int, _Prediction] = {}
    for item, key in zip(group, keys, strict=True):
        try:
            with Image.open(io.BytesIO(derived_bytes(key))) as raw:
                crop = raw.convert('RGB')
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            logger.warning('probe_crop_failed', crop_id=item.crop_id, err=repr(exc))
            continue
        pred_cls, pred_conf, entropy, margin = predict_fn(crop)
        if pred_cls is not None:
            found[item.item_key] = (pred_cls, pred_conf, entropy, margin)
    return found


async def _predict_photo(
    group: Sequence[_Candidate], predict_fn: ProbePredictor
) -> dict[int, _Prediction]:
    """The probe's answer for each item of one photo: one ``crop_store_keys`` call cuts the boxes
    at the probe's input size (the bytes of the cut, never the original). A photo that cannot be
    read gives no predictions; ``DerivedBusyError`` stops the run.

    The probe bypasses NMS so it sees a real per-class posterior (see the module docstring and
    ``_build_predictor``)."""
    size = int(getattr(predict_fn, 'input_size', 0))
    first = group[0]
    photo = DerivedPhoto(first.image_id, first.image_path, storage_key=first.storage_key)
    try:
        keys = await crop_store_keys(photo, [CropCut(item.bbox, max_side=size) for item in group])
    except _UNREADABLE as exc:
        logger.warning('probe_photo_unreadable', image_id=photo.image_id, err=repr(exc))
        return {}
    return await asyncio.to_thread(_predict_crops, group, keys, predict_fn)


def _candidate(row: score_reads.ProbeCandidate) -> _Candidate | None:
    """The item a record row describes, ``None`` when its photo file cannot be opened."""
    path = _resolve_image(row.storage_key)
    if path is None:
        return None
    return _Candidate(
        row.item_key,
        row.crop_id,
        row.image_id,
        path,
        row.storage_key,
        row.bbox,
        row.class_name,
        row.class_id,
    )


def _by_photo(rows: Sequence[score_reads.ProbeCandidate]) -> dict[str, list[_Candidate]]:
    photos: dict[str, list[_Candidate]] = {}
    for row in rows:
        if (item := _candidate(row)) is not None:
            photos.setdefault(item.image_id, []).append(item)
    return photos


async def probe_analyser(session: AsyncSession, *, version: str, architecture: str) -> int:
    """The analyser of one probe run: its version tag and architecture name it."""
    return await analysers.get_or_create_analyser(
        session, kind='probe', name='probe', version=version, params={'architecture': architecture}
    )


def _row(
    item: _Candidate,
    prediction: _Prediction,
    *,
    analyser: int,
    class_ids: dict[str, int],
    class_keys: dict[int, frozenset[str]],
    probe_classes: set[str] | None,
    scored_at: datetime,
) -> dict[str, Any]:
    pred_cls, pred_conf, entropy, margin = prediction
    # A probe trained on a class subset has no opinion on another class: an item carrying one gets
    # no class, so it cannot be listed as a disagreement (the entropy and margin stay).
    # The class is in the probe's subset under its current name or a former one.
    keys = None if item.class_id is None else class_keys.get(item.class_id)
    out_of_scope = (
        item.class_name is not None
        and probe_classes is not None
        and probe_classes.isdisjoint(keys or {normalize_class_name(item.class_name)})
    )
    return {
        'item_key': item.item_key,
        'analyser_id': analyser,
        'class_name': None if out_of_scope else pred_cls,
        'class_id_hint': class_ids.get(pred_cls),
        'confidence': pred_conf,
        'entropy': entropy,
        'margin': margin,
        'scored_at': scored_at,
    }


async def run_probe_inference(
    model_path: Path,
    open_session: OpenSession,
    project_id: uuid.UUID,
    *,
    max_crops: int | None = None,
    model_version: str | None = None,
    architecture: str = 'yolo26',
    page_size: int = 1000,
    resume: bool = False,
    class_ids: dict[str, int] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> int:
    """Run the probe checkpoint over every non-holdout item and record its answer in
    ``probe_predictions``.

    Args:
        model_path: Path to the probe checkpoint. For ``architecture='yolo26'``
            (default; the only trained family, see G-22) or the older
            ``'yolo11'``, an ultralytics-loadable ONNX. For
            ``architecture='yolov5_objectness'`` an already-deployed
            second-family ONNX (reused rather than training a fresh probe).
        open_session: Opens one session inside the project's scope; a session is held only for a
            read or a write, never across inference.
        project_id: The project whose items are scored.
        max_crops: Optional cap (useful in tests + smoke runs).
        model_version: Provenance tag, the analyser's version. Defaults to ``model_path.name``.
        architecture: ``'yolo26'`` (default), ``'yolo11'``, or
            ``'yolov5_objectness'``.
        page_size: Items per page, keyed on ``item_key``. A page is fully inferred and written
            before the next is read.
        resume: Skip items this run's analyser already answered, so an interrupted pass picks up
            where it stopped instead of re-scoring everything.
        class_ids: the probe's label -> registry id, for ``class_id_hint``.
            Defaults to the names the active classes hold or held.
        should_cancel: Optional cheap callable checked once per page (after that page's write).
            :mod:`src.services.curation.probe_job` passes the job's cancel flag here.

    Returns:
        Number of items scored.
    """
    class_keys: dict[int, frozenset[str]] = {}
    if class_ids is None:
        class_ids, class_keys = await _registry_labels()

    logger.info('probe_init', model=str(model_path), architecture=architecture)
    predict_fn, default_version = _build_predictor(model_path, architecture)
    version_tag = model_version or default_version
    names = getattr(predict_fn, 'class_names', None)
    probe_classes = None if names is None else {normalize_class_name(n) for n in names}

    async with open_session() as session:
        analyser = await probe_analyser(session, version=version_tag, architecture=architecture)
    processed = 0
    after = 0
    while True:
        async with open_session() as session:
            page = await score_reads.probe_candidates(
                session,
                project_id,
                after=after,
                limit=page_size,
                skip_analyser=analyser if resume else None,
            )
        if not page:
            break
        after = page[-1].item_key
        if max_crops is not None:
            page = page[: max(0, max_crops - processed)]
        by_photo = await asyncio.to_thread(_by_photo, page)
        scored_at = datetime.now(UTC)
        rows: list[dict[str, Any]] = []
        for group in by_photo.values():
            predictions = await _predict_photo(group, predict_fn)
            rows.extend(
                _row(
                    item,
                    predictions[item.item_key],
                    analyser=analyser,
                    class_ids=class_ids,
                    class_keys=class_keys,
                    probe_classes=probe_classes,
                    scored_at=scored_at,
                )
                for item in group
                if item.item_key in predictions
            )
        if rows:
            async with open_session() as session:
                await results.upsert_results(
                    session, project_id, [results.ResultWrite('probe_predictions', rows)]
                )
        processed += len(rows)
        if max_crops is not None and processed >= max_crops:
            break
        if should_cancel is not None and should_cancel():
            logger.info('probe_cancelled', processed=processed)
            return processed
    logger.info('probe_done', processed=processed)
    return processed


async def count_probe_candidates(
    open_session: OpenSession,
    project_id: uuid.UUID,
    *,
    architecture: str = 'yolo26',
    skip_version: str | None = None,
) -> int:
    """How many items :func:`run_probe_inference` would visit (no model load)."""
    async with open_session() as session:
        skip = (
            None
            if skip_version is None
            else await probe_analyser(session, version=skip_version, architecture=architecture)
        )
        return await score_reads.count_probe_candidates(session, project_id, skip_analyser=skip)


def _resolve_image(storage_key: str) -> str | None:
    """The name of the photo of a storage key (:func:`~src.clients.photo_path_keys.kept_location`): its
    file, or the key of an object of a bucket store, which the engine reads by the key and reports
    missing when it is gone; ``None`` (never raises) for a key that names no configured root or no
    file."""
    try:
        name = photo_path_keys.kept_location(storage_key)
    except (photo_path_keys.UnservablePathError, RootNotConfiguredError):
        return None
    if photo_path_keys.in_bucket(storage_key):
        return name
    return name if Path(name).is_file() else None


__all__ = [
    'count_probe_candidates',
    'probe_analyser',
    'run_probe_inference',
]
