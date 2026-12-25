"""The objects of a group of photos as the record takes them: the analysers their box origins name,
their ``detections`` rows and their class opinions: an open-vocabulary target's, the detector's own and the
classifier's (15a section 2.3).

Split from :mod:`~src.services.curation.ingest_index`, which stores the group; this module only
turns :class:`~src.services.curation.ingest_index.PreparedImage` objects into rows.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos.analysers import get_or_create_analyser
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.services.curation.ingest_classify_items import (
    classifier_opinion,
    stage_off_origin as classify_stage_off_origin,
)
from src.services.curation.ingest_detector_items import detector_identity
from src.services.curation.ingest_pose_items import stage_off_origin
from src.services.detection.crop_quality import blur_ratio
from src.services.record.attach import FoundObject


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_index import PreparedImage
    from src.services.curation.item_doc import DetectedItem


@dataclass(frozen=True)
class OpenVocabOrigin:
    """The open-vocabulary run that found an image's objects. Its analyser is a row of kind
    ``open_vocab`` whose name and version are the set and its revision (15a section 2.3), with
    ``params`` (the segmenter and the set's body) as its configuration. The run's objects name
    ``(set, revision)`` as their box origin; the prompt (``source_prompt``) and the mask outline
    (``mask_polygon``, points) of each ride in its ``extra_fields``."""

    set_name: str
    revision: str
    params: Mapping[str, Any]

    @property
    def pair(self) -> tuple[str, str]:
        return (self.set_name, self.revision)


@dataclass(frozen=True)
class VideoStillOrigin:
    """The finders of the boxes of a kept still of a library's video: the object detector of the video engine
    (an analyser of kind ``video_objects``) and the pose model (a ``detector``). Analyser rows are deployment-wide, so
    the library's own ids stand in the project that receives the still; the items name their finder by the same
    ``(box_detector, box_detector_version)`` pair every box does, and this maps each pair to its analyser."""

    analysers: Mapping[tuple[str, str | None], int]


IMPORT_ANALYSER_NAME = 'dataset_import'


@dataclass(frozen=True)
class ImportOrigin:
    """The dataset import that brought an image's labelled boxes. Its analyser is a row of kind
    ``import`` named ``dataset_import`` whose version is the import's id (15a section 2.3); its
    objects name ``(dataset_import, import id)`` as their box origin and their detection rows
    carry ``import_id``, so an undo deletes them by it."""

    import_id: str

    @property
    def pair(self) -> tuple[str, str]:
        return (IMPORT_ANALYSER_NAME, self.import_id)


#: The analyser of each box-origin pair (detector name, version) of a group's objects.
type Detectors = dict[tuple[str | None, str | None], int]


def profile_settings(service: CurationIngestService) -> dict[tuple[str, str | None], Any]:
    """Each detector of the service's list by its box-origin pair, with its entry's settings (a set
    is a sorted list: the analyser's settings are hashed as JSON)."""
    return {
        detector_identity(p): {
            k: sorted(v) if isinstance(v, frozenset) else v
            for k, v in dataclasses.asdict(p).items()
        }
        for p in (service.profile, *service.later_profiles)
    }


async def detector_analysers(
    session: AsyncSession, service: CurationIngestService, prepared: Sequence[PreparedImage]
) -> Detectors:
    """One analyser per box-origin pair of the group's objects (a pair no entry of the service's
    list spells is left out: its photo is refused)."""
    settings = profile_settings(service)
    for p in prepared:
        if p.pose is not None:
            settings[p.pose.pair] = dict(p.pose.params)
    pairs = sorted(
        {(it.box_detector, it.box_detector_version) for p in prepared for it in p.items},
        key=lambda pair: (pair[0] or '', pair[1] or ''),
    )
    out: Detectors = {}
    for name, version in pairs:
        if name is None or (name, version) not in settings:
            continue
        out[(name, version)] = await get_or_create_analyser(
            session,
            kind='detector',
            name=name,
            version=version or '',
            params=settings[(name, version)],
        )
    return out


async def main_detector_analyser(session: AsyncSession, service: CurationIngestService) -> int:
    """The analyser of the service's main detector, for the ledger row of a photo it did not run on
    (the project's choice has ``detect`` off)."""
    identity = detector_identity(service.profile)
    return await get_or_create_analyser(
        session,
        kind='detector',
        name=identity[0],
        version=identity[1] or '',
        params=profile_settings(service)[identity],
    )


async def pose_unrun_analyser(session: AsyncSession) -> int:
    """The analyser of the ``pose`` ledger row of a photo stored without a pose run (the stage is off, or the photo
    came with boxes of its own): the configured pose model, which the row says did not run."""
    origin = stage_off_origin()
    return await get_or_create_analyser(
        session, kind='detector', name=origin.model, version='', params=origin.params
    )


async def classify_unrun_analyser(session: AsyncSession) -> int:
    """The analyser of the ``classifier`` ledger row of a photo stored without a classify run: the configured
    classifier, which the row says did not run."""
    origin = classify_stage_off_origin()
    return await get_or_create_analyser(
        session, kind='classifier', name=origin.model, version='', params=origin.params
    )


async def open_vocab_analysers(
    session: AsyncSession, prepared: Sequence[PreparedImage]
) -> dict[int, int]:
    """The ``open_vocab`` analyser of each photo an open-vocabulary run found, by photo index."""
    out: dict[int, int] = {}
    for i, p in enumerate(prepared):
        if p.open_vocab is not None:
            out[i] = await get_or_create_analyser(
                session,
                kind='open_vocab',
                name=p.open_vocab.set_name,
                version=p.open_vocab.revision,
                params=p.open_vocab.params,
            )
    return out


@dataclass(frozen=True)
class Suggestions:
    """What turns a photo's classifications into opinions: the classifier's analyser and the project's classes by
    normalized name (:func:`~src.services.curation.ingest_policy.registry_name_index`)."""

    analyser_id: int
    names: Mapping[str, tuple[int, str]]


async def classify_analysers(
    session: AsyncSession, prepared: Sequence[PreparedImage]
) -> dict[int, int]:
    """The ``classifier`` analyser of each photo a classifier answered, by photo index."""
    out: dict[int, int] = {}
    for i, p in enumerate(prepared):
        if p.classify is not None:
            out[i] = await get_or_create_analyser(
                session,
                kind='classifier',
                name=p.classify.model,
                version='',
                params=p.classify.params,
            )
    return out


async def import_analysers(
    session: AsyncSession, prepared: Sequence[PreparedImage]
) -> dict[int, int]:
    """The ``import`` analyser of each photo an import brought boxes to, by photo index."""
    out: dict[int, int] = {}
    for i, p in enumerate(prepared):
        if p.import_origin is not None:
            out[i] = await get_or_create_analyser(
                session,
                kind='import',
                name=IMPORT_ANALYSER_NAME,
                version=p.import_origin.import_id,
                params={'import_id': p.import_origin.import_id},
            )
    return out


def origin_analyser(
    p: PreparedImage,
    item: DetectedItem,
    detectors: Detectors,
    open_vocab: int | None,
    imported: int | None = None,
) -> int | None:
    """The analyser of an object's box origin: a finder of the photo's video still, the photo's open-vocabulary
    run or import when the object names it, else a detector of the service's list; ``None`` for any other origin."""
    pair = (item.box_detector, item.box_detector_version)
    if p.video_still is not None and item.box_detector is not None:
        found = p.video_still.analysers.get((item.box_detector, item.box_detector_version))
        if found is not None:
            return found
    if p.open_vocab is not None and open_vocab is not None and pair == p.open_vocab.pair:
        return open_vocab
    if p.import_origin is not None and imported is not None and pair == p.import_origin.pair:
        return imported
    return detectors.get(pair)


def detection_row(
    p: PreparedImage, idx: int, analyser_id: int, *, open_vocab: bool, imported: bool = False
) -> dict[str, Any]:
    """The object's ``detections`` row; every row names the open-vocabulary columns (attach
    writes one column set per call), set only for an open-vocabulary run's object."""
    item, box_var = p.items[idx], p.box_vars[idx]
    exposure = p.box_exposures[idx] if p.box_exposures is not None else None
    dark, bright = exposure if exposure is not None else (None, None)
    still = p.video_still is not None and analyser_id in p.video_still.analysers.values()
    outline = item.extra_fields.get('mask_polygon') if open_vocab or still else None
    # an import's own boxes, and the detector's boxes it proposed (``proposed_by_import``): an
    # undo deletes both by this id
    import_id = item.extra_fields.get('proposed_by_import')
    if imported and p.import_origin:
        import_id = p.import_origin.import_id
    # A detector's row names what the detector itself said (``detector_class_name``): the item's
    # class is a separate decision, written below as an opinion when the policy gave one.
    own = item.detector_class_name is not None
    return {
        'analyser_id': analyser_id,
        'bbox': list(p.bnorms[idx]),
        'class_name': item.detector_class_name if own else item.class_name,
        'class_id': item.detector_class_id if own else item.class_id,
        'confidence': item.score,
        'proposal_name': item.proposal_name,
        'blur_lap_var': box_var,
        'blur_lap_ratio': blur_ratio(box_var, p.full_var),
        'blur_full_var': p.full_var,
        'exposure_dark': dark,
        'exposure_bright': bright,
        'prompt': item.extra_fields.get('source_prompt') if open_vocab else None,
        'mask_polygon': [float(c) for point in outline for c in point] if outline else None,
        'keypoints': item.extra_fields.get('keypoints'),
        'track_no': item.extra_fields.get('track_no'),
        'import_id': uuid.UUID(import_id) if import_id else None,
    }


def _target_opinions(item: DetectedItem, analyser: int) -> list[dict[str, Any]]:
    """The class opinion of an open-vocabulary hit whose prompt target names a class: source
    ``open_vocab_target``, which ranks above the VLM's answer (15a section 4.2) and is shown as the
    item's class until a person decides. A hit with no class (discovery mode) has none."""
    if item.class_name is None:
        return []
    return [
        {
            'analyser_id': analyser,
            'source': 'open_vocab_target',
            'class_name': item.class_name,
            'class_id_hint': item.class_id,
            'outcome': 'matched',
            'confidence': item.score,
            'raw_class': None,  # the columns of a call's rows are one set (``FoundObject``)
            'op_id': None,
        }
    ]


INGEST_CLASS_OP_NAMESPACE = uuid.UUID('9b2f6a0e-5d0c-5a3e-8f5e-3c1d7a4b6e21')
"""Names the pseudo operation of the classes ingest gives by name (:func:`_detector_opinions`)."""


def _detector_opinions(p: PreparedImage, item: DetectedItem, analyser: int) -> list[dict[str, Any]]:
    """The class opinion of a detection ``class_resolution`` ``by_name`` gave a registry class:
    source ``adopted_detector`` (shown as the detector's own machine label, ranked below every
    other opinion), the one source that shows ``detector`` and never validates.

    The table's check asks every such row for an ``op_id``. Ingest has no label operation, so the
    photo's id names a pseudo one (a uuid5 of it: the same photo gives the same value). No
    ``label_operations`` row has it, so no undo reaches it."""
    if item.class_source != DETECTOR_CLASS_SOURCE or item.class_name is None:
        return []
    return [
        {
            'analyser_id': analyser,
            'source': 'adopted_detector',
            'class_name': item.class_name,
            'class_id_hint': item.class_id,
            'outcome': 'matched',
            'confidence': item.score,
            'raw_class': None,
            'op_id': uuid.uuid5(INGEST_CLASS_OP_NAMESPACE, p.ctx.image_id),
        }
    ]


def found_objects(
    p: PreparedImage,
    detectors: Detectors,
    open_vocab: int | None,
    imported: int | None = None,
    *,
    suggestions: Suggestions | None = None,
) -> list[FoundObject]:
    out: list[FoundObject] = []
    for n, (cid, item) in enumerate(zip(p.cids, p.items, strict=True)):
        x1, y1, x2, y2 = p.bnorms[n]
        analyser = origin_analyser(p, item, detectors, open_vocab, imported)
        if analyser is None:  # _refuse_unknown_origins failed the photo before
            raise RuntimeError('an object of an unknown box origin reached attach')
        row = detection_row(
            p, n, analyser, open_vocab=analyser == open_vocab, imported=analyser == imported
        )
        opinions = (
            _target_opinions(item, analyser)
            if analyser == open_vocab
            else _detector_opinions(p, item, analyser)
        )
        if suggestions is not None and item.classification is not None:
            opinions.append(
                classifier_opinion(item.classification, suggestions.analyser_id, suggestions.names)
            )
        out.append(
            FoundObject(
                cid, (x1, y1, x2, y2), row, {'class_opinions': opinions} if opinions else {}
            )
        )
    return out
