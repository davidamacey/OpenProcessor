"""Curation router sub-module: seed the class registry from the ingest detector."""

from __future__ import annotations

from src.domain.class_registry import snapshot_of
from src.routers.curation._api_error import api_error
from src.routers.curation._class_models import (
    SeedConflict,
    SeededClass,
    SeedFromDetectorRequest,
    SeedFromDetectorResponse,
    SeedSkipped,
)
from src.routers.curation._common import get_class_registry, logger, router
from src.routers.curation._error_models import (
    DetectorUnavailableResponse,
    UnknownDetectorNamesResponse,
)
from src.routers.curation.classes_write import create_registry_class
from src.services.classes.registry import ClassRegistryError
from src.services.curation.detector_vocabulary import (
    detector_class_notes,
    detector_labels,
    plan_seed,
)
from src.services.curation.ingest_detector import (
    IngestProfileUnresolvedError,
    refreshed_ingest_profiles,
)


@router.post(
    '/classes/seed_from_detector',
    response_model=SeedFromDetectorResponse,
    responses={
        422: {'model': UnknownDetectorNamesResponse},
        503: {'model': DetectorUnavailableResponse},
    },
)
async def seed_from_detector(
    payload: SeedFromDetectorRequest,
) -> SeedFromDetectorResponse:
    """Create registry classes from the ingest detector's labels, by name.

    Append-only and idempotent: a label whose slug (``traffic light`` ->
    ``traffic_light``) already names a class, active or deprecated, is
    skipped, as is one a class held before a rename, and ids are assigned after the current maximum, never aligned to
    the detector's own class ids. Items are never read or written.
    ``dry_run`` (the default) only reports the plan. ``422`` for a requested
    name the detector does not have; ``503`` when no detector (or no label
    list) is configured.
    """
    try:
        profile = (await refreshed_ingest_profiles()).detectors[0]
        labels = detector_labels(profile) if profile.detector_model else []
    except (ValueError, OSError, IngestProfileUnresolvedError) as exc:
        raise api_error(503, 'detector_unavailable', f'ingest misconfigured: {exc}') from exc
    if not labels:
        raise api_error(
            503,
            'detector_unavailable',
            'no ingest detector labels available; activate an ingest profile or set OP_INGEST_PRIMARY_DETECTOR_MODEL',
        )
    reg = get_class_registry()
    snapshot = snapshot_of((await reg.snapshot()).classes)
    existing = {
        label.slug: not meant.active
        for label in labels
        if (meant := snapshot.class_of_label(label.slug)) is not None
    }
    plan = plan_seed(labels, existing, payload.names)
    if plan.unknown:
        raise api_error(
            422,
            'unknown_detector_names',
            f'names not in the detector vocabulary: {plan.unknown}',
            unknown_names=list(plan.unknown),
        )
    created: list[SeededClass] = []
    skipped = [
        SeedSkipped(name=s.label.slug, detector_label=s.label.name, reason=s.reason)
        for s in plan.skipped
    ]
    for label in plan.create:
        class_id: int | None = None
        if not payload.dry_run:
            try:
                created_class = await create_registry_class(
                    reg,
                    name=label.slug,
                    group=payload.group,
                    notes=detector_class_notes(label.name),
                )
                class_id = created_class['class_id']
            except ClassRegistryError:
                # Lost a race with another writer of the same name.
                skipped.append(
                    SeedSkipped(name=label.slug, detector_label=label.name, reason='exists')
                )
                continue
        created.append(SeededClass(class_id=class_id, name=label.slug, detector_label=label.name))
    logger.info(
        'curation_seed_from_detector',
        dry_run=payload.dry_run,
        created=len(created),
        skipped=len(skipped),
    )
    return SeedFromDetectorResponse(
        dry_run=payload.dry_run,
        detector_model=profile.detector_model,
        created=created,
        skipped=skipped,
        conflicts=[
            SeedConflict(
                detector_label=c.label.name,
                class_id_in_detector=c.label.class_id,
                reason=c.reason,
            )
            for c in plan.conflicts
        ],
    )
