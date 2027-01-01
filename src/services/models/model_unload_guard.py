"""Which models may be unloaded or deleted, and when ``force`` is needed.

One guard for every route that removes a model from its server (frame engine, or the frame engine for a
model of a native family, ``src/clients/model_server.py``): the
project-scoped ``DELETE /models/{name}`` and the public
``DELETE /models/{name}`` (which deletes a whole exported model family).
Unloading the wrong model breaks live serving instantly, so:

- an external-service entry (the segmenter, a VLM endpoint) is not a repository
  model at all: 400, always;
- the models the configured pipeline depends on (the primary item proposer,
  the optional secondary classifier, the region detector, OCR det/rec): 403,
  never unloadable here, not even with ``force``;
- a model any OTHER project's active ingest profile runs: 403, never with
  ``force`` (models are deployment-wide; the caller's own project is left to its
  route, which can let ``force`` through);
- a delete (not an unload) of a model of the engine's start list (``OP_MODEL_PRELOAD``): 409
  ``model_in_start_list``, never with ``force``: the engine refuses to start without one of them;
- the other core models (CLIP image encoder, face detect / recognition):
  409 unless ``force``.

Which models those are is driven by the active ingest and region profiles,
never by a hardcoded model list.

Switching a model off (``GET /models/catalog``, the server settings) asks the same questions with one difference:
the text models stay on only while a profile in force runs them (:func:`profile_run_models`), because a model that
is off is not offered to any later work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from src.clients.model_residency import start_list
from src.config.ingest_profiles import ingest_primary_profile, ingest_secondary_profile
from src.config.settings import ServedModels
from src.core.logging import get_logger
from src.schemas.curation.config_common import ErrorCode, error_body
from src.services.config_store.project_usage import (
    UnreadableRegionProfileError,
    active_region_profiles,
    ingest_models_by_project,
)
from src.services.detection.profile_registry import get_active_region_profile
from src.services.labeling.vlm_endpoints import available_vlm_endpoints


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    from src.config import DetectionProfile

logger = get_logger(__name__)

REGION_PROTECTED_PREFIXES = ('paddleocr_',)


class UnloadRefusedError(Exception):
    """The guard refused the unload; ``status_code`` / ``body`` are what the
    route answers, ``detail`` the sentence alone."""

    def __init__(self, status_code: int, detail: str, code: ErrorCode | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code

    @property
    def body(self) -> str | dict[str, Any]:
        """The ``detail`` of the HTTP answer: structured when the refusal has a code."""
        return self.detail if self.code is None else error_body(self.code, self.detail)


def start_list_refusal(names: Collection[str]) -> str | None:
    """Why the files of ``names`` may not be removed: the frame engine loads some of them when it starts and refuses the
    start without one. ``None`` when it loads none of them. The list is the one this process was started with, which
    Compose gives the engine too."""
    started = start_list()
    held = [n for n in started if n in names]
    if not held:
        return None
    rest = ','.join(n for n in started if n not in held)
    return (
        f'{", ".join(held)}: the frame engine loads this when it starts (OP_MODEL_PRELOAD) and would not start '
        f'without it. First set OP_MODEL_PRELOAD={rest or "<the models to load instead>"} in .env and run '
        './openprocessor start, then delete again.'
    )


def region_detector_models(regions: Iterable[DetectionProfile | None]) -> frozenset[str]:
    """The detector model each of ``regions`` runs on its objects (a profile with none names no model)."""
    return frozenset(r.detector_model for r in regions if r is not None and r.detector_model)


def deployment_detectors() -> frozenset[str]:
    """The item detectors the deployment's own settings name (``OP_INGEST_PRIMARY_*`` and ``_SECONDARY_*``)."""
    secondary = ingest_secondary_profile()
    names = (
        ingest_primary_profile().detector_model,
        secondary.detector_model if secondary is not None else None,
    )
    return frozenset(n for n in names if n)


def profile_run_models(regions: Iterable[DetectionProfile | None]) -> frozenset[str]:
    """The models the deployment's detectors and these region profiles run: each profile's detector, and the text
    models of a profile that reads text."""
    present = [r for r in regions if r is not None]
    readers = [r for r in present if r.reads_text]
    text_models = (
        ServedModels.OCR_DET_MODEL,
        *(r.ocr_rec_model for r in readers),
        *(r.text_line_reader_model for r in readers if r.text_recognizer == 'pair'),
    )
    return (
        deployment_detectors()
        | region_detector_models(present)
        | frozenset(n for n in (text_models if readers else ()) if n)
    )


@dataclass(frozen=True)
class ProfileFacts:
    """What every project's active profiles run: region profile and ingest detectors by project slug."""

    regions: Mapping[str, DetectionProfile]
    ingest: Mapping[str, frozenset[str]]


async def read_profile_facts() -> ProfileFacts:
    """Raises :class:`UnreadableRegionProfileError`, or whatever the database raises, so a caller refuses."""
    return ProfileFacts(await active_region_profiles(), await ingest_models_by_project())


def region_protected_models(
    regions: Iterable[DetectionProfile | None] | None = None,
) -> frozenset[str]:
    """The models the pipeline depends on. ``regions`` are the region profiles to protect;
    omitted, the bound project's active one (a deployment-wide route passes every project's)."""
    if regions is None:
        regions = [get_active_region_profile()]
    regions = list(regions)
    return deployment_detectors() | frozenset(
        name
        for name in (
            *region_detector_models(regions),
            *(r.ocr_rec_model for r in regions if r is not None),
            ServedModels.OCR_DET_MODEL,
            ServedModels.OCR_REC_MODEL,
        )
        if name
    )


def is_region_protected_model(
    model_name: str,
    *,
    used_elsewhere: frozenset[str] = frozenset(),
    regions: Iterable[DetectionProfile | None] | None = None,
) -> bool:
    """Whether no ``force`` can unload ``model_name``. ``used_elsewhere`` is the
    models other projects' active ingest profiles run
    (:func:`models_run_by_other_projects`)."""
    return (
        model_name in region_protected_models(regions)
        or model_name in used_elsewhere
        or model_name.startswith(REGION_PROTECTED_PREFIXES)
    )


async def models_run_by_other_projects(own_project: str | None) -> frozenset[str]:
    """Every model a project other than ``own_project`` runs as an ingest detector,
    read live from each project's config docs. Raises when a project is unreadable."""
    by_project = await ingest_models_by_project()
    return frozenset().union(*(m for slug, m in by_project.items() if slug != own_project))


def core_pipeline_models() -> frozenset[str]:
    """Non-region models serving live traffic: unloading one needs ``force``
    (a deliberate re-promote is legitimate, if rare)."""
    return frozenset(
        {
            ServedModels.CLIP_IMAGE_MODEL,
            ServedModels.FACE_DETECT_MODEL,
            ServedModels.ARCFACE_MODEL,
        }
    )


def external_service_model_names(
    regions: Iterable[DetectionProfile | None] | None = None,
) -> frozenset[str]:
    """Names of roster entries that are their own HTTP services, not repository
    models: the segmenter of each of ``regions`` (default: the bound project's active
    profile), and every VLM endpoint's name and model id."""
    names: set[str] = set()
    if regions is None:
        regions = [get_active_region_profile()]
    names.update(r.segmenter_name for r in regions if r is not None and r.segmenter_name)
    try:
        for endpoint in available_vlm_endpoints():
            names.update((endpoint.name, endpoint.body.model, endpoint.model_id))
    except ValidationError as exc:  # a stored endpoint that no longer decodes names no VLM
        logger.warning('vlm_endpoint_names_unreadable', error=str(exc))
    return frozenset(names)


async def check_unload(
    model_name: str,
    *,
    force: bool,
    own_project: str | None = None,
    switching_off: bool = False,
    deleting: bool = False,
) -> bool:
    """Raise :class:`UnloadRefusedError` unless ``model_name`` may be unloaded, or ``deleting`` its files removed.
    Returns whether it is a core pipeline model (only reachable with
    ``force``), so the caller can warn that live inference is now down.

    ``own_project`` is the
    bound project of a project route (its own use is that route's to weigh). ``switching_off`` is a person turning
    the model off: the text models are then protected only while a profile in force runs them."""
    # Models are deployment-wide, so every project's active region profile counts, not the
    # bound one (the global delete route binds none). An unreadable project fails closed.
    try:
        facts = await read_profile_facts()
    except UnreadableRegionProfileError as exc:
        raise UnloadRefusedError(
            409,
            f'cannot check whether another project runs {model_name!r}: project {exc.slug!r} has '
            f'a stored region profile {exc.profile!r} that no longer decodes ({exc.reason}). '
            'Every model delete is refused until that profile is fixed or replaced; retrying '
            'does not help and force does not skip this check.',
        ) from exc
    except Exception as exc:
        raise UnloadRefusedError(
            503,
            'could not read every project to see whether another project runs '
            f'{model_name!r}; retry (force does not skip this check)',
        ) from exc
    regions, by_project = list(facts.regions.values()), facts.ingest
    if model_name in external_service_model_names(regions):
        raise UnloadRefusedError(
            400,
            f'{model_name!r} is an external-service model (segmenter or VLM), '
            'not a repository model. It has no repository entry to unload; '
            'manage it out of band.',
        )
    protected = (
        model_name in profile_run_models(regions)
        if switching_off
        else is_region_protected_model(model_name, regions=regions)
    )
    if protected:
        raise UnloadRefusedError(
            403,
            f'{model_name!r} is a region-detector pipeline model (detector or OCR) '
            'and can never be unloaded through this endpoint, even with '
            'force=true. Manage it out of band.',
        )
    users = sorted(s for s, m in by_project.items() if s != own_project and model_name in m)
    if users:
        raise UnloadRefusedError(
            403,
            f'{model_name!r} is the ingest detector of project(s) {", ".join(users)}; models are '
            'deployment-wide, so it can never be unloaded here, even with force=true. Change '
            'their active ingest profile first.',
        )
    if deleting and (held := start_list_refusal([model_name])):
        raise UnloadRefusedError(409, held, 'model_in_start_list')
    is_core = model_name in core_pipeline_models()
    if is_core and not force:
        raise UnloadRefusedError(
            409,
            f'{model_name!r} is a core pipeline model currently serving live '
            'traffic. Pass force=true to unload it anyway — this WILL break '
            'live inference for this model until a replacement is loaded.',
        )
    return is_core


__all__ = [
    'REGION_PROTECTED_PREFIXES',
    'ProfileFacts',
    'UnloadRefusedError',
    'check_unload',
    'core_pipeline_models',
    'deployment_detectors',
    'external_service_model_names',
    'is_region_protected_model',
    'models_run_by_other_projects',
    'profile_run_models',
    'read_profile_facts',
    'region_detector_models',
    'region_protected_models',
    'start_list_refusal',
]
