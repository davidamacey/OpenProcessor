"""The detector catalogue: the box detectors the bound project may name, for photos and for video.

One list, two readers: the config vocabulary (the ingest profile editor) and the video facts (the video choice). A
repository model is listed only if it is in an allowed set (fail closed); everything else in the repository (another
project's promotion that was not shared, an encoder, an OCR or face model, an unknown folder) is never offered.

The allowed sets:

* the deployment's: the names of the ``models`` rows that belong to no project (``uploaded`` and ``builtin``) and the
  names the settings use (the video default, the photo default, the detectors of the bound project's ingest profile);
* the bound project's own live promotions;
* with ``include_shared``, the live promotions of other projects that were shared with the bound project.

A candidate must also be in the engine's repository index (when the engine answers) and have a served manifest of task
``detect``. A library is a project like any other: nothing here depends on the project's kind. A detector's classes
are named by its own ``labels.txt``; the registry class of a box is found by that name, never by the index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

from src.config.curation_accessors import get_curation_config
from src.config.settings import TritonModelConfig
from src.config.video_engine import video_object_model
from src.db.repos import model_uploads
from src.db.session import async_session_factory, deployment_tx
from src.services.curation.ingest_detector import project_ingest_profiles
from src.services.models.model_control import ModelControlService
from src.services.models.model_repository import checked_model_name
from src.services.models.suppression import ModelHeadError, head_of
from src.services.training import model_registry
from src.services.training.promoted_models import discover_promoted_models
from src.utils.class_names import get_class_names
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from src.services.models.suppression import ModelHead

MAX_OFFERED_DETECTORS: Final = 64
"""The most detectors one answer lists; past it the list is cut, the default first, and ``more_not_listed`` says so."""

_DEPLOYMENT_NAMES_BOUND: Final = 1000
_NOT_INSTALLED: Final = frozenset({'model_not_found', 'model_not_native'})
_ANOTHER_TASK: Final = 'not_a_box_detector'

DetectorSource = Literal['shipped', 'uploaded', 'promoted', 'shared']


class ModelUnreadableError(RuntimeError):
    """The manifest of an offered model exists and cannot be read, so what the server can run is not known."""

    def __init__(self, model: str) -> None:
        super().__init__(f'the manifest of model {model!r} cannot be read')
        self.model = model


@dataclass(frozen=True)
class CatalogueEntry:
    name: str
    source: DetectorSource
    owner_project: str | None
    """The slug of the project that promoted it; ``None`` for a deployment model."""
    state: str | None
    """The engine's state of the model; ``None`` when the engine could not say."""
    ready: bool
    versions: tuple[str, ...]
    class_names: tuple[str, ...]
    """The model's own names, in id order."""
    input_size: int | None
    promoted_at: str | None = None
    job_id: str | None = None


@dataclass(frozen=True)
class DetectorCatalogue:
    entries: tuple[CatalogueEntry, ...]
    not_detect: frozenset[str]
    """Allowed models that are installed but do another task."""
    default: str
    """The video default (``OP_VIDEO_OBJECT_MODEL``): listed first when it is installed and detects boxes."""
    more_not_listed: bool
    """More than :data:`MAX_OFFERED_DETECTORS` detectors are allowed; the rest are not in ``entries``."""


@dataclass(frozen=True)
class _Candidate:
    name: str
    source: DetectorSource
    owner_project: str | None = None
    promoted_at: str | None = None
    job_id: str | None = None


async def deployment_models() -> dict[str, str]:
    """The deployment-wide model rows: name to origin."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'detector catalogue: the deployment-wide models'),
    ):
        return await session.run_sync(
            lambda sync: model_uploads.deployment_model_names(sync, limit=_DEPLOYMENT_NAMES_BOUND)
        )


async def _candidates(include_shared: bool, default: str) -> list[_Candidate]:
    """Every allowed name with its source, the video default first, then by name."""
    settings_names = (
        default,
        TritonModelConfig.YOLO_MODEL,
        *(p.detector_model for p in project_ingest_profiles().detectors if p.detector_model),
    )
    found: dict[str, _Candidate] = {n: _Candidate(n, 'shipped') for n in settings_names}
    for name, origin in (await deployment_models()).items():
        if origin == 'uploaded':
            found[name] = _Candidate(name, 'uploaded')
        else:
            found.setdefault(name, _Candidate(name, 'shipped'))
    slug = get_curation_config().project_slug
    for promoted in await discover_promoted_models():
        found[promoted['name']] = _Candidate(
            promoted['name'],
            'promoted',
            owner_project=slug,
            promoted_at=promoted.get('promoted_at'),
            job_id=promoted.get('job_id'),
        )
    if include_shared:
        for live in await model_registry.shared_with(slug):
            name = live.promotion.triton_model_name
            found.setdefault(
                name,
                _Candidate(
                    name,
                    'shared',
                    owner_project=live.owner_slug,
                    promoted_at=live.promotion.promoted_at.isoformat(),
                    job_id=live.run_job_id,
                ),
            )
    return sorted(found.values(), key=lambda c: (c.name != default, c.name))


async def _engine_index() -> dict[str, dict[str, Any]] | None:
    """The engine's repository index by name, or ``None`` when the engine cannot answer (an outage is not an
    empty repository: the manifests on disk then say what is installed and the state is unknown)."""
    try:
        rows = await ModelControlService().get_repository_index()
    except UpstreamError:
        return None
    return {row['name']: row for row in rows if 'name' in row}


async def _head(name: str) -> ModelHead | None:
    """The manifest head of ``name``; ``None`` when it is not installed as a model the engine serves.

    Raises:
        ModelUnreadableError: the manifest exists and cannot be read.
        ModelHeadError: the model is installed and is not a box detector (code ``not_a_box_detector``).
    """
    try:
        checked_model_name(name)
    except ValueError:
        return None  # not a model name: nothing of that name is installed
    try:
        return await head_of(name)
    except ModelHeadError as err:
        if err.code == _ANOTHER_TASK:
            raise
        if err.code not in _NOT_INSTALLED:
            raise ModelUnreadableError(name) from err
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as err:
        raise ModelUnreadableError(name) from err
    return None


async def detector_catalogue(*, include_shared: bool) -> DetectorCatalogue:
    """The box detectors the bound project may name, at most :data:`MAX_OFFERED_DETECTORS`.

    ``include_shared`` adds the promotions other projects shared with the bound project.

    Raises:
        ModelUnreadableError: an allowed model's manifest exists and cannot be read.
        IngestProfileUnresolvedError: the config store has not loaded, so the ingest profile is unknown.
    """
    default = video_object_model()
    index = await _engine_index()
    entries: list[CatalogueEntry] = []
    not_detect: set[str] = set()
    for candidate in await _candidates(include_shared, default):
        if index is not None and candidate.name not in index:
            continue
        try:
            head = await _head(candidate.name)
        except ModelHeadError:
            not_detect.add(candidate.name)
            continue
        if head is None:
            continue
        if len(entries) == MAX_OFFERED_DETECTORS:
            return DetectorCatalogue(
                tuple(entries), frozenset(not_detect), default, more_not_listed=True
            )
        row = (index or {}).get(candidate.name, {})
        state = row.get('state')
        entries.append(
            CatalogueEntry(
                name=candidate.name,
                source=candidate.source,
                owner_project=candidate.owner_project,
                state=state,
                ready=state == 'READY',
                versions=(str(row['version']),) if row.get('version') else (),
                class_names=tuple(v for _, v in sorted(get_class_names(candidate.name).items())),
                input_size=head.input_size,
                promoted_at=candidate.promoted_at,
                job_id=candidate.job_id,
            )
        )
    return DetectorCatalogue(tuple(entries), frozenset(not_detect), default, more_not_listed=False)


__all__ = [
    'MAX_OFFERED_DETECTORS',
    'CatalogueEntry',
    'DetectorCatalogue',
    'DetectorSource',
    'ModelUnreadableError',
    'deployment_models',
    'detector_catalogue',
]
