"""Generic curation ingest pipeline.

Keeps a generic per-image pipeline (decode, dedup, detect, embed,
quality-score, bulk-index) fully separate from any domain-specific logic
(a hardcoded class allowlist, a dual-head detector runner, a
region-status assignment policy, a mismatch-report sink). See
``docs/design/curation_design_rationale.md`` §2.1 for the design
approach — none of that domain-specific logic lives here; a deployment
that needs it builds its own overlay on top of
:class:`CurationIngestService` instead.

Pipeline, per image:

1. Exact-content dedup of the file's :class:`~src.domain.content_ref.ContentRef` (its SHA-256
   against the project's ``photos``; the Rust front hashed the file), then the decode: by the frame
   engine, which reads the file by its key. The API never decodes a photo.
2. The engine runs every detector of the project's list (:class:`~src.config.DetectionProfile`),
   each keeping all of its own boxes.
3. Per-crop PE embedding and a whole-frame PE embedding, both by the engine in the same call.
4. Blur quality (:mod:`~src.services.detection.crop_quality`).
5. The record: each commit group in one transaction
   (:func:`~src.services.curation.ingest_index.commit_group`): the photo row under an id derived
   from the content (:func:`~src.services.near_duplicates.content_key.content_image_id`), its
   objects through :func:`~src.services.record.attach.attach`, its vectors, and one
   ``crop.created`` event per new item. A copy that raced past step 1's lookup answers
   ``duplicate`` with nothing of it stored (#358).
6. Derived files: the engine writes each object's crop and the grid thumbnail to the store in the
   same call (the ``derived`` input); Python writes no crop file.

Sibling modules, split out of this one to keep each to one concern:

* :mod:`src.services.curation.ingest_helpers` — ``MAX_INGEST_CONCURRENCY``.
* :mod:`src.services.curation.ingest_dedup` — the dedup lookups
  (:class:`IngestDedupMixin`).
* :mod:`src.services.curation.ingest_items` — filtering one image's detected items and
  resolving their classes (:class:`IngestItemsMixin`, ``DetectResult``).
* :mod:`src.services.curation.ingest_models` — the wire models.
* :mod:`src.services.curation.ingest_detect` — one detector's rows as items.
* :mod:`src.services.curation.ingest_gpu_decode` — the frame engine as the decoder, detector and
  embedder.
* :mod:`src.services.curation.ingest_batch` — ``ingest_batch``'s implementation: one lookup of the
  stored contents, admission, then the flow per wave.
* :mod:`src.services.curation.ingest_stage` and :mod:`src.services.curation.ingest_finish` — one
  photo's stage and the flow of a request (``ingest_one`` is a request of one
  photo): each photo moves on its own to its write; the PostgreSQL steps (classes, then the
  record) run in at most three commit groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients import frame_engine
from src.config import get_curation_config
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.domain.photo_refresh import PathIdentity
from src.services.curation.ingest_dedup import IngestDedupMixin, Resolved
from src.services.curation.ingest_detect import WholeImageDetector
from src.services.curation.ingest_finish import PhotoJob, finish_photos, finish_sidecar_imports
from src.services.curation.ingest_index import ImageContext, ImportOrigin, IndexOutcome, index_items
from src.services.curation.ingest_items import IngestItemsMixin
from src.services.curation.ingest_models import (
    ERROR_KIND_CONTENT_CHANGED_IN_PLACE,
    ERROR_KIND_EMPTY,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    ERROR_KIND_PATH_HELD_TWICE,
    BatchIngestResult,
    IngestResult,
    IngestSummary,
)
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.open_vocab_ingest import schedule_open_vocab_after_ingest
from src.services.models import residency
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.clients.model_pool import AsyncModelPool
    from src.clients.pe_encoder import PEEncoder
    from src.config import CurationConfig, DetectionProfile
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.class_registry import ClassRegistryFile
    from src.domain.content_ref import ContentRef, PhotoFile
    from src.domain.suppression import SuppressionSettings
    from src.services.curation.ingest_gpu_decode import GpuDecodeFrame
    from src.services.curation.ingest_items import ClassEnsurer
    from src.services.curation.ingest_recipe import IngestRecipe
    from src.services.curation.item_doc import DetectedItem


logger = get_logger(__name__)

_REFUSALS = {
    ERROR_KIND_CONTENT_CHANGED_IN_PLACE: (
        'the file changed on disk but its modification time shows no edit, so the photo is kept as it is; the '
        'file is read again the next time it is saved'
    ),
    ERROR_KIND_PATH_HELD_TWICE: (
        'two photos hold this file, so it is not read until one is left: run the repair job '
        '(scripts/curation/repair_same_path_photos.py) and send the file again'
    ),
}


@dataclass(frozen=True)
class ImageIdentity:
    """Who a file is: its ``imohash`` and its content's lookup (``resolved``)."""

    image_hash: str
    resolved: Resolved
    adopt_existing: bool = False

    @property
    def image_id(self) -> str:
        """The photo's wire id: the stored one (the photo a refresh rewrites keeps its own), or the id its content
        gets."""
        if self.resolved.at_key is not None:
            return self.resolved.at_key.image_id
        existing = self.resolved.existing
        return content_image_id(self.resolved.key) if existing is None else existing['image_id']


class CurationIngestService(IngestDedupMixin, IngestItemsMixin):
    """Generic per-image ingest orchestrator.

    All collaborators are dependency-injected; tests pass mocks/fakes.
    The service does not own any collaborator's lifecycle.
    """

    def __init__(
        self,
        *,
        triton_pool: AsyncModelPool | Any,
        registry: ClassRegistryFile,
        profile: DetectionProfile,
        pe_encoder: PEEncoder | Any,
        later_profiles: Sequence[DetectionProfile] = (),
        config: CurationConfig | None = None,
        policy: IngestPolicy | None = None,
        location_policy: Callable[[], Awaitable[str]] | None = None,
        class_ensurer: ClassEnsurer | None = None,
        frame_engine: AsyncModelPool | Any | None = None,
        recipe: IngestRecipe,
        suppression: Mapping[str, SuppressionSettings] | None = None,
        load_models: Callable[..., Awaitable[object]] = residency.prepare,
    ) -> None:
        self.triton_pool = triton_pool
        # Makes the engine stage's models resident before a batch (``residency.prepare``).
        self.load_models = load_models
        # Which stages, branches and encoders the engine call uses (src/services/curation/ingest_recipe.py).
        self.recipe = recipe
        # A pool on the frame engine's address (src/clients/frame_engine.py); None: no GPU decode.
        self.frame_engine = frame_engine
        # What the user stored for each detector's suppression, by model name; a detector with none runs
        # with its model's own values (src/services/models/suppression.py).
        self.suppression = dict(suppression or {})
        self.registry = registry
        self.profile = profile
        # The detectors after the main one, in plan order; each decodes its own boxes.
        self.later_profiles = tuple(later_profiles)
        self.later_detectors = tuple(
            WholeImageDetector(registry=registry, profile=later) for later in self.later_profiles
        )
        self.pe_encoder = pe_encoder
        self.config = config or get_curation_config()
        self.detector = WholeImageDetector(registry=registry, profile=profile)
        # The project's detect filter and embedding policy; defaults = today's behaviour.
        self.policy = policy or IngestPolicy()
        self.class_ensurer = class_ensurer
        self.ensured_classes = {}
        # The location policy a new image is stored under; without a policy source no coordinate
        # is stored (fail closed).
        self._location_policy = location_policy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def identify(
        self,
        content: ContentRef,
        image_path: str,
        source_identifier: str | None,
        *,
        adopt_existing: bool = False,
        known_existing: dict[str, Any] | None = None,
        resolved: Resolved | None = None,
    ) -> ImageIdentity | IngestResult:
        """Dedup one file by its content, without touching its bytes.

        Returns the :class:`ImageIdentity` the context is built from, or a terminal
        :class:`IngestResult`: ``failed`` for an empty file, ``duplicate`` for a photo the project
        stores. ``known_existing``
        is a lookup result the caller already has (an image it indexed moments ago that search
        cannot see yet); ``resolved`` is the whole lookup of this file the caller already made (a
        batch resolves all its files at once). ``adopt_existing=True`` (a dataset import, which
        must attach labels to an already-stored photo) never answers a duplicate.
        """
        if content.size == 0:
            return IngestResult(
                status='failed',
                image_path=image_path,
                source_identifier=source_identifier,
                error='empty image bytes',
                error_kind=ERROR_KIND_EMPTY,
            )
        image_hash = content.imohash
        if resolved is None:
            resolved = (
                Resolved(known_existing, image_hash)
                if known_existing is not None
                else await self._lookup_image(content)
            )
        if resolved.identity is PathIdentity.REFUSED:
            return IngestResult(
                status='failed',
                image_path=image_path,
                source_identifier=source_identifier,
                imohash=image_hash,
                error=_REFUSALS.get(
                    resolved.refusal_kind or '', _REFUSALS[ERROR_KIND_CONTENT_CHANGED_IN_PLACE]
                ),
                error_kind=resolved.refusal_kind,
            )
        existing = resolved.existing
        if existing is not None and not adopt_existing:
            return IngestResult(
                status='duplicate',
                image_id=existing['image_id'],
                image_path=image_path,
                source_identifier=source_identifier,
                imohash=image_hash,
            )
        return ImageIdentity(image_hash, resolved, adopt_existing)

    def context_for(
        self,
        identity: ImageIdentity,
        content: ContentRef,
        image_path: str,
        source: str,
        *,
        width: int,
        height: int,
        decode_route: str,
        gpu_frame: GpuDecodeFrame | None = None,
        capture: CaptureMetadata | None = None,
        source_identifier: str | None = None,
        ingest_run_id: str | None = None,
        client_metadata: dict[str, Any] | None = None,
    ) -> ImageContext:
        """The :class:`ImageContext` of an identified image whose pixels the engine decoded
        (``gpu_frame``). ``capture`` is the file's capture
        metadata for a new image or a refreshed one."""
        return ImageContext(
            image_id=identity.image_id,
            image_path=image_path,
            created=identity.resolved.existing is None,
            refresh=identity.resolved.at_key,
            source_version=identity.resolved.version,
            gpu_frame=gpu_frame,
            decode_route=decode_route,
            width=width,
            height=height,
            imohash=identity.image_hash,
            content=content,
            source=source,
            source_identifier=source_identifier,
            ingest_run_id=ingest_run_id,
            capture=capture,
            client_metadata=client_metadata,
        )

    async def location_policy(self) -> str:
        """The location policy a new image is stored under (``drop`` when none is wired)."""
        return 'drop' if self._location_policy is None else await self._location_policy()

    async def index_items(
        self,
        ctx: ImageContext,
        items: list[DetectedItem],
        *,
        import_origin: ImportOrigin | None = None,
    ) -> IndexOutcome:
        """Embed, score and store ``items`` for ``ctx`` (see
        :func:`~src.services.curation.ingest_index.index_items`)."""
        return await index_items(self, ctx, items, import_origin=import_origin)

    async def ingest_one(
        self,
        photo: PhotoFile,
        image_path: str,
        source: str = 'unknown',
        *,
        source_identifier: str | None = None,
        ingest_run_id: str | None = None,
    ) -> IngestResult:
        """Run the full pipeline on a single image: a request of one photo through the same flow
        as a batch (:func:`~src.services.curation.ingest_finish.finish_photos`).

        Args:
            photo: The photo's file.
            image_path: Source path, persisted verbatim on the images doc.
            source: Free-form provenance tag.

        Raises:
            EngineUnavailableError: the frame engine could not take the photo and nothing was
                stored (a person is waiting: the route answers 503 with ``Retry-After``). The
                engine gets :data:`~src.clients.frame_engine.SYNC_DEADLINE_SECONDS` in all.
        """
        [result] = await self.ingest_photos(
            [
                PhotoJob(
                    photo,
                    image_path,
                    source,
                    source_identifier=source_identifier,
                    ingest_run_id=ingest_run_id,
                    engine_deadline_s=frame_engine.SYNC_DEADLINE_SECONDS,
                )
            ],
        )
        if result.error_kind == ERROR_KIND_ENGINE_UNAVAILABLE:
            msg = result.error or 'the image engine is unavailable'
            raise EngineUnavailableError(msg, stage_timeout=result.stage_timeout)
        if result.status == 'success':
            await schedule_open_vocab_after_ingest(
                [result.image_id], stage_on=self.recipe.stage('open_vocab')
            )
        await finish_sidecar_imports([result])
        return result

    async def ingest_photos(self, jobs: Sequence[PhotoJob]) -> list[IngestResult]:
        """Ingest a request's photos (:func:`~src.services.curation.ingest_finish.finish_photos`):
        one result per job, in order; each photo moves on its own, the database steps run in at
        most three commit groups."""
        return await finish_photos(self, jobs)

    async def ingest_batch(
        self,
        photos: Sequence[PhotoFile],
        image_paths: Sequence[str],
        source: str = 'batch',
        source_identifiers: list[str | None] | None = None,
        ingest_run_id: str | None = None,
        client_metadata: list[dict[str, Any] | None] | None = None,
    ) -> BatchIngestResult:
        """Batch ingest: one dedup lookup, then every new photo through the per-photo flow.

        Delegates to :func:`src.services.curation.ingest_batch.run_ingest_batch`
        — see that module's docstring for why the batch path is more than
        ``ingest_one`` run N times concurrently. To ingest an
        already-labeled dataset, use ``POST /datasets/imports``.

        Args:
            photos: The photos' files, one per entry.
            image_paths: Source paths, index-aligned with ``photos``.
            source: Provenance tag stamped on every document.

        Raises:
            ValueError: If ``image_paths`` is not the same length as ``photos``.
        """
        from src.services.curation.ingest_batch import run_ingest_batch

        batch = await run_ingest_batch(
            self,
            list(photos),
            list(image_paths),
            source=source,
            source_identifiers=source_identifiers,
            ingest_run_id=ingest_run_id,
            client_metadata=client_metadata,
        )
        await schedule_open_vocab_after_ingest(
            sorted({r.image_id for r in batch.results if r.status == 'success'}),
            stage_on=self.recipe.stage('open_vocab'),
            resent=sorted(
                {r.image_id for r in batch.results if r.status == 'duplicate' and r.image_id}
            ),
            run_id=ingest_run_id,
        )
        await finish_sidecar_imports(batch.results)
        return batch


__all__ = [
    'BatchIngestResult',
    'CurationIngestService',
    'IngestResult',
    'IngestSummary',
]
