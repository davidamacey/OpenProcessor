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

1. Exact-content dedup of the file's :class:`~src.domain.content_ref.ContentRef` (``imohash``
   against ``image_contents``, confirmed by SHA-256; the Rust front hashed the file), then the
   decode: by the frame engine, which reads the file by its key. The API never decodes a photo.
2. The engine runs every detector of the project's list (:class:`~src.config.DetectionProfile`),
   each keeping all of its own boxes.
3. Per-crop PE embedding and a whole-frame PE embedding, both by the engine in the same call.
4. Primary-subject rank + blur quality
   (:mod:`~src.services.detection.crop_quality`), and the item's place in the serving
   partition (:func:`~src.services.clustering.assign.place_new`).
5. Bulk index: the images doc is a ``create`` under an id derived from the
   content (:func:`~src.services.near_duplicates.content_key.content_image_id`), so
   a copy that raced past step 1's lookup (a search does not see an
   unrefreshed write) is refused 409 and reported ``duplicate`` with none of
   its items or crops stored (#358). Items docs go through
   :func:`~src.clients.occ_upsert.occ_upsert_bulk` with human-field guards so a
   re-ingest never clobbers a human-applied label. With a region profile
   active, new items are seeded ``pending_detection`` (never overwriting
   an existing region status) so the region-detection worker picks them
   up — see :func:`~src.services.curation.item_doc.region_seed_status`.
6. Derived files: the engine writes each object's crop and the grid thumbnail to the store in the
   same call (the ``derived`` input); Python writes no crop file.
7. After a successful write, one advisory ``crop.created`` event per
   newly created item on the in-process event hub
   (:func:`~src.services.events.publish.apublish_crops_created`).

Sibling modules, split out of this one to keep each to one concern:

* :mod:`src.services.curation.ingest_helpers` — ``MAX_INGEST_CONCURRENCY``.
* :mod:`src.services.curation.ingest_dedup` — the dedup lookups
  (:class:`IngestDedupMixin`).
* :mod:`src.services.curation.ingest_items` — filtering one image's detected items and
  bulk-writing its documents (:class:`IngestItemsMixin`, ``DetectResult``).
* :mod:`src.services.curation.ingest_models` — the wire models.
* :mod:`src.services.curation.ingest_detect` — one detector's rows as items.
* :mod:`src.services.curation.ingest_gpu_decode` — the frame engine as the decoder, detector and
  embedder.
* :mod:`src.services.curation.ingest_batch` — ``ingest_batch``'s implementation: one lookup of the
  stored contents, admission, then the flow per wave.
* :mod:`src.services.curation.ingest_stage` and :mod:`src.services.curation.ingest_finish` — one
  photo's stage and the flow of a request (``ingest_one`` is a request of one
  photo): each photo moves on its own to its write, the PostgreSQL steps (classes, placement,
  content claims with the pending rows) run in at most three commit groups, then the release and
  the events once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import OpenSearchException

from src.config import get_curation_config
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.services.curation.ingest_dedup import IngestDedupMixin, Resolved, held_back_result
from src.services.curation.ingest_detect import WholeImageDetector
from src.services.curation.ingest_finish import PhotoJob, finish_photos
from src.services.curation.ingest_index import ImageContext, IndexOutcome, index_items
from src.services.curation.ingest_items import IngestItemsMixin
from src.services.curation.ingest_models import (
    ERROR_KIND_EMPTY,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    BatchIngestResult,
    IngestResult,
    IngestSummary,
)
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.ingest_writer import RepairTarget
from src.services.curation.item_doc import DetectedItem, region_seed_status
from src.services.events.publish import apublish_crops_created
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from opensearchpy import AsyncOpenSearch

    from src.clients.curation_opensearch import ClassRegistryFile
    from src.clients.pe_encoder import PEEncoder
    from src.clients.triton_pool_core import AsyncTritonPool
    from src.config import CurationConfig, DetectionProfile
    from src.domain.capture_metadata import CaptureMetadata
    from src.domain.content_ref import ContentRef, PhotoFile
    from src.services.curation.ingest_gpu_decode import GpuDecodeFrame
    from src.services.curation.ingest_items import ClassEnsurer


logger = get_logger(__name__)


@dataclass(frozen=True)
class ImageIdentity:
    """Who a file is: its ``imohash`` and its content's lookup (``resolved``)."""

    image_hash: str
    resolved: Resolved
    adopt_existing: bool = False

    @property
    def image_id(self) -> str:
        """The photo's wire id: the stored one, or the id its content gets."""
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
        opensearch: AsyncOpenSearch | Any,
        triton_pool: AsyncTritonPool | Any,
        registry: ClassRegistryFile,
        profile: DetectionProfile,
        pe_encoder: PEEncoder | Any,
        later_profiles: Sequence[DetectionProfile] = (),
        config: CurationConfig | None = None,
        policy: IngestPolicy | None = None,
        location_policy: Callable[[], Awaitable[str]] | None = None,
        class_ensurer: ClassEnsurer | None = None,
        frame_engine: AsyncTritonPool | Any | None = None,
    ) -> None:
        # Accept either a wrapper exposing `.client` or a raw AsyncOpenSearch.
        self.opensearch = getattr(opensearch, 'client', opensearch)
        self.triton_pool = triton_pool
        # A pool on the frame engine's address (src/clients/frame_engine.py); None: no GPU decode.
        self.frame_engine = frame_engine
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
        self.region_seed_status = region_seed_status()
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
        :class:`IngestResult`: ``failed`` for an empty file, ``duplicate`` for an image the index
        holds whole, ``incomplete_write`` for one a writer may still be writing. ``known_existing``
        is a lookup result the caller already has (an image it indexed moments ago that search
        cannot see yet); ``resolved`` is the whole lookup of this file the caller already made (a
        batch resolves all its files at once). ``adopt_existing=True`` (a dataset import, which
        must attach labels to an already-indexed image) never answers a duplicate and never
        repairs.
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
        existing = resolved.existing
        if existing is not None and not adopt_existing:
            if resolved.completeness == 'in_flight':
                return held_back_result(resolved, image_path, image_hash, source_identifier)
            if resolved.completeness == 'complete':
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
    ) -> ImageContext:
        """The :class:`ImageContext` of an identified image whose pixels the engine decoded
        (``gpu_frame``). ``capture`` is the file's capture
        metadata for a new image."""
        resolved = identity.resolved
        existing = resolved.existing
        repair: RepairTarget | None = None
        image_id = identity.image_id
        if existing is None:
            resolved_path = image_path
        else:
            resolved_path = existing.get('image_path') or image_path
            if not identity.adopt_existing:  # an incomplete image nobody is writing: complete it
                repair = RepairTarget(image_id)
        return ImageContext(
            image_id=image_id,
            image_path=resolved_path,
            created=existing is None,
            dataset_split=(existing or {}).get('dataset_split'),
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
            repair=repair,
        )

    async def location_policy(self) -> str:
        """The location policy a new image is stored under (``drop`` when none is wired)."""
        return 'drop' if self._location_policy is None else await self._location_policy()

    async def index_items(
        self,
        ctx: ImageContext,
        items: list[DetectedItem],
        *,
        seed_region: bool = True,
    ) -> IndexOutcome:
        """Embed, score, place and bulk-index ``items`` for ``ctx`` (see
        :func:`~src.services.curation.ingest_index.index_items`)."""
        return await index_items(self, ctx, items, seed_region=seed_region)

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
                stored (a person is waiting: the route answers 503 with ``Retry-After``).
        """
        [result] = await self.ingest_photos(
            [
                PhotoJob(
                    photo,
                    image_path,
                    source,
                    source_identifier=source_identifier,
                    ingest_run_id=ingest_run_id,
                )
            ],
        )
        if result.error_kind == ERROR_KIND_ENGINE_UNAVAILABLE:
            msg = result.error or 'the image engine is unavailable'
            raise EngineUnavailableError(msg)
        return result

    async def ingest_photos(self, jobs: Sequence[PhotoJob]) -> list[IngestResult]:
        """Ingest a request's photos (:func:`~src.services.curation.ingest_finish.finish_photos`):
        one result per job, in order; each photo moves on its own, the database steps run in at
        most three commit groups."""
        return await finish_photos(self, jobs)

    @staticmethod
    async def _publish_created(crops: Sequence[tuple[str, str]]) -> None:
        """Announce newly written items, ``(crop_id, image_path)`` each, on the live-update event
        stream.

        Only ids ``occ_upsert_bulk`` confirmed as created are published —
        a re-ingest update or a rejected create is not a new crop. One
        transaction per call (a batch announces all its crops in one); a failed write is
        raised, not swallowed.
        """
        await apublish_crops_created(crops)

    async def refresh_indexes(self) -> None:
        """Make this call's writes visible to search at once, for a caller that promises it
        (``/ingest/image``, ``/ingest/upload``, ``/ingest/objects``): one refresh per call,
        never per item, and none in a batch ingest. A failure is logged, not raised: the writes
        already succeeded."""
        try:
            await self.opensearch.indices.refresh(
                index=f'{self.config.images_index},{self.config.items_index}'
            )
        except OpenSearchException as exc:
            logger.warning('ingest_refresh_failed', error=str(exc))

    async def ingest_batch(
        self,
        photos: Sequence[PhotoFile],
        image_paths: Sequence[str],
        source: str = 'batch',
        source_identifiers: list[str | None] | None = None,
        ingest_run_id: str | None = None,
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

        return await run_ingest_batch(
            self,
            list(photos),
            list(image_paths),
            source=source,
            source_identifiers=source_identifiers,
            ingest_run_id=ingest_run_id,
        )


__all__ = [
    'BatchIngestResult',
    'CurationIngestService',
    'IngestResult',
    'IngestSummary',
]
