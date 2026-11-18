"""Query-by-picture semantic search: ``POST /curation/projects/{project}/search/image``.

The picture goes to the frame engine once, with the optional normalized ``box`` (the whole
picture when none), and comes back as one PE-Core **image** tower vector made with the *crop*
preprocessing -- the one the indexed item and box vectors were made with -- then ranked by the
same filtered kNN page the text and similar searches use. Nothing is written: not to disk, not
to the index.

The picture is either the uploaded bytes or an image already in the bound project (``image_id``:
its stored path under the configured source roots, sent to the engine as a file key).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from opensearchpy.exceptions import NotFoundError

from src.clients.pe_encoder import _l2_normalize, crop_encoder_build
from src.clients.photo_path import (
    PhotoPathCallError,
    PhotoPathError,
    UnservablePathError,
    file_key,
    get_photo_path_client,
)
from src.config import CurationConfig, get_curation_config
from src.config.project_context import current_project
from src.config.region_fields import RegionFields, get_region_fields
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import PhotoFile
from src.domain.embedding_spaces import ResolvedSpace, require_encoder
from src.schemas.curation.search_target import SearchTarget
from src.services import engine_inference
from src.services.curation.ingest_gpu_decode import crop_embed_spec
from src.services.curation.semantic_search import _filter_for
from src.services.curation.semantic_search_run import QueryVector, resolve_search_spaces, run_search
from src.services.embedding_spaces.readers import item_write_fields
from src.services.rejections import rejection
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.image_join import ImageJoin
    from src.services.curation.item_filter import ItemFilter

logger = get_logger(__name__)

Box = tuple[float, float, float, float]
Photo = bytes | PhotoFile


def parse_box(text: str | None) -> Box | None:
    """``"x1,y1,x2,y2"`` (normalized) as a box; 400 ``bad_box`` when it is not four finite
    numbers with ``0 <= x1 < x2 <= 1`` and ``0 <= y1 < y2 <= 1``."""
    if text is None or not text.strip():
        return None
    try:
        values = [float(p) for p in text.split(',')]
    except ValueError:
        values = []
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise rejection(400, 'bad_box', 'box must be four numbers: x1,y1,x2,y2 (normalized)')
    x1, y1, x2, y2 = values
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise rejection(400, 'bad_box', 'box must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1')
    return (x1, y1, x2, y2)


def _too_large(what: str, limit: str) -> Exception:
    return rejection(413, 'upload_too_large', f'{what} exceeds {limit}')


async def _stored_photo(opensearch: Any, image_id: str, cfg: CurationConfig) -> PhotoFile:
    """The file of project image ``image_id`` for the engine to read: looked up in the bound
    project's images index, its stored path resolved under a configured source root (never a
    client-supplied path), then fingerprinted by the front."""
    from src.services.curation.image_serving import resolved_image_path

    try:
        resp = await opensearch.get(index=cfg.images_index, id=image_id)
    except Exception as exc:
        if not isinstance(exc, NotFoundError):
            raise
        resp = {'found': False}
    source = resp.get('_source') if resp.get('found', True) else None
    image_path = (source or {}).get('image_path')
    if not image_path:
        raise rejection(404, 'image_not_found', f"no image '{image_id}' in this project")
    try:
        key = file_key(str(resolved_image_path(image_path)))
    except UnservablePathError as exc:
        raise rejection(404, 'image_not_found', f"image '{image_id}' has no readable file") from exc
    (found,) = await get_photo_path_client().fingerprint([key])
    if isinstance(found, PhotoPathError):
        if found.kind in {'not_found', 'not_readable'}:
            raise rejection(404, 'image_not_found', f"image '{image_id}' has no readable file")
        raise PhotoPathCallError(f'fingerprint of {key}: {found.kind}: {found.detail}')
    if found.size > cfg.search_image_max_bytes:
        raise _too_large(f'image {image_id}', f'{cfg.search_image_max_bytes} bytes')
    return PhotoFile(key, found)


async def _query_vector(photo: Photo, box: Box | None) -> np.ndarray:
    """The PE crop vector of ``photo`` (cut to ``box`` when given), made by one engine call at the
    crop spec the indexed vectors were made with (curation stays PE whatever ``OP_CORE_ENCODER``
    says), L2-normalized."""
    plan = engine_inference.engine_plan(
        ['embed_crops'], has_boxes=True, crop_embed=crop_embed_spec()
    )
    whole = np.asarray([box or (0.0, 0.0, 1.0, 1.0)], np.float64)
    try:
        engine = await engine_inference.run(photo, plan, whole)
        engine.require('embed_crops')
    except EngineUnavailableError as exc:
        logger.warning('search_image_engine_unavailable', error=str(exc))
        raise rejection(
            503, 'image_encoder_unavailable', 'the image engine is busy or down'
        ) from exc
    except engine_inference.ImageRejectedError as exc:
        if exc.too_large:
            raise _too_large('picture', "the image engine's size limit") from exc
        if isinstance(photo, PhotoFile):
            # The request is valid; the stored file is what the engine cannot read.
            raise rejection(
                404, 'image_not_found', 'the stored file of this image cannot be decoded'
            ) from exc
        raise rejection(400, 'image_unreadable', str(exc)) from exc
    except UpstreamError as exc:
        logger.warning('search_image_encode_failed', error=str(exc))
        raise rejection(503, 'image_encoder_unavailable', 'the image engine failed') from exc
    vectors = np.asarray(engine.outputs[wire.CROP_EMBEDDINGS], np.float32)
    if vectors.ndim != 2 or len(vectors) != 1:
        raise rejection(400, 'bad_box', 'box is smaller than one pixel of this picture')
    normalized: np.ndarray = _l2_normalize(vectors)[0]
    return normalized


async def semantic_image_search(
    *,
    opensearch: Any,
    data: bytes | None,
    image_id: str | None,
    box: Box | None,
    page: int,
    page_size: int,
    target: SearchTarget = SearchTarget.ITEM,
    cluster_uid: str | None = None,
    tab: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    max_rank: int | None = None,
    min_blur_ratio: float | None = None,
    hide_near_duplicates: bool = False,
    min_score: float | None = None,
    include_test: bool = False,
    image_join: ImageJoin | None = None,
    item_filter: ItemFilter | None = None,
    space_key: str | None = None,
    fuse: Sequence[str] = (),
    config: CurationConfig | None = None,
    fields: RegionFields | None = None,
) -> dict[str, Any]:
    """Rank items (or, with ``target=box``, their boxes) by similarity to a picture.

    Exactly one of ``data`` (already size-checked bytes) and ``image_id`` names the picture. An
    encoder that cannot answer is 503 ``image_encoder_unavailable``, never an empty page.
    """
    if (data is None) == (image_id is None):
        raise rejection(400, 'invalid_request', 'send exactly one of image and image_id')
    cfg = config or get_curation_config()
    region_fields = fields or get_region_fields()

    photo: Photo = (
        await _stored_photo(opensearch, image_id, cfg)
        if image_id is not None
        else cast('bytes', data)
    )
    spaces = await resolve_search_spaces(target, space_key, fuse)
    for space in spaces:
        require_encoder(
            project=current_project().record.slug,
            space_key=space.space_key,
            target=space.target,
            space_build=space.encoder_build,
            served_build=crop_encoder_build(),
            status=422,
        )
    vector = await _query_vector(photo, box)

    async def vector_for(space: ResolvedSpace) -> QueryVector:
        return QueryVector(vector.tolist(), space.space_key)

    filter_clause = _filter_for(
        embedding=await item_write_fields(),
        item_filter=item_filter,
        tab=tab,
        cluster_uid=cluster_uid,
        date_from=date_from,
        date_to=date_to,
        max_rank=max_rank,
        min_blur_ratio=min_blur_ratio,
        hide_near_duplicates=hide_near_duplicates,
        include_test=include_test,
        image_join=image_join,
    )
    return await run_search(
        opensearch=opensearch,
        spaces=spaces,
        vector_for=vector_for,
        filter_clause=filter_clause,
        page=page,
        page_size=page_size,
        min_score=min_score,
        cfg=cfg,
        fields=region_fields,
        target=target,
    )
