"""Query-by-picture semantic search: ``POST /curation/projects/{project}/search/image``.

The picture goes to the frame engine once, with the optional normalized ``box`` (the whole
picture when none), and comes back as one PE-Core **image** tower vector made with the *crop*
preprocessing -- the one the indexed item and box vectors were made with -- then ranked by the
same filtered vector search the text and similar searches use. Nothing is written: not to disk,
not to the database.

The picture is either the uploaded bytes or an image already in the bound project (``image_id``:
its stored key, sent to the engine as a file key).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.clients.pe_encoder import _l2_normalize
from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.config import CurationConfig, get_curation_config
from src.config.project_context import current_project, current_project_id
from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.core.logging import get_logger
from src.db.repos.vectors import vector_literal
from src.db.session import project_tx
from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.embedding_spaces import Target, require_encoder
from src.schemas.curation.config_common import error_body
from src.schemas.curation.search_target import SearchTarget
from src.services import engine_inference
from src.services.curation.image_serving import find_photo
from src.services.curation.ingest_gpu_decode import crop_embed_spec
from src.services.curation.semantic_search import lookup, prepare_filter, search_where
from src.services.curation.semantic_search_run import QueryVector, resolve_search_spaces, run_search
from src.services.embedding_spaces.encoder_guard import bound_remedy, served_build_for
from src.services.library.encoder_choice import project_encoder
from src.services.rejections import rejection
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.embedding_spaces import ResolvedSpace
    from src.domain.item_filter import ItemFilter
    from src.services.core_encoder import CoreEncoder

logger = get_logger(__name__)

ENCODER_RETRY_AFTER_S = 5
"""Sent when the engine cannot take the picture now; the web client asks again after it."""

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


async def _stored_photo(
    session: AsyncSession, project_id: uuid.UUID, image_id: str, cfg: CurationConfig
) -> PhotoFile:
    """The file of project image ``image_id`` for the engine to read: the photo row of the bound
    project (a photo another project holds is a 404), its stored key, fingerprinted by the front
    when the row has no content hash yet."""
    try:
        source = await find_photo(session, project_id, image_id)
    except RequestRejectedError as exc:
        raise rejection(404, 'image_not_found', f"no image '{image_id}' in this project") from exc
    if source.size_bytes > cfg.search_image_max_bytes:
        raise _too_large(f'image {image_id}', f'{cfg.search_image_max_bytes} bytes')
    if source.content_sha256 is not None:
        return PhotoFile(
            source.storage_key,
            ContentRef(source.size_bytes, source.imohash, source.content_sha256),
        )
    (found,) = await get_photo_path_client().fingerprint([source.storage_key])
    if isinstance(found, PhotoPathError):
        if found.kind in {'not_found', 'not_readable'}:
            raise rejection(404, 'image_not_found', f"image '{image_id}' has no readable file")
        raise PhotoPathCallError(
            f'fingerprint of {source.storage_key}: {found.kind}: {found.detail}'
        )
    if found.size > cfg.search_image_max_bytes:
        raise _too_large(f'image {image_id}', f'{cfg.search_image_max_bytes} bytes')
    return PhotoFile(source.storage_key, found)


def require_crop_encoder(spaces: Sequence[ResolvedSpace], encoder: CoreEncoder | None) -> None:
    """Refuse (422) a picture query against a space the bound project's crop encoder did not make:
    a workspace's is PE (``encoder`` ``None``), a library's is its chosen ``encoder``. A library in
    the middle of a switch is refused with the re-embed sentence until the switch finishes."""
    slug = current_project().record.slug
    library = encoder is not None
    for space in spaces:
        require_encoder(
            project=slug,
            space_key=space.space_key,
            target=space.target,
            space_build=space.encoder_build,
            served_build=served_build_for(Target.ITEM, encoder),
            status=422,
            remedy=bound_remedy(slug, library=library),
        )


async def _query_vector(photo: Photo, box: Box | None, encoder: CoreEncoder | None) -> np.ndarray:
    """The crop vector of ``photo`` (cut to ``box`` when given), made by one engine call at the
    crop spec the indexed vectors were made with (a workspace's PE, a library's chosen
    ``encoder``), L2-normalized."""
    plan = engine_inference.engine_plan(
        ['embed_crops'], has_boxes=True, crop_embed=crop_embed_spec(encoder)
    )
    whole = np.asarray([box or (0.0, 0.0, 1.0, 1.0)], np.float64)
    try:
        engine = await engine_inference.run_for_person(photo, plan, whole)
        engine.require('embed_crops')
    except EngineUnavailableError as exc:
        logger.warning('search_image_engine_unavailable', error=str(exc))
        raise RequestRejectedError(
            503,
            error_body(
                'image_encoder_unavailable',
                'The photo engine is busy or still getting ready. Try again in a moment.',
            ),
            headers={'Retry-After': str(ENCODER_RETRY_AFTER_S)},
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
    vectors = np.asarray(engine.outputs[engine_out.CROP_EMBEDDINGS], np.float32)
    if vectors.ndim != 2 or len(vectors) != 1:
        raise rejection(400, 'bad_box', 'box is smaller than one pixel of this picture')
    normalized: np.ndarray = _l2_normalize(vectors)[0]
    return normalized


async def semantic_image_search(
    *,
    session: AsyncSession,
    data: bytes | None,
    image_id: str | None,
    box: Box | None,
    page: int,
    page_size: int,
    target: SearchTarget = SearchTarget.ITEM,
    cluster_uid: uuid.UUID | None = None,
    tab: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_blur_ratio: float | None = None,
    hide_near_duplicates: bool = False,
    min_score: float | None = None,
    include_test: bool = False,
    item_filter: ItemFilter | None = None,
    space_key: str | None = None,
    fuse: Sequence[str] = (),
    config: CurationConfig | None = None,
) -> dict[str, Any]:
    """Rank items (or, with ``target=box``, their boxes) by similarity to a picture.

    Exactly one of ``data`` (already size-checked bytes) and ``image_id`` names the picture. An
    encoder that cannot answer is 503 ``image_encoder_unavailable``, never an empty page. The
    transaction opens after the engine answered.
    """
    if (data is None) == (image_id is None):
        raise rejection(400, 'invalid_request', 'send exactly one of image and image_id')
    cfg = config or get_curation_config()
    project_id = current_project_id()
    flt = prepare_filter(
        item_filter,
        tab=tab,
        cluster_uid=cluster_uid,
        date_from=date_from,
        date_to=date_to,
        min_blur_ratio=min_blur_ratio,
        hide_near_duplicates=hide_near_duplicates,
        include_test=include_test,
    )
    photo: Photo = (
        await _stored_photo(session, project_id, image_id, cfg)
        if image_id is not None
        else cast('bytes', data)
    )
    spaces = await resolve_search_spaces(target, space_key, fuse)
    encoder = await project_encoder()
    require_crop_encoder(spaces, encoder)
    literal = vector_literal((await _query_vector(photo, box, encoder)).tolist())
    vectors = {s.space_key: QueryVector(literal, s.space_key) for s in spaces}
    async with project_tx(session, project_id):
        where = await search_where(session, project_id, flt)
        return await run_search(
            session,
            project_id,
            spaces=spaces,
            vector_for=lookup(vectors),
            where=where,
            page=page,
            page_size=page_size,
            min_score=min_score,
            target=target,
        )
