"""The ``/query/image`` and ``/query/stats`` routes of the inference API, answered from ``core``.

The answers keep the shapes of the five former indexes (``visual_search_global`` to
``visual_search_ocr``): a photo is a global document, its items of the vehicle or person
category are vehicle and person documents, its faces and its whole-photo text lines are face and
OCR documents. Counts come from summary views and key indexes, sizes from the catalogue
(the kept counters of ``project_data_sizes``: the logical size of the project's rows, exact as the
rows change; index bytes are added only for the vector tables, which the project owns alone; the
item rows and item vectors are shared by vehicles and people in proportion to their items), never
from a scan.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.config.project_context import current_project_id
from src.db.repos import core_reads as reads, project_sizes, vector_search
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.object_classes import DetectionCategory, category_of_name
from src.domain.wire_ids import public_image_id
from src.schemas.query import (
    AllIndexStatsResponse,
    DeleteImageResponse,
    ImageQueryResponse,
    IndexStats,
    StoredImageMetadata,
)
from src.services import core_erase
from src.services.core_search import image_path_of
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library.exclusion_filters import view_filter


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

#: The five names the stats answer keeps (the core wire keys of the retired per-category indexes).
GLOBAL, VEHICLES, PEOPLE, FACES, OCR = (
    'visual_search_global',
    'visual_search_vehicles',
    'visual_search_people',
    'visual_search_faces',
    'visual_search_ocr',
)


def format_bytes(size_bytes: int) -> str:
    """Convert bytes to human-readable format."""
    size: float = float(size_bytes)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if abs(size) < 1024.0:
            return f'{size:.1f} {unit}'
        size /= 1024.0
    return f'{size:.1f} PB'


def _category_counts(classes: list[str | None]) -> tuple[int, int]:
    """(vehicles, people) among the class names of a photo's items."""
    categories = [category_of_name(c) for c in classes]
    return (
        categories.count(DetectionCategory.VEHICLE),
        categories.count(DetectionCategory.PERSON),
    )


def _not_found(image_id: str) -> ImageQueryResponse:
    return ImageQueryResponse(
        status='not_found', image_id=image_id, error=f'Image {image_id} not found in core'
    )


def _metadata(photo: reads.PhotoRow) -> StoredImageMetadata:
    return StoredImageMetadata(
        image_id=public_image_id(photo.source_identifier, photo.image_id),
        image_path=image_path_of(photo),
        width=photo.width,
        height=photo.height,
        indexed_at=photo.created_at.isoformat(),
        imohash=photo.imohash.hex(),
        file_size_bytes=photo.size_bytes,
    )


async def image_data(
    session: AsyncSession, image_id: str, *, include_embedding: bool
) -> ImageQueryResponse:
    """The stored data and the counts of one photo (``not_found`` when ``core`` holds none)."""
    project = current_project_id()
    space = await embedding_space(Target.FRAME) if include_embedding else None
    async with project_tx(session, project):
        key = await reads.photo_key_of(session, project, image_id)
        if key is None:
            return _not_found(image_id)
        photo = (await reads.photos_by_keys(session, project, [key])).get(key)
        if photo is None:
            return _not_found(image_id)
        counts = await reads.image_counts(session, key)
        stored = (
            await vector_search.stored_vector(session, space.vector_table, key)
            if space is not None
            else None
        )
    vehicles, people = _category_counts(counts.item_classes)
    faces = counts.faces if faces_enabled() else 0
    indexed_in = ['global']
    indexed_in += [name for name, n in (('vehicles', vehicles), ('people', people)) if n > 0]
    indexed_in += ['faces'] if faces > 0 else []
    indexed_in += ['ocr'] if counts.text_lines > 0 else []
    return ImageQueryResponse(
        status='success',
        image_id=image_id,
        metadata=_metadata(photo),
        indexed_in=indexed_in,
        num_detections=vehicles + people,
        num_faces=faces,
        num_vehicle_detections=vehicles,
        num_person_detections=people,
        has_ocr=counts.text_lines > 0,
        global_embedding=None if stored is None else json.loads(stored),
    )


async def _sizes(session: AsyncSession, project: uuid.UUID) -> tuple[int, int, int, int]:
    """Bytes of the frame vectors, of the item rows with their vectors, of the face vectors and of the
    text lines: the kept row sizes, plus the index bytes of the vector tables the project owns."""
    tables = {
        target: (await embedding_space(target)).vector_table
        for target in (Target.FRAME, Target.ITEM, Target.FACE)
    }
    kinds = {target: table.removeprefix('vec.') for target, table in tables.items()}
    kept = await project_sizes.sizes_of(
        session, project, [*kinds.values(), *project_sizes.SHARED_KEYS]
    )
    index = await project_sizes.index_bytes(session, list(tables.values()))

    def vectors(target: Target) -> int:
        return kept[kinds[target]].bytes + index[tables[target]]

    return (
        vectors(Target.FRAME),
        vectors(Target.ITEM) + kept['items'].bytes,
        vectors(Target.FACE),
        kept['text_lines'].bytes,
    )


async def index_stats(session: AsyncSession) -> AllIndexStatsResponse:
    """One entry per former index: its document count and its size from the kept counters."""
    project = current_project_id()
    async with project_tx(session, project):
        view = await view_filter(session, project)
        totals = await reads.stats_counts(session, project, view.left_out, view.params)
        by_class = await reads.item_counts_by_class(session, project, view.left_out, view.params)
        frame_b, item_b, face_b, ocr_b = await _sizes(session, project)
    vehicles = sum(
        n for c, n in by_class.items() if category_of_name(c) is DetectionCategory.VEHICLE
    )
    people = sum(n for c, n in by_class.items() if category_of_name(c) is DetectionCategory.PERSON)
    items = sum(by_class.values())
    rows = [
        (GLOBAL, totals.photos, frame_b),
        (VEHICLES, vehicles, item_b * vehicles // items if items else 0),
        (PEOPLE, people, item_b * people // items if items else 0),
        (FACES, totals.faces, face_b),
        (OCR, totals.ocr_images, ocr_b),
    ]
    return AllIndexStatsResponse(
        status='success',
        indexes=[
            IndexStats(
                name=name, doc_count=n, size_bytes=size, size_human=format_bytes(size), exists=True
            )
            for name, n, size in rows
        ],
        total_documents=sum(n for _name, n, _size in rows),
        total_size_bytes=sum(size for _name, _n, size in rows),
        total_size_human=format_bytes(sum(size for _name, _n, size in rows)),
    )


async def delete_image(session: AsyncSession, image_id: str) -> DeleteImageResponse:
    """Erase one photo of ``core`` with everything it holds. An id ``core`` does not hold deletes
    nothing and answers ``success``, as the old delete did for a missing document."""
    project = current_project_id()
    async with project_tx(session, project):
        key = await reads.photo_key_of(session, project, image_id)
        counts = None if key is None else await reads.image_counts(session, key)
    if key is None or counts is None:
        return DeleteImageResponse(status='success', image_id=image_id)
    vehicles, people = _category_counts(counts.item_classes)
    result = await core_erase.erase_photo(session, project, key)
    if result.n_photos == 0:
        return DeleteImageResponse(status='success', image_id=image_id)
    held = [
        ('global', 1),
        ('vehicles', vehicles),
        ('people', people),
        ('faces', counts.faces),
        ('ocr', 1 if counts.text_lines else 0),
    ]
    return DeleteImageResponse(
        status='success',
        image_id=image_id,
        deleted_from=[name for name, n in held if n > 0],
        total_deleted=sum(n for _name, n in held),
    )
