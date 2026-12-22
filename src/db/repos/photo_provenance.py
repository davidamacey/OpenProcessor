"""Where an imported or combined photo came from (15a section 2.1, ``photo_provenance``).

One row per photo and source. An import writes kind ``import`` (``import_id`` set) and a combine
kind ``combine`` (the origin project's slug and the origin photo's wire id). Every function takes a
session inside ``project_tx`` and never commits.

The reads are keyed by what the indexes lead with: an import's rows by the partial
``ix_photo_provenance_import_id`` (a ledger resume and an undo walk them), and the rows of given
photos by ``uq_photo_provenance_source`` (leads with ``photo_key``: the combine copy's duplicate
check and the item wire). No read leads with the origin columns: a combine finds the target photo by
its content-derived ``image_id`` first (``photos`` unique key) and then its provenance by key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import Select, delete, exists, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.photos import Photo, PhotoProvenance
from src.db.params import chunked_rows
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE = 1000


@dataclass(frozen=True)
class NewProvenance:
    """One photo's source. ``origin_image_id`` is a wire id."""

    photo_key: int
    kind: str
    import_id: uuid.UUID | None = None
    combine_job_id: uuid.UUID | None = None
    dataset_split: str | None = None
    source_stem: str | None = None
    stratum: str | None = None
    hard_negative: bool = False
    label_state: str | None = None
    negative_for: tuple[str, ...] = ()
    """Class names (class identity is the name)."""
    origin_project_slug: str | None = None
    origin_image_id: str | None = None
    origin_t_s: float | None = None
    """Where in the origin video a copied still was taken, in seconds; ``None`` for a photo."""


def _values(project_id: uuid.UUID, row: NewProvenance) -> dict[str, object]:
    return {
        'photo_key': row.photo_key,
        'project_id': project_id,
        'kind': row.kind,
        'import_id': row.import_id,
        'combine_job_id': row.combine_job_id,
        'dataset_split': row.dataset_split,
        'source_stem': row.source_stem,
        'stratum': row.stratum,
        'hard_negative': row.hard_negative,
        'label_state': row.label_state,
        'negative_for': list(row.negative_for),
        'origin_project_slug': row.origin_project_slug,
        'origin_image_id': None if row.origin_image_id is None else to_uuid(row.origin_image_id),
        'origin_t_s': row.origin_t_s,
    }


async def insert_provenance(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[NewProvenance]
) -> int:
    """Store the rows; a row of the same photo and source already there is left as it was (a chunk
    replayed after a crash writes nothing twice). Returns the number stored now."""
    stored = 0
    for chunk in chunked_rows([_values(project_id, r) for r in rows]):
        result = await session.execute(
            pg_insert(PhotoProvenance)
            .values(chunk)
            .on_conflict_do_nothing()
            .returning(PhotoProvenance.provenance_key)
        )
        stored += len(result.all())
    return stored


async def photos_only_of_origins(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    run_tag: str,
    origin_image_ids: Sequence[uuid.UUID],
) -> list[int]:
    """The photos among ``photo_keys`` that ingest run ``run_tag`` wrote and that no provenance row
    names anything but ``origin_image_ids`` (``pk_photos``, the provenance rows by photo)."""
    another = exists().where(
        PhotoProvenance.project_id == project_id,
        PhotoProvenance.photo_key == Photo.photo_key,
        or_(
            PhotoProvenance.origin_image_id.is_(None),
            ~any_of(PhotoProvenance.origin_image_id, list(origin_image_ids)),
        ),
    )
    found = await session.execute(
        select(Photo.photo_key).where(
            Photo.project_id == project_id,
            any_of(Photo.photo_key, list(photo_keys)),
            Photo.ingest_run_tag == run_tag,
            ~another,
        )
    )
    return [r.photo_key for r in found]


def import_provenance_statement(
    project_id: uuid.UUID, import_id: uuid.UUID, after_provenance_key: int, limit: int = PAGE
) -> Select[*tuple[Any, ...]]:
    """The next page of an import's rows by ``provenance_key``: ``ix_photo_provenance_import_id``."""
    return (
        select(
            PhotoProvenance.provenance_key,
            PhotoProvenance.photo_key,
            PhotoProvenance.dataset_split,
            PhotoProvenance.label_state,
            PhotoProvenance.hard_negative,
        )
        .where(
            PhotoProvenance.project_id == project_id,
            PhotoProvenance.import_id == import_id,
            PhotoProvenance.provenance_key > after_provenance_key,
        )
        .order_by(PhotoProvenance.provenance_key)
        .limit(limit)
    )


def provenance_of_photos_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int], *, kinds: tuple[str, ...]
) -> Select[*tuple[Any, ...]]:
    """The rows of the given ``kinds`` of the photos, by set: ``uq_photo_provenance_source``
    (``photo_key`` leads). ``kinds`` is keyword-only and a tuple: a bare string would be read as a
    list of characters."""
    if isinstance(kinds, str) or not kinds:
        raise TypeError(f'kinds is a non-empty tuple of kind names, got {kinds!r}')
    return (
        select(
            PhotoProvenance.photo_key,
            PhotoProvenance.kind,
            PhotoProvenance.import_id,
            PhotoProvenance.combine_job_id,
            PhotoProvenance.origin_project_slug,
            PhotoProvenance.origin_image_id,
            PhotoProvenance.dataset_split,
            PhotoProvenance.label_state,
            PhotoProvenance.negative_for,
        )
        .where(
            PhotoProvenance.project_id == project_id,
            any_of(PhotoProvenance.photo_key, sorted(set(photo_keys))),
            PhotoProvenance.kind.in_(kinds),
        )
        .order_by(PhotoProvenance.photo_key, PhotoProvenance.provenance_key)
    )


def item_wire_provenance_statement(photo_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """What the item wire serves of the photos' sources, by set: ``uq_photo_provenance_source``
    (``photo_key`` leads). Inside ``project_tx``, so row-level security adds the project."""
    return (
        select(
            PhotoProvenance.photo_key,
            PhotoProvenance.kind,
            PhotoProvenance.origin_project_slug,
            PhotoProvenance.origin_image_id,
            PhotoProvenance.origin_t_s,
            PhotoProvenance.dataset_split,
            PhotoProvenance.label_state,
        )
        .where(any_of(PhotoProvenance.photo_key, sorted(set(photo_keys))))
        .order_by(PhotoProvenance.photo_key, PhotoProvenance.provenance_key)
    )


async def combined_origins(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[tuple[int, str, str], uuid.UUID | None]:
    """The job that wrote each combine row of the photos, by ``(photo_key, origin slug, origin image
    id)``: what tells a photo this job already copied from one another job copied, and both from a
    duplicate of another source's (the copy's check)."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        provenance_of_photos_statement(project_id, photo_keys, kinds=('combine',))
    )
    return {
        (r.photo_key, r.origin_project_slug, to_wire(r.origin_image_id)): r.combine_job_id
        for r in rows
        if r.origin_project_slug is not None and r.origin_image_id is not None
    }


async def delete_import_provenance(
    session: AsyncSession, project_id: uuid.UUID, import_id: uuid.UUID
) -> int:
    """Undo of an import: its rows go, the photos stay (a person may have claimed their items)."""
    result = await session.execute(
        delete(PhotoProvenance).where(
            PhotoProvenance.project_id == project_id, PhotoProvenance.import_id == import_id
        )
    )
    return rows_affected(result)
