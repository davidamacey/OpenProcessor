"""Cohort images, region records and the record reads behind the region evaluator.

Turns an item's boxes into scoreable :class:`RegionRecord` rows and reads them for a ground-truth
cohort through a :class:`RegionSource` (the seam a test fake plugs into).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.config.region_rejection import REJECT_REASON_SANITY_PREFIX
from src.config.region_state import RegionStatus
from src.db.repos.region_eval_reads import frames_by_set, item_records_of_photos
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.services.curation.region_eval_geometry import Box, as_box


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import BoxRecord, ItemRecord


NO_STATUS = '(none)'
NO_DETECTOR = '(none)'
READ_ISOLATION = 'REPEATABLE READ'


@dataclass
class CohortImage:
    """One ground-truth frame. ``key`` is the local path the dataset is read from."""

    key: str
    server_path: str
    gt: list[Box]
    split: str = ''
    image_id: str | None = None

    @property
    def positive(self) -> bool:
        return bool(self.gt)


@dataclass
class RegionRecord:
    crop_id: str
    status: str
    detector: str
    score: float | None
    box: Box | None  # source frame; None when the item carries no region box


def normalize_status(raw: Any) -> str:
    if raw is None or raw == '':
        return NO_STATUS
    return str(raw.value if isinstance(raw, RegionStatus) else raw)


# Per-box ``state`` -> the RegionStatus-shaped vocabulary this
# evaluator has always scored against. ``proposed`` (awaiting verification)
# is treated as a pending value, same as the item-level pending statuses.
_BOX_STATE_TO_STATUS: dict[str, str] = {
    'accepted': RegionStatus.DETECTED.value,
    'rejected': RegionStatus.VERIFY_REJECTED.value,
    RegionStatus.FALSE_POSITIVE.value: RegionStatus.FALSE_POSITIVE.value,
    'proposed': RegionStatus.PENDING_VERIFICATION.value,
}


def _box_status(box: BoxRecord) -> str:
    """The status a box is scored under. A box a sanity gate rejected
    (``sanity_reject:<why>``) is an item-level ``detection_failed``, not a
    verifier ``verify_rejected`` -- the two are different failures."""
    if box.state == 'rejected' and (box.rejection_reason or '').startswith(
        REJECT_REASON_SANITY_PREFIX
    ):
        return RegionStatus.DETECTION_FAILED.value
    return _BOX_STATE_TO_STATUS.get(box.state, box.state)


def region_records(record: ItemRecord) -> list[RegionRecord]:
    """One :class:`RegionRecord` per live box of the item.

    An item with no boxes at all (still pending, or a terminal box-less
    status like ``no_region_visible`` / ``detection_failed``) falls back to
    a single box-less record built from the item's ``region_status`` -- the
    only case where a region status exists without any box.
    """
    crop_id = to_wire(record.crop_id)
    if not record.boxes:
        return [
            RegionRecord(
                crop_id=crop_id,
                status=normalize_status(record.state.region_status),
                detector=NO_DETECTOR,
                score=None,
                box=None,
            )
        ]
    return [
        RegionRecord(
            crop_id=crop_id,
            status=_box_status(b),
            detector=str(b.detector or NO_DETECTOR),
            score=b.score,
            box=as_box(list(b.bbox)),
        )
        for b in record.boxes
    ]


class RegionSource(Protocol):
    async def regions_for(self, cohort: list[CohortImage]) -> dict[str, list[RegionRecord]]:
        """Fill ``image_id`` of every cohort frame the project holds (by its id, else by its stored
        path) and return every item on those frames as region records keyed by ``image_id``."""
        ...


class DbRegionSource:
    """The record behind a project: three statements in one read-only snapshot, however large the
    cohort (the frames, their items, the item records per chunk)."""

    def __init__(self, session: AsyncSession, project_id: uuid.UUID) -> None:
        self._session = session
        self._project_id = project_id

    async def regions_for(self, cohort: list[CohortImage]) -> dict[str, list[RegionRecord]]:
        ids = _wanted_ids(cohort)
        paths = sorted({c.server_path for c in cohort if not c.image_id})
        async with project_tx(self._session, self._project_id) as session:
            await session.connection(
                execution_options={'isolation_level': READ_ISOLATION, 'postgresql_readonly': True}
            )
            frames = await frames_by_set(
                session, self._project_id, image_ids=sorted(ids), storage_keys=paths
            )
            records = await item_records_of_photos(
                session, self._project_id, [f.photo_key for f in frames]
            )
        by_path = {f.storage_key: to_wire(f.image_id) for f in frames}
        for c in cohort:
            if c.image_id:
                c.image_id = _normal(c.image_id)
            else:
                c.image_id = by_path.get(c.server_path)
        out: dict[str, list[RegionRecord]] = defaultdict(list)
        for record in records:
            out[to_wire(record.image_id)].extend(region_records(record))
        return dict(out)


def _normal(image_id: str) -> str:
    """The wire form of a given id; one that is not an id stays as given and matches nothing."""
    try:
        return to_wire(to_uuid(image_id.replace('-', '').lower()))
    except WireIdError:
        return image_id


def _wanted_ids(cohort: list[CohortImage]) -> set[uuid.UUID]:
    wanted: set[uuid.UUID] = set()
    for c in cohort:
        if not c.image_id:
            continue
        try:
            wanted.add(to_uuid(_normal(c.image_id)))
        except WireIdError:
            continue
    return wanted
