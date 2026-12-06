"""A library photo's plate readings: read them, correct one, reject one, draw a missed one.

The readings are the text on the boxes of the photo's vehicle items (:mod:`src.db.repos.library_identity_text_reads`);
a person's act on one is a claim of the record (:mod:`src.services.curation.region_box_edits`), so a
person's text and a person's rejection are never overwritten by an automatic reading (the lock rule,
:mod:`src.clients.occ_locks`). Every function refuses with :class:`IdentityTextOffError` (400
``identity_text_off``) while the library's effective mode is ``off``: a library that turned plate
reading off shows and edits none.

The reads run inside the caller's ``project_tx``; a write runs its own transaction
(:func:`~src.services.record.human.run_one`) and the answer is read after it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.config.library_identity_text import VEHICLE_CLASSES
from src.config.project_context import current_project_id
from src.db.repos import library_identity_text_reads as reads
from src.db.session import project_tx
from src.domain.text_consensus import TEXT_CHOICE_AGREE
from src.domain.typed_plate_text import checked_text
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_organise import PhotoIdentityText
from src.schemas.curation.library_photo_identity_text import (
    IdentityTextReading,
    PhotoIdentityTextReadings,
)
from src.services.curation.identity_text_mode import IdentityTextOffError, project_mode
from src.services.curation.region_box_edits import add_box_builder, patch_builder
from src.services.record.human import run_one


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

WRITER: Final = 'human:library_identity_text'
WRITE_KIND: Final = 'region_edit'
HUMAN_SOURCE: Final = 'human'


class ReadingNotFoundError(LookupError):
    """The photo has no such vehicle item or live box (404 ``reading_not_found``)."""


class OutsideVehicleError(ValueError):
    """A drawn plate does not lie inside its vehicle (422 ``box_outside_vehicle``)."""


class VehicleNotFoundError(LookupError):
    """The photo has no vehicle item with that id (404 ``vehicle_not_found``)."""


async def require_on(session: AsyncSession, project: uuid.UUID) -> None:
    """Refuse while the library's effective mode is ``off``. Runs inside the caller's ``project_tx``.

    Raises:
        IdentityTextOffError: plate reading is off.
    """
    if await project_mode(session, project) == 'off':
        raise IdentityTextOffError('shown')


def _agreement(row: Mapping[str, Any]) -> str:
    if row['text_source'] == HUMAN_SOURCE:
        return 'single'
    if row['text_disagreement']:
        return 'disagree'
    return 'agree' if row['text_choice'] == TEXT_CHOICE_AGREE else 'single'


def reading_wire(row: Mapping[str, Any]) -> IdentityTextReading:
    """One stored box as a reading. A person's text has no tier, reader or second text."""
    person = row['text_source'] == HUMAN_SOURCE
    agreement = _agreement(row)
    texts = row['texts'] if agreement == 'disagree' else None
    return IdentityTextReading(
        vehicle_item=to_wire(row['crop_id']),
        box_id=row['box_id'],
        bbox_norm=[float(v) for v in row['bbox']],
        text=row['text'],
        tier=None if person else row['text_tier'],
        agreement=agreement,
        texts=texts,
        reader=None if person else row['text_reader'],
        source='person' if person else 'machine',
    )


async def read_readings(
    session: AsyncSession, project: uuid.UUID, image_id: str, photo_key: int
) -> PhotoIdentityTextReadings:
    """The photo's readings. Inside ``project_tx``.

    Raises:
        IdentityTextOffError: plate reading is off.
    """
    await require_on(session, project)
    rows = await reads.readings(session, project, photo_key)
    return PhotoIdentityTextReadings(image_id=image_id, readings=[reading_wire(r) for r in rows])


_FINISHED = frozenset({'done', 'skipped'})


async def photo_summary(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> PhotoIdentityText:
    """The one line of the info panel: the state of the photo's plate reading and its counts, never a
    text. Inside ``project_tx``; ``off`` while the library's effective mode is ``off``."""
    if await project_mode(session, project) == 'off':
        return PhotoIdentityText(state='off', count=0, to_check=0)
    count, to_check = await reads.summary(session, project, photo_key)
    if count:
        return PhotoIdentityText(state='done', count=count, to_check=to_check)
    ledger = await reads.ledger_states(session, photo_key)
    finished = all(
        ledger.get(k) in _FINISHED for k in ('identity_text_boxes', 'identity_text_read')
    )
    return PhotoIdentityText(state='none_found' if finished else 'pending', count=0, to_check=0)


def _crop(vehicle_item: str) -> uuid.UUID:
    try:
        return to_uuid(vehicle_item)
    except WireIdError as exc:
        raise VehicleNotFoundError(vehicle_item) from exc


async def _write(vehicle_item: str, params: Mapping[str, Any], make: Any) -> None:
    written = await run_one(
        current_project_id(),
        vehicle_item,
        kind=WRITE_KIND,
        created_by=WRITER,
        params=params,
        build_for=lambda _session, op_id: _built(make, op_id),
    )
    if written.status != 'written':
        raise ReadingNotFoundError(vehicle_item)


async def _built(make: Any, op_id: str) -> Any:
    return make(op_id)


async def correct(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    vehicle_item: str,
    box_id: str,
    text: str,
) -> None:
    """Set the plate's text to what the person typed (the claim ``box_text_set``).

    Raises:
        IdentityTextOffError: plate reading is off.
        TypedTextError: the text breaks the rules (``text_charset``, ``text_length``).
        ReadingNotFoundError: the photo's vehicle holds no such live box.
    """
    typed = checked_text(text)
    async with project_tx(session, project):
        await require_on(session, project)
        if not await reads.holds_box(session, project, photo_key, _crop(vehicle_item), box_id):
            raise ReadingNotFoundError(f'{vehicle_item}:{box_id}')
    await _write(
        vehicle_item,
        {'selected': 1, 'box_id': box_id},
        lambda op_id: patch_builder(
            box_id, state=None, text=typed, expected_revision=None, op_id=op_id
        ),
    )


async def reject(
    session: AsyncSession, project: uuid.UUID, photo_key: int, vehicle_item: str, box_id: str
) -> None:
    """Say the box is not a plate (the claim ``box_state_set`` ``rejected``): the reading goes, and
    the box is never made again by a later pass.

    Raises:
        IdentityTextOffError: plate reading is off.
        ReadingNotFoundError: the photo's vehicle holds no such live box.
    """
    async with project_tx(session, project):
        await require_on(session, project)
        if not await reads.holds_box(session, project, photo_key, _crop(vehicle_item), box_id):
            raise ReadingNotFoundError(f'{vehicle_item}:{box_id}')
    await _write(
        vehicle_item,
        {'selected': 1, 'box_id': box_id},
        lambda op_id: patch_builder(
            box_id, state='rejected', text=None, expected_revision=None, op_id=op_id
        ),
    )


def _inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    return (
        outer[0] <= inner[0] < inner[2] <= outer[2] and outer[1] <= inner[1] < inner[3] <= outer[3]
    )


async def draw(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    bbox_norm: Sequence[float],
    text: str,
) -> None:
    """Add a plate the detector missed, with its text (the claim ``box_created``). The vehicle is the
    smallest vehicle of the photo the box lies inside: a person draws on the picture and never names a
    vehicle, and a vehicle with no reading yet is the case this serves.

    Raises:
        IdentityTextOffError: plate reading is off.
        TypedTextError: the text breaks the rules.
        OutsideVehicleError: the box lies inside no vehicle of the photo.
    """
    typed = checked_text(text)
    async with project_tx(session, project):
        await require_on(session, project)
        vehicles = await reads.vehicles_of_photo(session, project, photo_key, VEHICLE_CLASSES)
    holder = next((crop for crop, box in vehicles if _inside(bbox_norm, box)), None)
    if holder is None:
        raise OutsideVehicleError('the plate does not lie inside a vehicle of the photo')
    await _write(
        to_wire(holder),
        {'selected': 1, 'drawn': 1},
        lambda op_id: add_box_builder(bbox_norm, text=typed, op_id=op_id),
    )


__all__ = [
    'OutsideVehicleError',
    'ReadingNotFoundError',
    'VehicleNotFoundError',
    'correct',
    'draw',
    'photo_summary',
    'read_readings',
    'reading_wire',
    'reject',
    'require_on',
]
