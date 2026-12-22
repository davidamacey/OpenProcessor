"""``GET {L}/photos/{image_id}``: everything the info panel shows about one photo.

The photo is loaded by its key, one statement per concern (:mod:`src.db.repos.library_photo_reads`).
The time and position are the effective ones (the fold of the photo's claims over the file's reading,
``photo_state``) laid over the capture row: ``capture.time_source`` and ``capture.offset_source`` say
whether the value came from the file or from a person. A position is served only as the project's
``location_policy`` allows. The value read from the file beside a corrected one is served by the
metadata route of lane L-M2.
"""

from __future__ import annotations

import dataclasses
import posixpath
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import project_api_base
from src.db.repos import library_photo_reads as reads
from src.db.repos.near_dup import photo_groups
from src.db.repos.person_details import birth_dates_by_person_id
from src.db.repos.photo_reads import analyser_names
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata, serial_suffix
from src.domain.country_names import country_name
from src.domain.derived_keys import cache_key
from src.domain.fold_photo import CORRECTED_TIME_SOURCE
from src.domain.location_policy import apply_location_policy, serves_places, serves_towns
from src.domain.motion_photo import motion_note
from src.domain.person_age import age_on
from src.domain.phone_words import HDR_KIND_WORDS, HdrKind
from src.domain.place_keys import point_key
from src.domain.points_of_interest import near_label
from src.domain.text_read_words import failed_sentence
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_organise import (
    CaptureLocationWire,
    CaptureWire,
    ObjectCount,
    PlaceRef,
    PlaceWire,
)
from src.schemas.curation.library_photo_detail import (
    AlbumRef,
    PhotoAnnotations,
    PhotoDetail,
    PhotoFaceWire,
    PhotoFileWire,
    PhotoMotion,
    PhotoPersonWire,
    PhotoSignalWire,
    PhotoText,
)
from src.services.accounts import locked_access
from src.services.curation.image_facts import file_url, preview_url, stored_file_name
from src.services.library.captions import served_caption
from src.services.library.exclusions import reasons_for_photo
from src.services.library.photo_text import info_text
from src.services.library.plate_readings import photo_summary
from src.services.library.viewer_facts import faces_are_shown, focus_of, levels_of
from src.services.library.viewer_quality import quality_of, wire_facts
from src.services.phone.hints import served_hints
from src.services.privacy.redact_boxes import redact_for_photos, surface_styles


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_SIGNALS: Final = ('sharpness', 'exposure')
_PERSON_STATES: Final = frozenset({'assigned', 'confirmed'})
_FORWARD_SLASHES: Final = str.maketrans('\\', '/')


def stored_folder(source_identifier: str | None, storage_key: str) -> str:
    """The folder part of the name :func:`stored_file_name` shows (empty when the name has none)."""
    return posixpath.dirname((source_identifier or storage_key).translate(_FORWARD_SLASHES))


def _iso(value: Any) -> str | None:
    return None if value is None else value.isoformat()


def _location(row: Mapping[str, Any], policy: str) -> CaptureLocationWire | None:
    """The effective position as ``policy`` serves it, with the file's fix details when the
    position is the file's own."""
    if row['lat'] is None or row['lon'] is None:
        return None
    from_file = row['location_source'] == 'exif'
    fix = CaptureLocation(
        latitude=row['lat'],
        longitude=row['lon'],
        altitude_m=row['altitude_m'] if from_file else None,
        accuracy_m=row['location_accuracy_m'] if from_file else None,
        heading_deg=row['heading_deg'] if from_file else None,
        speed_mps=row['gps_speed_mps'] if from_file else None,
        direction_ref=row['gps_direction_ref'] if from_file else None,
        datum=row['gps_datum'] if from_file else None,
    )
    kept = apply_location_policy(CaptureMetadata(exif_status='ok', location=fix), policy).location
    return None if kept is None else CaptureLocationWire(**dataclasses.asdict(kept))


def _offset_source(row: Mapping[str, Any], *, corrected: bool, offset: int | None) -> str:
    """Whence the offset came: nothing without one, a person for a corrected time, else the file's."""
    if offset is None:
        return 'none'
    return CORRECTED_TIME_SOURCE if corrected else (row['read_offset_source'] or 'none')


def effective_capture(row: Mapping[str, Any], policy: str, parser: str | None) -> CaptureWire:
    """The wire capture: the file's reading overlaid by the photo's folded time and position."""
    local, utc = row['taken_local'], row['taken_utc']
    corrected = local is not None and row['time_source'] == CORRECTED_TIME_SOURCE
    offset = None if local is None or utc is None else int((local - utc).total_seconds() // 60)
    serial = row['camera_serial']
    return CaptureWire(
        exif_status=row['exif_status'] or 'unknown',
        parser=parser,
        taken_local=_iso(local),
        taken_utc=_iso(utc),
        offset_minutes=offset,
        time_source=(row['time_source'] or 'none') if local is not None else 'none',
        offset_source=_offset_source(row, corrected=corrected, offset=offset),
        time_precision='second' if corrected else row['time_precision'],
        camera_make=row['camera_make'],
        camera_model=row['camera_model'],
        lens_model=row['lens_model'],
        focal_length_mm=row['focal_length_mm'],
        focal_length_35mm=row['focal_length_35mm'],
        orientation=row['orientation'],
        location=_location(row, policy),
        has_location=bool(row['has_location']) or row['lat'] is not None,
        serial_suffix=serial_suffix(serial),
        software=row['software'],
        title=row['read_title'],
        caption=row['read_caption'],
        keywords_read=list(row['keywords_read'] or []),
    )


async def place_of(session: AsyncSession, photo_key: int, policy: str) -> PlaceWire | None:
    """Where the photo was taken, level by level, from its ``photo_places`` row (``None`` when it has
    none). The country is named from the GeoNames country names; a first-level name needs the town
    (``geonames_id``), so a coarse place shows the code. A landmark within 100 m (``point_gers_id``, under the
    ``store`` policy only) is the ``point`` and puts "Near <name>" in front of the label; a point the
    loaded data set no longer holds is not named.

    ``policy`` is the project's location policy now: a stored row can be finer than it until the purge has run, so
    a town and a landmark are served under ``store`` only and nothing under ``drop``."""
    if not serves_places(policy):
        return None
    row = await reads.place_row(session, photo_key)
    if row is None:
        return None
    code, admin1, locality = row['country_code'], row['admin1'], row['locality']
    country = None if code is None else PlaceRef(key=f'country:{code}', name=country_name(code))
    first = (
        None
        if code is None or admin1 is None
        else PlaceRef(key=f'admin1:{code}.{admin1}', name=row['admin1_name'] or admin1)
    )
    town = (
        None
        if not serves_towns(policy) or row['geonames_id'] is None or locality is None
        else PlaceRef(key=f'locality:{row["geonames_id"]}', name=locality)
    )
    label = ', '.join(p.name for p in (town or first, country) if p is not None)
    landmark = (
        None
        if not serves_towns(policy) or row['point_gers_id'] is None or row['point_name'] is None
        else PlaceRef(key=point_key(row['point_gers_id']), name=row['point_name'])
    )
    if landmark is not None:
        label = near_label(landmark.name, label)
    return PlaceWire(country=country, admin1=first, locality=town, point=landmark, label=label)


_FORMAT_WORDS: Final = {'JPG': 'JPEG', 'HEIF': 'HEIC'}


def file_format(name: str) -> str:
    """The kind of a file in words: its suffix upper case, ``JPEG`` for ``.jpg`` and ``HEIC`` for
    ``.heif``; empty when the name has no suffix. A camera RAW shows its own suffix (``CR2``)."""
    suffix = posixpath.splitext(name)[1].removeprefix('.').upper()
    return _FORMAT_WORDS.get(suffix, suffix)


def _files(image_id: str, files: Sequence[tuple[str, str, int]]) -> list[PhotoFileWire]:
    base = f'{project_api_base()}/library/photos/{image_id}/files'
    per_role: dict[str, int] = {}
    for role, _key, _size in files:
        per_role[role] = per_role.get(role, 0) + 1
    seen: dict[str, int] = {}
    out: list[PhotoFileWire] = []
    for role, key, size in files:
        n = seen.get(role, 0)
        seen[role] = n + 1
        suffix = f'?n={n}' if per_role[role] > 1 else ''
        name = posixpath.basename(key)
        out.append(
            PhotoFileWire(
                role=role,
                display_name=name,
                size_bytes=size,
                format=file_format(name),
                path=f'{base}/{role}{suffix}',
            )
        )
    return out


async def _signals(session: AsyncSession, photo_key: int) -> dict[str, PhotoSignalWire]:
    row = await reads.photo_signal_row(session, photo_key)
    if row is None:
        return {}
    names = await analyser_names(session, [row['analyser_id']])
    model, version = names.get(row['analyser_id'], ('unknown', ''))
    return {
        name: PhotoSignalWire(value=row[name], model=model, version=version)
        for name in _SIGNALS
        if row[name] is not None
    }


async def _ages(
    session: AsyncSession, project: uuid.UUID, people: Mapping[str, Any], taken: dt.date | None
) -> dict[str, int]:
    """Each person's age on the day of the photo (one read of the birth dates of all of them); a photo with
    no date, a person with no date or year, or a day before the birth has none."""
    if taken is None or not people:
        return {}
    found = await birth_dates_by_person_id(session, project, [uuid.UUID(p) for p in people])
    ages = {str(pid): age_on(b, taken) for pid, b in found.items()}
    return {pid: age for pid, age in ages.items() if age is not None}


async def _people_and_faces(
    session: AsyncSession, project: uuid.UUID, photo_key: int, taken: dt.date | None = None
) -> tuple[list[PhotoPersonWire], list[PhotoFaceWire]]:
    faces = await reads.photo_faces(session, project, photo_key)
    keys = [
        f['person_entity_key']
        for f in faces
        if f['person_state'] in _PERSON_STATES and f['person_entity_key'] is not None
    ]
    ends = await reads.merged_person_ends(session, project, keys)
    people: dict[str, PhotoPersonWire] = {}
    wire: list[PhotoFaceWire] = []
    for f in faces:
        person = ends.get(f['person_entity_key']) if f['person_state'] in _PERSON_STATES else None
        pid = None if person is None else str(person[0])
        name = None if person is None else person[1]
        if pid is not None:
            people.setdefault(pid, PhotoPersonWire(person_id=pid, name=name))
        wire.append(
            PhotoFaceWire(
                face_id=to_wire(f['face_id']), box=list(f['bbox']), person_id=pid, name=name
            )
        )
    ages = await _ages(session, project, people, taken)
    return [
        p.model_copy(update={'age_years': ages.get(p.person_id)}) for p in people.values()
    ], wire


def hdr_words(kind: HdrKind | None) -> str | None:
    """The served words of a photo's HDR kind; ``None`` for a photo the capture reader has not read."""
    return None if kind is None else HDR_KIND_WORDS[kind]


async def motion_of(session: AsyncSession, photo_key: int) -> PhotoMotion | None:
    """The refusal of a motion photo whose clip was not taken: the check's code (read from the ledger) and its
    sentence. ``None`` for no reason, for a photo with no video and for a code this build does not know."""
    reason = await reads.motion_reason(session, photo_key)
    note = motion_note(reason)
    return None if note is None else PhotoMotion.model_validate({'code': reason, 'note': note})


def annotations_of(base: Mapping[str, Any]) -> PhotoAnnotations:
    """The person's marks on the photo, as the detail serves them."""
    return PhotoAnnotations(
        favourite=bool(base['favourite']),
        pick=base['pick'] or 'none',
        archived=bool(base['archived']),
        hidden=bool(base['hidden']),
        locked=bool(base['locked']),
        trashed_at=_iso(base['trashed_at']),
    )


def photo_text(state: str | None, reason: str | None, ocr: str, media_kind: str) -> PhotoText:
    """The text of one photo: read (``done``), still waiting, or failed with the plain reason and, for a photo,
    the reprocess scope that reads it again."""
    if state == 'failed':
        return PhotoText(
            ocr=ocr,
            available=False,
            failure=failed_sentence(reason),
            retry_scope='ocr' if media_kind == 'photo' else None,
        )
    return PhotoText(ocr=ocr, available=state == 'done')


async def read_photo_detail(
    session: AsyncSession, project: uuid.UUID, policy: str, photo_key: int
) -> PhotoDetail | None:
    """The detail of one photo of ``project`` (the session is inside its ``project_tx``); ``None``
    for a key with no photo."""
    base = await reads.photo_base(session, project, photo_key)
    if base is None:
        return None
    image_id = to_wire(base['image_id'])
    key = cache_key(base['content_sha256'], base['imohash'])
    parser = None
    if base['capture_analyser'] is not None:
        name, version = (await analyser_names(session, [base['capture_analyser']])).get(
            base['capture_analyser'], ('', '')
        )
        parser = f'{name}@{version}' if name else None
    collections = await reads.photo_collections(session, project, photo_key)
    taken_utc = base['taken_utc']
    track = None if taken_utc is None else await reads.covering_track(session, project, taken_utc)
    groups = (await photo_groups(session, project, [photo_key])).get(photo_key, {})
    group = groups.get('dedup') or groups.get('leak')
    local = base['taken_local']
    styles = await surface_styles(session, project)
    redaction = (await redact_for_photos(session, project, [photo_key], styles))[photo_key]
    faces_hidden = 'face' in styles
    people, faces = (
        ([], [])
        if faces_hidden
        else await _people_and_faces(
            session, project, photo_key, None if local is None else local.date()
        )
    )
    prefix = project_api_base()
    still = base['media_kind'] != 'video'
    shown = await faces_are_shown(session, project, styles)
    focus = (
        (await focus_of(session, project, [photo_key], faces_shown=shown))[photo_key].targets
        if still
        else []
    )
    quality = (
        (await quality_of(session, project, [photo_key], faces_shown=shown))[photo_key]
        if still
        else None
    )
    ocr, has_text_lines = await info_text(session, project, photo_key)
    machine_caption, machine_caption_model = await served_caption(session, project, photo_key)
    file_name = stored_file_name(
        base['source_identifier'],
        base['storage_key'],
        client_name=base['client_name'],
        taken=base['taken_local'],
    )
    return PhotoDetail(
        image_id=image_id,
        file_name=file_name,
        file_size_bytes=base['size_bytes'],
        media_kind=base['media_kind'],
        file_format=file_format(file_name),
        folder=stored_folder(base['source_identifier'], base['storage_key']),
        source_state=base['source_state'],
        width=base['width'],
        height=base['height'],
        capture=effective_capture(base, policy, parser),
        place=await place_of(session, photo_key, policy),
        objects=[
            ObjectCount(class_name=n, count=c)
            for n, c in await reads.object_counts(session, project, photo_key)
        ],
        text=photo_text(*await reads.text_read(session, photo_key), ocr, base['media_kind']),
        plate_text=await photo_summary(session, project, photo_key, hidden='plate' in styles),
        title=base['title'],
        caption=base['caption'],
        machine_caption=machine_caption,
        machine_caption_model=machine_caption_model,
        keywords=[(c['path'] or c['name']) for c in collections if c['kind'] == 'keyword'],
        albums=[
            AlbumRef(album_id=str(c['entity_id']), title=c['name'] or '')
            for c in collections
            if c['kind'] == 'album'
        ],
        annotations=annotations_of(base),
        signals=await _signals(session, photo_key),
        track_id=None if track is None else str(track),
        near_dup_group_id=None if group is None else str(group.lineage_id),
        preview_url=preview_url(prefix, image_id, key),
        file_url=file_url(prefix, image_id, key),
        people=people,
        files=_files(image_id, await reads.photo_member_files(session, project, photo_key)),
        faces=faces,
        excluded_by=await reasons_for_photo(session, project, photo_key),
        has_text_lines=has_text_lines,
        panorama=base['projection'],
        motion=await motion_of(session, photo_key),
        phone_hints=await served_hints(session, project, photo_key),
        hdr_kind=base['hdr_kind'],
        hdr_label=hdr_words(base['hdr_kind']),
        redact=list(redaction.boxes),
        redact_pending=redaction.pending,
        faces_hidden=faces_hidden,
        focus=focus,
        levels=levels_of(prefix, image_id, key, base['width'], base['height']) if still else [],
        quality_facts=[] if quality is None else wire_facts(quality.facts()),
    )


async def library_holds(session: AsyncSession, project: uuid.UUID, image_id: str) -> bool:
    """Whether the library holds the photo with this content-derived id (the session is inside its
    ``project_tx``); an id that is not a wire id names no photo, and a photo in the locked folder is held only
    for a session that has the folder open (the absent shape otherwise)."""
    try:
        wanted = to_uuid(image_id)
    except WireIdError:
        return False
    return await reads.image_present(
        session, project, wanted, include_locked=locked_access.is_open()
    )
