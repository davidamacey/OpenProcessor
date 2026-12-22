"""What a person set on a library photo, laid over the capture row a send copies.

A library keeps the file's values in ``photo_capture`` and the person's in claims and camera clocks,
folded into ``photo_state`` (:mod:`src.domain.fold_photo`). A project has no such fold: it reads
``photo_capture``. So the copy's capture row takes the folded time, position, title and caption; the
target's location policy then applies to it like any capture row (:func:`.item_copy.capture_of`).
Flags (favorite, pick, hidden, archived, locked, trashed) stay in the library. Pure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain.camera_clock import CAMERA_CLOCK_TIME_SOURCE
from src.domain.fold_photo import CORRECTED_TIME_SOURCE, READ_LOCATION_SOURCE
from src.domain.person_capture import claimed_fields


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.claims import Claim

SET_TIME_SOURCES: Final = (CORRECTED_TIME_SOURCE, CAMERA_CLOCK_TIME_SOURCE)
"""``time_source`` of a folded time that is not the file's."""
_NO_CAPTURE: Final = dict.fromkeys(
    (
        'analyser_id', 'taken_local', 'taken_utc', 'offset_minutes', 'time_precision',
        'camera_make', 'camera_model', 'lens_model', 'focal_length_mm', 'focal_length_35mm',
        'orientation', 'lat', 'lon', 'altitude_m', 'location_accuracy_m', 'heading_deg',
        'location_precision', 'camera_serial', 'software', 'title', 'caption', 'keywords_read',
        'gps_speed_mps', 'gps_direction_ref', 'gps_datum', 'projection', 'content_identifier',
    )
) | {'time_source': 'none', 'offset_source': 'none', 'exif_status': 'unknown', 'has_location': False}  # fmt: skip
_FILE_FIX: Final = (
    'altitude_m', 'location_accuracy_m', 'heading_deg', 'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
)  # fmt: skip
"""What belonged to the file's position and says nothing about one a person set."""


def _set_time(row: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    if state['time_source'] not in SET_TIME_SOURCES:
        return {}
    local, utc = state['taken_local'], state['taken_utc']
    offset = None if local is None or utc is None else round((local - utc).total_seconds() / 60)
    if offset == row['offset_minutes']:
        offset_source = row['offset_source']
    else:
        offset_source = 'none' if offset is None else 'user'
    return {
        'taken_local': local,
        'taken_utc': utc,
        'time_source': state['time_source'],
        'offset_minutes': offset,
        'offset_source': offset_source,
        'time_precision': row['time_precision'] or 'second',
    }


def _set_place(state: Mapping[str, Any]) -> dict[str, Any]:
    if state['location_source'] in (None, READ_LOCATION_SOURCE):
        return {}
    return {
        'lat': state['lat'],
        'lon': state['lon'],
        'has_location': True,
        'location_precision': 'exact',
        **dict.fromkeys(_FILE_FIX),
    }


def effective_capture(
    captures: Sequence[Mapping[str, Any]], states: Sequence[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The capture rows of ONE photo as a project gets them: its ``photo_capture`` row (none when the
    file was not read) with its ``photo_state`` row (none for a workspace's photo) laid over it. A
    photo with no capture row gets one only for something a person set; that row names no
    analyser."""
    if not states:
        return list(captures)
    (state,) = states
    if not captures:
        said = {**_set_time(_NO_CAPTURE, state), **_set_place(state)}
        texts = {k: state[k] for k in ('title', 'caption') if state[k] is not None}
        if not said and not texts:
            return []
        return [{**_NO_CAPTURE, 'photo_key': state['photo_key'], **said, **texts}]
    (row,) = captures
    return [
        {
            **row,
            **_set_time(row, state),
            **_set_place(state),
            'title': state['title'],
            'caption': state['caption'],
        }
    ]


def person_set(
    captures: Sequence[Mapping[str, Any]],
    states: Sequence[Mapping[str, Any]],
    claims: Sequence[Claim],
) -> frozenset[str]:
    """The fields of the copied capture row a person set (:mod:`src.domain.person_capture`): by a
    claim of the photo, or, for a library, by what its fold holds over the file (a camera clock makes
    no claim)."""
    said = set(claimed_fields(claims))
    if states:
        (state,) = states
        read = captures[0] if captures else _NO_CAPTURE
        if state['time_source'] in SET_TIME_SOURCES:
            said.add('time')
        if state['location_source'] not in (None, READ_LOCATION_SOURCE):
            said.add('place')
        said |= {k for k in ('title', 'caption') if state[k] != read[k]}
    return frozenset(said)


__all__ = ['effective_capture', 'person_set']
