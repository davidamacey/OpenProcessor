"""The points-of-interest data set: what the loader accepts and the words the product serves for it.

Decision of research note RN9a (``docs/research/offline_points_of_interest.md``): Overture Maps places,
landmark classes only, ``confidence`` 0.5 or more, not permanently closed, released as one file a person
chooses to download. The file is built outside the app (a maintainer step), so every rule it must obey is
checked again here: a file whose licence line is not one of the three permissive licences, whose version is
not an Overture release or whose rows name a class outside the landmark list is refused before anything is
written.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final


NAME: Final = 'Places of interest'
MAX_DISTANCE_M: Final = 100.0
"""A photo names the nearest point only within this distance (RN9a display rule)."""

ACCEPTED_LICENCES: Final = frozenset({'CDLA-Permissive-2.0', 'Apache-2.0', 'CC0-1.0'})
"""The licences of the Overture places sources RN9a measured (no ODbL, so no share-alike)."""
SOURCE_NAME: Final = 'Overture Maps Foundation'
VERSION_PREFIX: Final = 'overture-'
VERSION_RE: Final = re.compile(
    r'^overture-(?P<release>\d{4}-\d{2}-\d{2}\.\d{1,3})(?::(?P<countries>[A-Z]{2}(?:,[A-Z]{2})*))?$'
)
COUNTRY_RE: Final = re.compile(r'^[A-Z]{2}$')
MAX_ROWS: Final = 6_000_000
"""RN9a counted 4,417,512 landmark rows in release 2026-11-18.0; a file far above that is not this file."""
MAX_UNPACKED_BYTES: Final = 1 << 30
MAX_NAME_CHARS: Final = 300
CSV_COLUMNS: Final = ('id', 'name', 'kind', 'lat', 'lon', 'country')
"""``id`` is Overture's own feature id: since release 2025-06-25.0 a GERS id, "a 128-bit random UUID" that the
GERS registry keeps stable across releases for places (https://docs.overturemaps.org/gers/). It is the public
key of a landmark (``point:<id>``); the row ordinal of a load is internal and is renumbered by every load."""
GERS_ID_RE: Final = re.compile(r'^[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$')

LANDMARK_KINDS: Final = frozenset(
    {
        'historic_site', 'park', 'national_park', 'beach', 'monument', 'mountain', 'lake',
        'waterfall', 'bridge', 'botanical_garden', 'zoo', 'aquarium', 'amusement_park',
        'public_plaza', 'train_station', 'metro_station', 'airport', 'stadium_arena',
        'soccer_stadium', 'island', 'pier', 'marina', 'nature_reserve', 'hiking_trail',
        'art_gallery', 'theatre_venue', 'castle', 'lighthouse', 'observation_deck',
        'landmark_and_historical_building',
    }
)  # fmt: skip
MIN_CONFIDENCE: Final = 0.5
"""Overture's ``confidence`` floor of a row (RN9a); the maintainer build query reads it from here."""
CLOSED_STATUS: Final = 'permanently_closed'
"""The ``operating_status`` the build leaves out."""
LANDMARK_SUFFIXES: Final = ('museum', 'place_of_worship')
"""RN9a, finding 3: the listed classes plus every class ending in one of these."""


LICENCE_SENTENCE: Final = (
    'The names come from Overture Maps places, which carry three permissive licenses: '
    'CDLA Permissive 2.0, Apache 2.0 and CC0 1.0. None of them asks you to share your photos or this server.'
)
ATTRIBUTION_SENTENCE: Final = (
    'Places of interest by the Overture Maps Foundation (https://overturemaps.org), release {release}, '
    'from Meta, Microsoft, Foursquare and other sources. Foursquare data is licensed under Apache 2.0, '
    'transformed to the Overture schema and filtered to landmarks; its notice is kept with the data.'
)
MAX_DOWNLOAD_BYTES: Final = 2 * 375_000_000
"""The most any data file may be when the manifest declares no size (twice the expected size)."""
DOWNLOAD_BYTES: Final = 375_000_000
"""An upper bound: the unpacked CSV of 4.42 million rows at about 85 bytes a row (RN9a; the packed size was not measured)."""
LOADED_BYTES: Final = 730_000_000
"""Heap and GiST index of the world file (RN9a, extrapolated from 1,053,499 measured rows; the gate measures it)."""
NOT_LOADED: Final = (
    'Not downloaded. A photo names its town only. Downloading adds the nearest landmark within 100 meters, '
    'such as a park, a museum or a station.'
)
LOADED: Final = 'Loaded: about {rows} places of interest, {release}{countries}.'
SOME_COUNTRIES: Final = ' for {countries}'
INSTALL_BUSY: Final = (
    'The places of interest are being downloaded already, for this or another library. '
    'Wait until that finishes, then ask again.'
)
NOT_PUBLISHED: Final = (
    'The places-of-interest file for release {release} is not published yet, so nothing was downloaded. '
    'The places already loaded are unchanged.'
)
DOWNLOAD_TOO_LARGE: Final = (
    '{name} is larger than the places-of-interest manifest says, so the download was stopped. '
    'The places already loaded are unchanged.'
)
CHECKSUM_REFUSED: Final = (
    'A downloaded places-of-interest file does not match its published SHA-256 checksum, so it was thrown away. '
    'The places already loaded are unchanged.'
)
OFFER: Final = 'Downloads up to {download} and uses about {loaded} of database space once loaded.'
PHASE_LABELS: Final[dict[str, str]] = {
    'download': 'Downloading the file',
    'verify': 'Checking the file',
    'load': 'Loading the places',
}
STATE_LABELS: Final[dict[str, str]] = {
    'queued': 'Waiting',
    'running': 'Running',
    'paused': 'Paused',
    'cancelling': 'Stopping',
    'completed': 'Done',
    'completed_with_errors': 'Done with errors',
    'failed': 'Failed',
    'cancelled': 'Stopped',
    'interrupted': 'Interrupted',
}
NEAR: Final = 'Near {name}'
DUPLICATE_ID: Final = (
    'two rows of the data file carry one id (a GERS id names one landmark): the file is refused.'
)
POINT_NOT_LOADED: Final = (
    'place: the landmark {key!r} is not in the places of interest now loaded (a newer data set may have '
    'dropped it); choose the landmark again.'
)


class LandmarkNotLoadedError(ValueError):
    """A place condition names a landmark the loaded set lacks: refused (400), and a list of saved rules
    shows the one rule as broken instead of failing."""


UNKNOWN_POINT: Final = 'A place of the previous data set'
"""Said of a place-list entry whose landmark is no longer in the loaded data set (until the place job runs again)."""


def is_landmark(kind: str) -> bool:
    return kind in LANDMARK_KINDS or kind.endswith(LANDMARK_SUFFIXES)


def version_of(release: str, countries: tuple[str, ...] | None) -> str:
    """``overture-<release>``, with the sorted country subset after a colon."""
    base = f'{VERSION_PREFIX}{release}'
    return base if not countries else f'{base}:{",".join(sorted(set(countries)))}'


def release_of(version: str) -> str:
    """The release a ``dataset_version`` names; raises ``ValueError`` for anything else."""
    found = VERSION_RE.match(version)
    if found is None:
        msg = f'{version!r} is not an Overture places version (overture-YYYY-MM-DD.N[:CC,..])'
        raise ValueError(msg)
    return found.group('release')


def countries_of(version: str) -> tuple[str, ...] | None:
    """The country subset a version names, ``None`` for the whole world."""
    release_of(version)
    found = VERSION_RE.match(version)
    assert found is not None  # release_of checked it
    subset = found.group('countries')
    return tuple(subset.split(',')) if subset else None


def near_label(name: str, base: str) -> str:
    """The place line with the landmark: ``Near <name>, <town>, <country>`` (never the subject of the photo)."""
    head = NEAR.format(name=name)
    return f'{head}, {base}' if base else head


def attribution(release: str) -> str:
    return ATTRIBUTION_SENTENCE.format(release=release)


def analysed_version(towns: str, points: str | None) -> str:
    """The version the place job's analyser carries: the towns' version, and the points' when loaded, so a new
    data set of either reopens every located photo."""
    return towns if points is None else f'{towns}+{points}'


class PointsDataError(ValueError):
    """A data set file or manifest that is not what the note adopted."""


@dataclass(frozen=True)
class Manifest:
    dataset_version: str
    release: str
    countries: tuple[str, ...] | None
    rows: int
    data_file: str
    sha256: str
    notice_file: str
    licences: tuple[str, ...]
    files: Mapping[str, Mapping[str, Any]]


def parse_manifest(raw: Mapping[str, Any]) -> Manifest:
    """The manifest of a delivered data set; anything the note did not adopt raises :class:`PointsDataError`:
    another source, a licence outside :data:`ACCEPTED_LICENCES` (ODbL is share-alike), a version that is not
    an Overture release, no data file or no notice file (Apache 2.0 asks for Foursquare's NOTICE to travel
    with the data)."""
    if raw.get('source') != SOURCE_NAME or raw.get('theme') != 'places':
        raise PointsDataError(f'the data set is not {SOURCE_NAME} places: {raw.get("source")!r}')
    licences = raw.get('licences')
    if (
        not isinstance(licences, list)
        or not licences
        or not all(isinstance(x, str) and x in ACCEPTED_LICENCES for x in licences)
    ):
        raise PointsDataError(
            f'the licenses {licences!r} are not all among {sorted(ACCEPTED_LICENCES)}: refused'
        )
    version = str(raw.get('dataset_version', ''))
    try:
        release = release_of(version)
        subset = countries_of(version)
    except ValueError as exc:
        raise PointsDataError(str(exc)) from exc
    rows, data_file, notice = raw.get('rows'), raw.get('data_file'), raw.get('notice_file')
    files = raw.get('files')
    if not isinstance(rows, int) or isinstance(rows, bool) or not 0 < rows <= MAX_ROWS:
        raise PointsDataError(f'rows {rows!r} is not a count up to {MAX_ROWS}')
    if not isinstance(files, dict) or data_file not in files or notice not in files:
        raise PointsDataError('the manifest names no data file or no notice file')
    sha = files[data_file].get('sha256')
    for name in (data_file, notice):
        sha = files[name].get('sha256')
        if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise PointsDataError(f'{name} has no SHA-256 in the manifest')
    sha = files[data_file]['sha256']
    return Manifest(
        version,
        release,
        subset,
        rows,
        str(data_file),
        sha,
        str(notice),
        tuple(sorted(set(licences))),
        files,
    )
