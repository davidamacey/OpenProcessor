"""Load the points-of-interest data set into ``geo_points`` (deployment-wide reference data).

``python -m src.services.library.points_load DIR`` (and the install job, :mod:`points_job`) reads what
``fetch_points.py`` (``points_fetch.py``) wrote: ``manifest.json``, the gzipped CSV it names and the notice file.
The data is Overture Maps places filtered to landmark classes (research note RN9a); the manifest and every
row are checked against the note's rules (:mod:`src.domain.points_of_interest`) before anything is written:
a licence outside the three permissive ones, a version that is not an Overture release, a file whose SHA-256
is not the manifest's, a row of a class outside the landmark list, a position outside the globe or a file with
more or fewer rows than the manifest says is refused and the old set stays.

The whole set is replaced in one transaction (:func:`src.db.repos.library_points.replace_all`), the rows
streamed from the file in chunks off the event loop. A country subset (``countries`` in the manifest) keeps
only the rows of those countries, and the version names them, so choosing other countries is a new version.
Afterwards every located photo of every library gets an open ``geocoder`` ledger row for the combined
version, so each library's place job names the landmarks again.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import json
import math
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from psycopg.errors import UniqueViolation

from src.db.engine import run_with_engine
from src.db.repos import library_places as places_repo, library_points as repo
from src.db.session import async_session_factory, deployment_tx
from src.domain import points_of_interest as poi
from src.services.library import places_load
from src.services.projects.script_binding import bind_script_actor
from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from collections.abc import Iterator

PointRow = tuple[int, str, str, str, float, float, str]
"""``(ordinal, stable id, name, kind, lat, lon, version)``."""
Progress = Callable[[str, int, int | None], Awaitable[None]]
"""``(phase, done, total)``: the install job's way to serve progress."""
CHUNK = 20_000
MAX_LINE_CHARS = 4096


@dataclass
class Counts:
    read: int = 0
    """Rows of the file, whatever the country subset keeps."""


def _lines(path: Path) -> Iterator[str]:
    """The lines of the gzip file, refused above :data:`poi.MAX_UNPACKED_BYTES` unpacked or when one line
    could not be a row (a decompression bomb is one huge line or endless ones)."""
    seen = 0
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as handle:
        while line := handle.readline(MAX_LINE_CHARS + 1):
            if len(line) > MAX_LINE_CHARS:
                raise poi.PointsDataError('a line of the data file is longer than a row can be')
            seen += len(line)
            if seen > poi.MAX_UNPACKED_BYTES:
                raise poi.PointsDataError(
                    f'the data file unpacks to more than {poi.MAX_UNPACKED_BYTES} bytes'
                )
            yield line


def _row(number: int, fields: list[str]) -> tuple[str, str, str, float, float, str]:
    if len(fields) != len(poi.CSV_COLUMNS):
        raise poi.PointsDataError(
            f'line {number}: {len(fields)} columns, not {len(poi.CSV_COLUMNS)}'
        )
    gers, name, kind, lat_text, lon_text, country = fields
    if not poi.GERS_ID_RE.match(gers):
        raise poi.PointsDataError(
            f'line {number}: {gers!r} is not a GERS id (a UUID; an older release used another form)'
        )
    try:
        lat, lon = float(lat_text), float(lon_text)
    except ValueError as exc:
        raise poi.PointsDataError(f'line {number}: {exc}') from exc
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise poi.PointsDataError(f'line {number}: no valid position')
    if not name.strip() or len(name) > poi.MAX_NAME_CHARS or '\x00' in name:
        raise poi.PointsDataError(f'line {number}: a place with no usable name')
    if not poi.is_landmark(kind):
        raise poi.PointsDataError(f'line {number}: class {kind!r} is not a landmark class')
    if country and not poi.COUNTRY_RE.match(country):
        raise poi.PointsDataError(f'line {number}: country {country!r} is not an ISO code')
    return str(uuid.UUID(gers)), name.strip(), kind, lat, lon, country


def parse_rows(
    lines: Iterator[str], version: str, countries: tuple[str, ...] | None, counts: Counts
) -> Iterator[PointRow]:
    """The ``geo_points`` rows of the CSV ``lines`` (header first), numbered from 1 over the rows kept (the
    ordinal is internal; the row's id is the file's own, the landmark's stable key). A bad row raises :class:`poi.PointsDataError`; nothing is skipped silently."""
    reader = csv.reader(lines)
    header = next(reader, None)
    if tuple(header or ()) != poi.CSV_COLUMNS:
        raise poi.PointsDataError(
            f'the data file header is {header!r}, not {list(poi.CSV_COLUMNS)}'
        )
    wanted = None if countries is None else frozenset(countries)
    point_id = 0
    for number, fields in enumerate(reader, 2):
        counts.read += 1
        if counts.read > poi.MAX_ROWS:
            raise poi.PointsDataError(f'more than {poi.MAX_ROWS} rows: not the adopted file')
        gers, name, kind, lat, lon, country = _row(number, fields)
        if wanted is not None and country not in wanted:
            continue
        point_id += 1
        yield point_id, gers, name, kind, lat, lon, version


def read_manifest(directory: Path) -> poi.Manifest:
    """The manifest of ``directory``, with the licence rule applied (see :func:`poi.parse_manifest`)."""
    path = directory / 'manifest.json'
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise poi.PointsDataError(f'{path}: {exc}') from exc
    if not isinstance(raw, dict):
        raise poi.PointsDataError(f'{path} is not a manifest')
    return poi.parse_manifest(raw)


async def _verified(directory: Path, manifest: poi.Manifest) -> Path:
    data = directory / manifest.data_file
    notice = directory / manifest.notice_file
    if not data.is_file() or not notice.is_file() or notice.stat().st_size == 0:
        raise poi.PointsDataError(
            f'{manifest.data_file} or {manifest.notice_file} is missing in {directory}'
        )
    if await asyncio.to_thread(sha256_file, data) != manifest.sha256:
        raise poi.PointsDataError(
            f'{manifest.data_file} is not the file the manifest names (SHA-256)'
        )
    return data


async def _stream(
    path: Path, manifest: poi.Manifest, counts: Counts, progress: Progress
) -> AsyncIterator[PointRow]:
    rows = parse_rows(_lines(path), manifest.dataset_version, manifest.countries, counts)
    while chunk := await asyncio.to_thread(list, islice(rows, CHUNK)):
        for row in chunk:
            yield row
        await progress('load', counts.read, manifest.rows)


async def _quiet(_phase: str, _done: int, _total: int | None) -> None:
    return None


async def loaded_version() -> str | None:
    """The version of the loaded set, ``None`` while none is."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'read the points data set') as tx,
    ):
        return await repo.loaded_version(tx)


async def load(directory: Path, progress: Progress = _quiet) -> dict[str, int | str]:
    """Load the data set of ``directory``; its version, the points loaded and the ledger rows opened."""
    manifest = read_manifest(directory)
    await progress('verify', 0, None)
    data = await _verified(directory, manifest)
    counts = Counts()
    async with async_session_factory()() as session:
        async with deployment_tx(session, 'replace geo_points') as tx:
            try:
                loaded = await repo.replace_all(tx, _stream(data, manifest, counts, progress))
            except UniqueViolation as exc:
                raise poi.PointsDataError(poi.DUPLICATE_ID) from exc
            if counts.read != manifest.rows:
                msg = f'the file has {counts.read} rows, the manifest says {manifest.rows}'
                raise poi.PointsDataError(msg)
            if loaded == 0:
                raise poi.PointsDataError('the country subset keeps no place')
        async with deployment_tx(session, 'find the place data set') as tx:
            towns = await places_repo.dataset_version(tx)
        opened = 0 if towns is None else await places_load.seed(session, towns)
    return {'version': manifest.dataset_version, 'loaded': loaded, 'opened': opened}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('directory', type=Path, help='the output directory of fetch_points.py')
    args = parser.parse_args(argv)
    bind_script_actor('points load')
    result: dict[str, Any] = asyncio.run(
        run_with_engine(load(args.directory), 'op-points-load', one_shot=True)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
