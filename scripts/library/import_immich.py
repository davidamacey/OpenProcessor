#!/usr/bin/env python3
"""Bring an Immich library into a library project: the dates, albums, favourites, descriptions and places.

Runs outside the product (Immich's API changes with its releases), against the product's own routes: the
photos go in through ``POST /ingest/upload`` (bytes, in batches, from any machine), then the details go in
batches to
``POST .../library/imports/immich/batch``. Running it again changes nothing; a field you changed in the
product since is kept.

    python -m scripts.library.import_immich --project holiday --url http://immich:2283 \\
        --key-file ~/.immich-key --landing /data/immich-landing
    python -m scripts.library.import_immich --project holiday --url http://immich:2283 \\
        --key-file ~/.immich-key --external-path /mnt/photos=/data/photos      # an external library

The key is an Immich API key (the instance URL and key are what the Immich CLI docs call IMMICH_INSTANCE_URL and IMMICH_API_KEY) with the permissions ``server.about``,
``asset.read``, ``asset.download`` and ``album.read``. It is read from ``--key-file``, sent in the
``x-api-key`` header, and never printed, logged or put in a URL. Nothing is written to Immich.

Each original comes from one of two places. A photo of an external library, when ``--external-path
IMMICH_PREFIX=LOCAL_PREFIX`` maps its path to where this machine sees it, is read from there. Every other
photo is downloaded into ``--landing`` and checked against Immich's SHA-1. Either way the file is uploaded to
the product (the landing folder is only a cache: a second run does not download again).

What it reads (research note RN9c, docs/research/import_takeout_immich.md; Immich v3.4.2 OpenAPI file):
``localDateTime`` with the zone Immich holds, ``exifInfo`` latitude, longitude and description, ``isFavorite``,
``visibility`` (``archive`` is archived) and the albums. Nothing else. Videos and the motion half of a Live
Photo, trashed, offline, hidden and locked assets are counted or left out, not imported. Named people are not
imported here: a named person comes in through face regions.

Exit codes: 0 done, 1 something failed (the report says what), 2 a bad option, 3 a missing precondition
(a refused key, an unsupported release, an unreachable server).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import httpx

from scripts.lib import api_auth
from scripts.library import _import_common as common
from scripts.library._import_common import EXIT_BAD_OPTION, EXIT_FAILED, EXIT_PRECONDITION
from src.domain.import_fields import ZONE_MAX_MINUTES, ZONE_MIN_MINUTES, ZONE_STEP_MINUTES


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SOURCE = 'immich'
INGEST_SOURCE = 'immich-import'
SUPPORTED_SERIES = (3, 4)
"""The Immich release line the importer was written against (v3.4.2): major and minor."""
KEY_HEADER = 'x-api-key'
VISIBLE = ('timeline', 'archive')
"""The assets the importer asks for; ``hidden`` and ``locked`` are a person's choice to keep out of sight."""
PAGE_SIZE = 500
"""Assets per search page (Immich's maximum is 1000); also the product's batch size."""
MAX_PAGES = 100_000
RETRIES = 3
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_BACKOFF_SECONDS = 1.0
CONNECT_TIMEOUT_SECONDS = 10.0
DOWNLOAD_CHUNK = 1 << 20
DESCRIPTION_MAX = 5000
NOT_READ = 'not read'
DOWNLOAD_FAILED = 'download failed'
SAFE_NAME = re.compile(r'[^A-Za-z0-9._-]+')
VERSION = re.compile(r'^v?(\d+)\.(\d+)\.(\d+)')


class ImmichError(RuntimeError):
    """A call to Immich failed; the text never holds the key."""


class _AgainError(Exception):
    """The server asked to be tried again (a retryable status)."""


class SkipError(Exception):
    """One asset cannot be imported: ``kind`` is the report's count name, ``args[0]`` says why."""

    def __init__(self, kind: str, why: str) -> None:
        super().__init__(why)
        self.kind = kind


# --- the key and the client ---------------------------------------------------------------------


def read_key(path: Path) -> str | None:
    """The key in ``path`` (one line), or ``None`` when the file is missing, unreadable or empty."""
    try:
        return path.read_text(encoding='utf-8').strip() or None
    except (OSError, UnicodeDecodeError):
        return None


class Immich:
    """The few read calls of the Immich API the import needs; each has a timeout and a bounded retry."""

    def __init__(
        self,
        base_url: str,
        key: str,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            headers={KEY_HEADER: key, 'Accept': 'application/json'},
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_SECONDS),
            transport=transport,
            follow_redirects=False,  # a redirect must never carry the key to another host
        )

    def _attempts[T](self, what: str, call: Callable[[], T]) -> T:
        last = 'no answer'
        for attempt in range(RETRIES + 1):
            if attempt:
                time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
            try:
                return call()
            except _AgainError as exc:
                last = str(exc)
            except httpx.TransportError as exc:
                last = type(exc).__name__
        msg = f'{what}: {last} after {RETRIES + 1} tries'
        raise ImmichError(msg)

    @staticmethod
    def _check(response: httpx.Response, what: str) -> None:
        if response.status_code in RETRY_STATUSES:
            msg = f'HTTP {response.status_code}'
            raise _AgainError(msg)
        if response.status_code >= httpx.codes.BAD_REQUEST:
            msg = f'{what}: HTTP {response.status_code}'
            raise ImmichError(msg)

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        what = f'{method} {path}'

        def call() -> Any:
            response = self._client.request(method, path, **kwargs)
            self._check(response, what)
            return response.json()

        return self._attempts(what, call)

    def download(self, path: str, dest: Path, **params: str) -> str:
        """Write the file at ``path`` to ``dest`` (through a ``.part`` file) and return its base64 SHA-1."""
        what = f'GET {path}'
        part = dest.with_name(dest.name + '.part')

        def call() -> str:
            digest = hashlib.sha1(
                usedforsecurity=False
            )  # Immich's own checksum, an integrity check
            with self._client.stream('GET', path, params=params) as response:
                self._check(response, what)
                with part.open('wb') as out:
                    for chunk in response.iter_bytes(DOWNLOAD_CHUNK):
                        out.write(chunk)
                        digest.update(chunk)
            part.replace(dest)
            return base64.b64encode(digest.digest()).decode()

        try:
            return self._attempts(what, call)
        finally:
            part.unlink(missing_ok=True)

    def close(self) -> None:
        self._client.close()

    # --- the calls ---

    def check_version(self, *, any_version: bool) -> None:
        """Refuse a release line the importer was not written against (``server/about``)."""
        about = self.request('GET', '/server/about')
        text = str(about.get('version', ''))
        found = VERSION.match(text)
        if any_version:
            return
        if found is None or (int(found[1]), int(found[2])) != SUPPORTED_SERIES:
            line = '.'.join(map(str, SUPPORTED_SERIES))
            msg = (
                f'this Immich is {text or "of an unknown version"}; the importer was written for the '
                f'{line} line (pass --any-version to try anyway)'
            )
            raise ImmichError(msg)

    def albums(self) -> list[dict[str, Any]]:
        return list(self.request('GET', '/albums'))

    def search(
        self, filter_: dict[str, Any], *, with_exif: bool, pause: float
    ) -> Iterator[tuple[list[dict[str, Any]], int]]:
        """Pages of ``search/metadata`` as ``(assets, total)``: the previous answer's ``nextCursor`` is sent
        as ``cursor`` until it is null; a cursor seen twice ends the run (it would loop)."""
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            body: dict[str, Any] = {
                'filter': filter_,
                'orderBy': {'field': 'fileCreatedAt', 'direction': 'asc'},
                'size': PAGE_SIZE,
                'withExif': with_exif,
            }
            if cursor is not None:
                body['cursor'] = cursor
            answer = self.request('POST', '/search/metadata', json=body)['assets']
            yield list(answer['items']), int(answer.get('total', 0))
            cursor = answer.get('nextCursor')
            if not cursor:
                return
            if cursor in seen:
                msg = 'Immich sent the same page cursor twice'
                raise ImmichError(msg)
            seen.add(cursor)
            time.sleep(pause)
        msg = f'more than {MAX_PAGES} pages'
        raise ImmichError(msg)


# --- what an asset says -------------------------------------------------------------------------


def _wall_clock(text: Any) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(text)).replace(tzinfo=None)
    except ValueError:
        return None


def _instant(text: Any) -> dt.datetime | None:
    try:
        moment = dt.datetime.fromisoformat(str(text))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(dt.UTC).replace(tzinfo=None)


def _offset_minutes(asset: dict[str, Any], local: dt.datetime) -> int | None:
    """The photo's UTC offset: the gap between its wall clock and its instant, but only when Immich knows a
    time zone for it (with none, ``localDateTime`` equals the instant and says nothing about the zone)."""
    if not (asset.get('exifInfo') or {}).get('timeZone'):
        return None
    created = _instant(asset.get('fileCreatedAt'))
    if created is None:
        return None
    seconds = round((local - created).total_seconds())
    if seconds % (ZONE_STEP_MINUTES * 60):
        return None
    minutes = seconds // 60
    return minutes if ZONE_MIN_MINUTES <= minutes <= ZONE_MAX_MINUTES else None


def item_fields(asset: dict[str, Any]) -> dict[str, Any]:
    """The wire fields one asset gives; only what RN9c lists. ``isFavorite`` and the archive mark are
    always stated (Immich says "not a favourite" as well as "a favourite")."""
    out: dict[str, Any] = {}
    local = _wall_clock(asset.get('localDateTime'))
    if local is not None:
        out['taken_local'] = local.isoformat(timespec='seconds')
        offset = _offset_minutes(asset, local)
        if offset is not None:
            out['offset_minutes'] = offset
    exif = asset.get('exifInfo') or {}
    lat, lon = exif.get('latitude'), exif.get('longitude')
    if isinstance(lat, int | float) and isinstance(lon, int | float):
        out.update(latitude=float(lat), longitude=float(lon), place_is_estimate=False)
    text = exif.get('description')
    if isinstance(text, str) and text.strip():
        out['description'] = text.strip()[:DESCRIPTION_MAX]
    out['favourite'] = asset.get('isFavorite') is True
    out['archived'] = asset.get('visibility') == 'archive'
    return out


# --- where the original comes from --------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """How an original reaches the product: mapped in place (external library) or downloaded and landed."""

    landing: Path | None
    external: tuple[str, str] | None

    def external_path(self, asset: dict[str, Any]) -> Path | None:
        """Where this machine sees an external-library asset, or ``None`` when the asset is not mapped."""
        if self.external is None or not asset.get('libraryId'):
            return None
        source, target = self.external
        path = PurePosixPath(str(asset.get('originalPath', '')))
        try:
            rest = path.relative_to(source)
        except ValueError:
            return None
        if '..' in rest.parts:
            msg = 'its path climbs out of the mapped folder'
            raise SkipError(NOT_READ, msg)
        return Path(target) / rest

    def landed(self, asset: dict[str, Any]) -> Path:
        """Where this script writes the asset's download."""
        if self.landing is None:
            msg = 'it is not in a mapped external folder and no --landing folder was given'
            raise SkipError(NOT_READ, msg)
        name = SAFE_NAME.sub('_', PurePosixPath(str(asset.get('originalFileName', ''))).name)
        relative = Path(str(asset['id'])[:2]) / f'{asset["id"]}_{name.strip("._") or "original"}'
        return self.landing / relative


def obtain(immich: Immich, asset: dict[str, Any], place: Placement, report: common.Report) -> Path:
    """The local file holding the asset's original; downloads (and checks) it when needed."""
    mapped = place.external_path(asset)
    if mapped is not None:
        report.count('photos read in place (external library)')
        return mapped
    local = place.landed(asset)
    size = (asset.get('exifInfo') or {}).get('fileSizeInByte')
    if local.is_file() and size is not None and local.stat().st_size == size:
        report.count('photos already downloaded')
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    try:
        digest = immich.download(f'/assets/{asset["id"]}/original', local, edited='false')
    except ImmichError as exc:
        raise SkipError(DOWNLOAD_FAILED, str(exc)) from exc
    if asset.get('checksum') and digest != asset['checksum']:
        local.unlink(missing_ok=True)
        msg = 'the download does not match the checksum Immich holds'
        raise SkipError(DOWNLOAD_FAILED, msg)
    report.count('photos downloaded')
    return local


def identifier(asset: dict[str, Any]) -> str:
    """The client identifier the product records for the asset's upload (its extension rides in the name)."""
    name = SAFE_NAME.sub('_', PurePosixPath(str(asset.get('originalFileName', ''))).name)
    return f'immich/{asset["id"]}/{name.strip("._") or "original"}'


# --- the run ------------------------------------------------------------------------------------


class Importer:
    """One run: the albums first, then the photos page by page (each page is ingested and sent)."""

    def __init__(
        self,
        immich: Immich,
        api: common.ImportApi | None,
        place: Placement,
        report: common.Report,
        pause: float,
        record: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    ) -> None:
        self.immich, self.api, self.place, self.report, self.pause = (
            immich,
            api,
            place,
            report,
            pause,
        )
        self.record = record
        """When given, each photo sent is appended as ``(asset, item)``: the evaluation kit reads what came in."""

    def album_refs(self) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
        """The album items, and for each asset id the albums it is in (one search per album)."""
        items: list[dict[str, Any]] = []
        member_of: dict[str, list[str]] = {}
        for album in self.immich.albums():
            ref = str(album['id'])
            item: dict[str, Any] = {
                'subject_kind': 'album',
                'source_ref': ref,
                'title': str(album.get('albumName', ''))[:200] or ref,
            }
            if str(album.get('description') or '').strip():
                item['description'] = str(album['description']).strip()[:DESCRIPTION_MAX]
            items.append(item)
            self.report.count('albums')
            flt = {'albumIds': {'any': [ref]}, 'visibility': {'in': list(VISIBLE)}}
            for page, _total in self.immich.search(flt, with_exif=False, pause=self.pause):
                for asset in page:
                    member_of.setdefault(str(asset['id']), []).append(ref)
        return items, member_of

    def send(self, kind: str, items: list[dict[str, Any]]) -> bool:
        if self.api is None or not items:
            return True
        return common.send_batches(self.api, kind, items, self.report)

    def _kept(self, asset: dict[str, Any]) -> bool:
        """``False`` (and counted) for an asset that is not a photo to import."""
        if asset.get('type') != 'IMAGE':
            self.report.count(
                'videos not imported' if asset.get('type') == 'VIDEO' else 'other files'
            )
            return False
        for flag, name in (('isTrashed', 'trashed, skipped'), ('isOffline', 'offline, skipped')):
            if asset.get(flag) is True:
                self.report.count(name)
                return False
        if asset.get('livePhotoVideoId'):
            self.report.count('live photos (motion half not imported)')
        return True

    def _fetched(self, assets: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Path]]:
        """Each asset with its local original; one that cannot be had is counted and left out."""
        have: list[tuple[dict[str, Any], Path]] = []
        for asset in assets:
            try:
                have.append((asset, obtain(self.immich, asset, self.place, self.report)))
            except SkipError as exc:
                self.report.count(exc.kind)
                self.report.note(
                    exc.kind, f'{asset["id"]} {asset.get("originalFileName", "")}: {exc}'
                )
        return have

    def photo_items(
        self, assets: list[dict[str, Any]], member_of: dict[str, list[str]]
    ) -> list[dict[str, Any]]:
        """The page's assets uploaded and turned into items; one the product refused is counted."""
        assert self.api is not None
        have = self._fetched(assets)
        outcomes = common.ingest_files(
            self.api, [(identifier(a), path) for a, path in have], INGEST_SOURCE
        )
        items: list[dict[str, Any]] = []
        for asset, _path in have:
            image_id, why = outcomes[identifier(asset)]
            if image_id is None:
                self.report.count('ingest failed')
                self.report.note('ingest failed', f'{asset["id"]}: {why}')
                continue
            item: dict[str, Any] = {
                'source_ref': str(asset['id']),
                'image_id': image_id,
                **item_fields(asset),
            }
            if refs := member_of.get(str(asset['id'])):
                item['albums'] = sorted(refs)
            items.append(item)
            if self.record is not None:
                self.record.append((asset, item))
        return items

    def photos(self, member_of: dict[str, list[str]]) -> bool:
        """Every visible asset, page by page; ``False`` when a batch call failed."""
        flt = {'visibility': {'in': list(VISIBLE)}}
        listed, expected = 0, 0
        for number, (page, total) in enumerate(
            self.immich.search(flt, with_exif=True, pause=self.pause), start=1
        ):
            expected = expected or total
            listed += len(page)
            self.report.count('assets listed', len(page))
            kept = [a for a in page if self._kept(a)]
            if self.api is None:
                self.report.count('photos that would be imported', len(kept))
                continue
            items = self.photo_items(kept, member_of)
            print(f'page {number}: {len(page)} assets, {len(items)} ready', file=sys.stderr)
            if not self.send(SOURCE, items):
                return False
        if listed != expected:
            self.report.note('paging', f'Immich said {expected} assets and {listed} were listed')
        return True


def _external_map(text: str) -> tuple[str, str] | None:
    source, _, target = text.partition('=')
    absolute = source.startswith('/') and target.startswith('/')
    return (source.rstrip('/') or '/', target.rstrip('/') or '/') if absolute else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--project', required=True, help='the library project slug')
    parser.add_argument('--url', required=True, help='the Immich address, e.g. http://immich:2283')
    parser.add_argument('--key-file', type=Path, required=True, help='a file holding the API key')
    parser.add_argument('--landing', type=Path, help='a folder for the downloaded originals')
    parser.add_argument(
        '--external-path',
        metavar='IMMICH_PREFIX=API_PREFIX',
        help='an external library as the API sees it',
    )
    parser.add_argument('--api-base', default='http://localhost:4603', help='the API address')
    api_auth.add_api_key_argument(parser)
    parser.add_argument('--report', type=Path, help='write the report as JSON here')
    parser.add_argument('--timeout', type=float, default=120.0, help='seconds for one call')
    parser.add_argument('--pause', type=float, default=0.2, help='seconds between pages')
    parser.add_argument('--any-version', action='store_true', help='skip the Immich release check')
    parser.add_argument(
        '--dry-run', action='store_true', help='list and count; download, ingest and send nothing'
    )
    return parser


def immich_api_url(text: str) -> str | None:
    """``--url`` as the API root (``.../api``), or ``None`` when it is not an http or https address."""
    parts = urlsplit(text)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        return None
    path = parts.path.rstrip('/')
    return f'{parts.scheme}://{parts.netloc}{path if path.endswith("/api") else path + "/api"}'


def run(
    argv: list[str] | None = None,
    *,
    api_factory: Callable[[str, str, float], common.ImportApi] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> int:
    args = _parser().parse_args(argv)
    base = immich_api_url(args.url)
    external = _external_map(args.external_path) if args.external_path else None
    if base is None:
        return common.fail('--url must be an http or https address', EXIT_BAD_OPTION)
    if args.external_path and external is None:
        return common.fail(
            '--external-path is IMMICH_PREFIX=LOCAL_PREFIX, both absolute', EXIT_BAD_OPTION
        )
    if args.landing is None and external is None:
        return common.fail(
            'give --landing (downloads) or --external-path (read in place)', EXIT_BAD_OPTION
        )
    key = read_key(args.key_file)
    if key is None:
        return common.fail(f'the key file {args.key_file} is missing or empty', EXIT_PRECONDITION)
    place = Placement(args.landing, external)
    report = common.Report()
    immich = Immich(base, key, args.timeout, transport)
    try:
        immich.check_version(any_version=args.any_version)
        api: common.ImportApi | None = (
            None
            if args.dry_run
            else (api_factory or common.http_api_factory(args))(
                args.api_base, args.project, args.timeout
            )
        )
        if api is not None:
            common.upload_limits(
                api
            )  # refuse now when the product takes no uploads, not after a download
        importer = Importer(immich, api, place, report, args.pause)
        albums, member_of = importer.album_refs()
    except (ImmichError, common.UploadError) as exc:
        return common.fail(str(exc), EXIT_PRECONDITION)
    try:
        sent = importer.send('immich', albums) and importer.photos(member_of)
    except ImmichError as exc:
        report.note('immich call failed', str(exc))
        sent = False
    finally:
        immich.close()
    print(report.render())
    if args.report is not None:
        report.write(args.report)
    failed = any(
        report.counts.get(name) for name in ('ingest failed', DOWNLOAD_FAILED, NOT_READ, 'refused')
    )
    return EXIT_FAILED if failed or not sent else 0


if __name__ == '__main__':
    raise SystemExit(run())
