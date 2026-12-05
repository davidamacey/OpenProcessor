"""The import rows' two sources, one class each: what a run brings in and how the source is changed (lane K2).

The imports row (``_eval_rows_intake.row_imports``) scores the same fields and bars for both sources, so it
asks a source for three things only: ``bring_in`` (one run of the product's own import script, the answer
being the image ids by file stem and the items it sent), ``change_source`` (change the description of items
at the source and bring the change in) and nothing else.

Takeout: ``scripts/library/import_takeout.py`` reads a folder; the row changes the source by sending the
items again with a new description, as the script would after the file changed.

Immich: ``scripts/library/import_immich.py`` reads a running Immich (the seeded throwaway bench stack,
``immich_stack.py``); the row changes the source with ``PUT /assets/{id}`` (Immich v3.4.2 OpenAPI file,
``UpdateAssetDto.description``) and runs the import again. The key is read from a file by path and never
printed.
"""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING, Any, Protocol

from scripts.bench import _eval_wire_ch9 as wire
from scripts.bench._eval_api import refuse
from scripts.bench._eval_sets_ch9 import read_manifest
from scripts.library import import_immich as immich
from scripts.library._import_common import Report, UploadError


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from scripts.bench._eval_api import Api
    from scripts.bench._eval_run_ch9 import Run

IMPORT_BATCH_MAX = 500
TAKEOUT_SET = 'takeout'
IMMICH_SET = 'immich'
IMMICH_FAILED = ('ingest failed', immich.DOWNLOAD_FAILED, immich.NOT_READ, 'refused')


class ImportSource(Protocol):
    """What the imports row needs of a source."""

    kind: str

    def bring_in(self, report: Report) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """One import run: the image id of each photo by file stem, and the items the run sent."""
        ...

    def change_source(self, items: Sequence[dict[str, Any]], description: str) -> None:
        """Set ``description`` on ``items`` at the source and bring it in."""
        ...


def stem(path: str) -> str:
    return path.rsplit('/', 1)[-1].rsplit('.', 1)[0]


def post_batches(api: Api, kind: str, items: list[dict[str, Any]]) -> dict[str, int]:
    """Send ``items`` in batches of the route's maximum; the summed counts of the answers."""
    total = {'n_items': 0, 'written': 0, 'unchanged': 0, 'kept_person_change': 0}
    for start in range(0, len(items), IMPORT_BATCH_MAX):
        answer = api.post(
            wire.format_path(wire.IMPORT_BATCH, kind=kind),
            {'items': items[start : start + IMPORT_BATCH_MAX]},
        )
        for key in total:
            total[key] += answer[key]
    return total


class TakeoutSource:
    kind = TAKEOUT_SET

    def __init__(self, run: Run) -> None:
        self.run = run

    def bring_in(self, report: Report) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """One run of the product's Takeout import script over the takeout set: it pairs each photo with its
        metadata file, uploads the photos and sends the batches. A run that could not put every photo in stops
        the row."""
        from scripts.library import import_takeout as takeout

        root = takeout.library_root(self.run.work.under(TAKEOUT_SET))
        if root is None:
            refuse(
                'the takeout set holds no Google Photos folder: run --prepare --set takeout first'
            )
        try:
            photos, items, sent = takeout.import_library(
                self.run.api, root, re.compile(takeout.DEFAULT_YEAR_PATTERN), report
            )
        except UploadError as exc:
            refuse(str(exc))
        if not sent or report.counts.get('ingest failed'):
            refuse(f'the takeout import did not finish:\n{report.render()}')
        ids = {stem(c.relpath): image_id for image_id, p in photos.items() for c in p.copies}
        return ids, items

    def change_source(self, items: Sequence[dict[str, Any]], description: str) -> None:
        post_batches(self.run.api, TAKEOUT_SET, [{**i, 'description': description} for i in items])


class ImmichSource:
    kind = IMMICH_SET

    def __init__(self, run: Run) -> None:
        if run.immich is None:
            refuse('the Immich import needs --immich-url, --immich-key-file and --immich-landing')
        self.run = run
        self.config = run.immich
        base = immich.immich_api_url(self.config.url)
        key = immich.read_key(self.config.key_file)
        if base is None:
            refuse('--immich-url must be an http or https address')
        if key is None:
            refuse(f'the Immich key file {self.config.key_file} is missing or empty')
        self.base, self.key = base, key

    @contextlib.contextmanager
    def _client(self) -> Iterator[immich.Immich]:
        client = immich.Immich(self.base, self.key, self.run.timeout)
        try:
            client.check_version(any_version=False)
            yield client
        except immich.ImmichError as exc:
            refuse(str(exc))  # the text never holds the key
        finally:
            client.close()

    def bring_in(self, report: Report) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """One run of the product's Immich import script (``scripts/library/import_immich.py``) over the seeded
        Immich, originals downloaded into ``--immich-landing``. A run that failed on any photo stops the row."""
        recorded: list[tuple[dict[str, Any], dict[str, Any]]] = []
        place = immich.Placement(self.config.landing, None)
        with self._client() as client:
            importer = immich.Importer(client, self.run.api, place, report, 0.0, recorded)
            try:
                albums, member_of = importer.album_refs()
                sent = importer.send(immich.SOURCE, albums) and importer.photos(member_of)
            except UploadError as exc:
                refuse(str(exc))
        if not sent or any(report.counts.get(name) for name in IMMICH_FAILED):
            refuse(f'the immich import did not finish:\n{report.render()}')
        ids = {stem(str(a['originalFileName'])): str(item['image_id']) for a, item in recorded}
        return ids, [*albums, *(item for _, item in recorded)]

    def change_source(self, items: Sequence[dict[str, Any]], description: str) -> None:
        with self._client() as client:
            for item in items:
                client.request(
                    'PUT', f'/assets/{item["source_ref"]}', json={'description': description}
                )
        self.bring_in(Report())


SOURCES: dict[str, Callable[[Run], ImportSource]] = {
    TAKEOUT_SET: TakeoutSource,
    IMMICH_SET: ImmichSource,
}


def source_for(run: Run) -> ImportSource:
    return SOURCES[run.import_kind](run)


def truth_items(run: Run) -> dict[str, dict[str, Any]]:
    """The set's own truth: the details each photo of the source was made with."""
    return dict(read_manifest(run.work, run.import_kind)['truth']['items'])
