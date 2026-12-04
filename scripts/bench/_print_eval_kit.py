"""The pieces every row of the print kit shares: the registered bars, the API client, documents and their cases.

``BARS`` is the table of pre-registered bars (chapter file section 5); a row applies one with ``verdict``. A document is
made with ``create`` (``POST {L}/prints`` and its layout job), exported with ``export`` and downloaded with
``download``; ``Kit.make`` does the three and records a ``Case`` so the rows that read outputs (``faces``,
``resolution``, ``vision``) find it. Routes and models are those of ``chapters/12_lanes/INTERFACE.md`` sections 11, 12.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

from scripts.bench import _print_rules as rules
from scripts.bench._eval_api import Api, Bar, HttpApi, judge, paged, refuse, wait_job
from src.domain.derived_keys import variant


if TYPE_CHECKING:
    import argparse

    import httpx


KIT_ALBUM = 'Prints kit: 300 photos'
JOB_TIMEOUT = 1800.0
EXPORT_TIMEOUT = 2400.0
HTTP_UNPROCESSABLE = 422
BOOK_MEMORIES = 3  # per library: the largest memories
# the levels at which a person rule leaves that person out of every created output (src/domain/library_visibility.py)
LEFT_OUT_LEVELS = ('block', 'hide')
# the print ladder of INTERFACE section 3 fact 4 (a crop's long side); L-LO owns the constant in the product
PRINT_LADDER = (1200, 1500, 1800, 2100, 2400, 3000, 3600, 4200, 4800, 6000, 7200, 8192)


CURATION_CONTRACT = Path(__file__).resolve().parents[2] / 'contracts' / 'openapi' / 'curation.json'


CONTRACT_PROJECT_ROOT = '/curation/projects/{project}'
"""The root of the curation contract's path keys (a JSON key of the contract, not a url: requests use the
configured API prefix)."""
CURSOR_PARAMS = ('cursor', 'after')  # the names the contract's lists take a next_cursor by


def route_page_limit(path: str) -> int:
    """The ``limit`` maximum the contract gives ``GET {L}<path>``; a page larger than it is refused with 422."""
    paths = json.loads(CURATION_CONTRACT.read_text())['paths']
    operation = paths[CONTRACT_PROJECT_ROOT + path]['get']
    limit = next(p for p in operation['parameters'] if p['name'] == 'limit')
    return int(limit['schema']['maximum'])


def route_cursor_param(path: str) -> str:
    """The query name ``GET {L}<path>`` takes the previous page's ``next_cursor`` by in the contract (``cursor`` or
    ``after``); a list that names neither stops the run."""
    paths = json.loads(CURATION_CONTRACT.read_text())['paths']
    names = {p['name'] for p in paths[CONTRACT_PROJECT_ROOT + path]['get']['parameters']}
    for name in CURSOR_PARAMS:
        if name in names:
            return name
    raise SystemExit(f'GET {path} names no cursor parameter in the contract')


def _zero(name: str, minimum: int, bound: float = 1.0) -> Bar:
    """A bar of "0 of n": the count must be 0 on at least ``minimum`` items."""
    return Bar(name, 0.0, bound, 'upper', minimum)


# Registered before any call (the chapter file section 5); a test reads this table without running a row.
_BARS = (
    _zero('book_pdf_rules', BOOK_MEMORIES),  # every PDF passes the 8 rules
    _zero('book_page_range', BOOK_MEMORIES),  # page count in the profile's range and step
    _zero('book_titles', BOOK_MEMORIES),  # the title page and every chapter title are present
    _zero('book_disk_ladder_left', BOOK_MEMORIES),  # ladder-size crops left in the derived store
    _zero(
        'book_disk_earlier_changed', BOOK_MEMORIES
    ),  # a crop of an earlier slideshow gone or changed
    _zero('sources_pdf_rules', 3),  # album, range and selection books pass the rules
    _zero('sources_near_copies', 3),  # two photos of one near-copy stack in one book
    _zero('sources_order', 3),  # photos out of the source's order
    _zero('sources_too_few', 1),  # a source below the profile's minimum is refused with 0 files
    _zero('faces_cut', 300, bound=0.01),  # grown faces cut, over at least 300 placed faces
    _zero(
        'resolution_mismatch', 12
    ),  # served ppi against the ppi measured in the PDF, within 1 percent
    _zero('resolution_enlarged', 12),  # images enlarged
    _zero('resolution_unlisted', 1),  # soft and low slots missing from the export warnings
    _zero('profiles_boxes', 4),  # media, trim and bleed boxes equal the profile within 0.01 mm
    _zero('profiles_structure', 4),  # covers, first-page side and gutter side by profile
    _zero('eligibility_not_stale', 1),  # an excluded person's slots served stale
    _zero('eligibility_export_refused', 1),  # export answers print_stale_slots and writes nothing
    _zero('eligibility_file_gone', 1),  # the earlier output's file answers 410 print_output_stale
    _zero('eligibility_after_relayout', 1),  # photos of the person left after the relayout
    _zero('calendar_grid', 12),  # month grids that differ from calendar.Calendar
    _zero('calendar_holidays', 1),  # listed holidays missing from their day cell
    _zero('calendar_birthdays', 5),  # planted birthdays missing, or any with birthdays off
    _zero(
        'calendar_month_photo', 12
    ),  # months whose source holds a photo of the month and show another
    _zero('prints_size', 6),  # pixels round(inches x 300) within 1, aspect within 0.5 percent
    _zero('prints_tags', 6),  # sRGB profile and 300 ppi read back, no EXIF or GPS tags
    _zero('prints_zip', 1),  # the zip lists exactly the chosen photos times sizes
    _zero('sheets_contact', 1),  # every photo once, in order, file name and date on the page
    _zero(
        'sheets_collage_coverage', 1
    ),  # live area covered at least 0.90 (the row's 24 photos; 5 to 9 report true coverage)
    _zero('sheets_collage_aspect', 1),  # an image whose aspect differs from its box
    _zero('sheets_collage_crop', 1),  # a crop over 8 percent
    Bar('vision_pages_good', 0.90, 0.0, 'lower', 6),  # at least 0.90 of pages rated good
    _zero(
        'vision_defect_pages', 6
    ),  # pages with a cut face, text over a face, stretched photo, empty slot,
    # text cut or off the page, unreadable caption, or a missing-glyph box
    _zero(
        'vision_ssim_below_95', 1
    ),  # placed pictures that differ from the cut the layout asked for (SSIM under 0.95)
)
BARS = MappingProxyType({bar.name: bar for bar in _BARS})
assert len(BARS) == len(_BARS)


class Prints(Api, Protocol):
    def get_bytes(self, path: str) -> bytes: ...
    def patch(self, path: str, body: dict[str, Any]) -> Any: ...
    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> httpx.Response: ...


class PrintApi(HttpApi):
    """``HttpApi`` plus a file download and a call whose status is read, not raised."""

    def get_bytes(self, path: str) -> bytes:
        response = self._client.get(self._prefix + path)
        response.raise_for_status()
        return response.content

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
        return self._client.request(method, self._prefix + path, json=body)


def verdict(name: str, k: int, n: int, identities: int = 0) -> dict[str, Any]:
    """The registered bar ``name`` applied to ``k`` in ``n``."""
    return judge(BARS[name], k, n, identities)


def not_measured(name: str, reason: str) -> dict[str, Any]:
    return {'bar': name, 'verdict': 'not_measured', 'reason': reason}


# ------------------------------------------------------------------ documents


@dataclass
class Case:
    """One document the kit made and exported, recorded for the rows that read outputs."""

    library: str
    row: str
    label: str
    print_id: str
    kind: str
    media: str
    file: str
    extra: dict[str, Any] = field(default_factory=dict)


class Cases:
    """``<work>/cases/<project>.json``: the documents of this library, appended by the rows that make them."""

    def __init__(self, work: Path, project: str) -> None:
        self.path = work / 'cases' / f'{project}.json'

    def all(self) -> list[Case]:
        return [Case(**c) for c in json.loads(self.path.read_text())] if self.path.is_file() else []

    def drop_row(self, row: str) -> None:
        """Forget every document ``row`` recorded: a row that remakes its set (the books of the largest memories, whose
        ids change when the memories are built again) must not leave the earlier set for the rows that read them."""
        if self.path.is_file():
            self.path.write_text(json.dumps([asdict(c) for c in self.all() if c.row != row]))

    def add(self, case: Case) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        kept = [c for c in self.all() if (c.row, c.label) != (case.row, case.label)]
        self.path.write_text(json.dumps([asdict(c) for c in [*kept, case]]))


class RowError(Exception):
    """A document could not be made or exported; the row names it and the run goes on."""


def error_code(response: httpx.Response) -> str:
    """The error code a refusal names (``print_too_few_photos``): its ``code`` field, else the first ``print_`` word."""
    try:
        body = response.json()
    except ValueError:
        return ''
    flat = json.dumps(body)
    if isinstance(body, dict):
        for key in ('code', 'error'):
            if isinstance(body.get(key), str):
                return str(body[key])
        detail = body.get('detail')
        if isinstance(detail, dict) and isinstance(detail.get('code'), str):
            return str(detail['code'])
    found = re.search(r'print_[a-z_]+', flat)
    return found.group(0) if found else ''


def create(api: Prints, body: dict[str, Any], timeout: float = JOB_TIMEOUT) -> dict[str, Any]:
    """``POST {L}/prints``, the layout job, then the document; ``RowError`` when the layout ends in anything but ``completed``."""
    started = api.post('/library/prints', body)
    status = wait_job(api, started['job_id'], timeout)
    if status != 'completed':
        raise RowError(f'the layout job of {started["print_id"]} ended {status}')
    return dict(api.get(f'/library/prints/{started["print_id"]}'))


def export(api: Prints, print_id: str, timeout: float = EXPORT_TIMEOUT) -> dict[str, Any]:
    """``POST {L}/prints/{id}/export``, its job, then ``GET .../output``; ``RowError`` unless the output is ``done``."""
    started = api.post(f'/library/prints/{print_id}/export', {})
    if started.get('job_id'):
        wait_job(api, started['job_id'], timeout)
    output = dict(api.get(f'/library/prints/{print_id}/output'))
    if output.get('status') != 'done':
        raise RowError(f'the export of {print_id} is {output.get("status")}')
    return output


def download(api: Prints, print_id: str, output: dict[str, Any], folder: Path) -> Path:
    """The output's file (``GET .../output/file``) written to ``folder/<print_id>.<pdf|zip>``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{print_id}.{output["media"]}'
    path.write_bytes(api.get_bytes(f'/library/prints/{print_id}/output/file'))
    return path


def page_texts(document: dict[str, Any]) -> list[list[str]]:
    """The texts of each page in layout order, the empty ones left out (they print nothing)."""
    return [[t['text'] for t in page['texts'] if t['text']] for page in document['pages']]


def placed_slots(document: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(page, slot)`` of every slot holding a photo, in drawing order."""
    return [(p, s) for p in document['pages'] for s in p['slots'] if s.get('image_id')]


def findings_line(label: str, found: list[rules.Finding]) -> str:
    kinds = sorted({f'rule {f.rule}' for f in found})
    return (
        f'{label}: {len(found)} findings ({", ".join(kinds)})' if found else f'{label}: 0 findings'
    )


def text_matches(shown: str, wanted: str) -> bool:
    """A served text, or the same cut to its box with an ellipsis."""
    cut = shown.rstrip('.…').rstrip()
    return shown == wanted or (shown != cut and wanted.startswith(cut))


def in_page_range(pages: int, profile: dict[str, Any]) -> bool:
    return bool(
        profile['min_pages'] <= pages <= profile['max_pages']
        and (pages - profile['min_pages']) % profile['page_step'] == 0
    )


# ------------------------------------------------------------------ the derived store (the Disk bar)


def derived_listing(root: Path | None) -> dict[str, tuple[int, int]]:
    """Every crop file of the derived store: its path below ``root`` -> (size, mtime in ns)."""
    if root is None:
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob('*.jpg')
    }


def ladder_variants() -> frozenset[str]:
    """The variant names of a crop asked at a ladder size with no padding (``crop_name`` of ``max_side`` = a rung)."""
    return frozenset(variant(0.0, 0, side) for side in PRINT_LADDER)


def disk_findings(
    before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]
) -> tuple[list[str], list[str]]:
    """``(ladder crops left, earlier crops gone or changed)`` between two listings of the derived store."""
    ladder = ladder_variants()
    left = [
        name
        for name in after
        if name not in before and Path(name).stem.rsplit('_', 1)[-1] in ladder
    ]
    changed = [name for name, stat in before.items() if after.get(name) != stat]
    return left, changed


# ------------------------------------------------------------------ the run


class Kit:
    """The run: the API, the folders and the documents of one library."""

    def __init__(self, api: Prints, args: argparse.Namespace) -> None:
        self.api = api
        self.project: str = args.project
        self.work: Path = args.work
        self.derived: Path | None = args.derived_root
        self.vision: str | None = 'prepare' if args.prepare else 'score' if args.score else None
        self.cases = Cases(self.work, self.project)
        self.outputs = self.work / 'outputs' / self.project
        self.profiles: dict[str, Any] = {}
        self._photos: dict[str, dict[str, Any]] = {}

    def profile(self, profile_id: str | None = None) -> dict[str, Any]:
        if not self.profiles:
            self.profiles = self.api.get('/library/prints/profiles')
        wanted = profile_id or self.profiles['default_profile_id']
        return next(p for p in self.profiles['profiles'] if p['profile_id'] == wanted)

    def body(
        self, kind: str, source: dict[str, Any], options: dict[str, Any], **over: Any
    ) -> dict[str, Any]:
        profile = self.profile(over.pop('profile_id', None))
        return {
            'kind': kind,
            'source': source,
            'profile_id': profile['profile_id'],
            'page_size_id': over.pop('page_size_id', profile['page_size_ids'][0]),
            'title': over.pop('title', None),
            'options': {'kind': kind, **options},
        }

    def make(
        self, row: str, label: str, body: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], Path]:
        """Create, export and download one document; record it, with its timings, as a case of ``row``."""
        started = time.monotonic()
        document = create(self.api, body)
        laid_out = time.monotonic()
        output = export(self.api, document['print_id'])
        exported = time.monotonic()
        path = download(self.api, document['print_id'], output, self.outputs)
        timings = {
            'layout_s': laid_out - started,
            'export_s': exported - laid_out,
            'pages': len(document['pages']),
            'bytes': path.stat().st_size,
            'layout_revision': output['layout_revision'],
        }
        self.cases.add(
            Case(
                self.project,
                row,
                label,
                document['print_id'],
                body['kind'],
                output['media'],
                str(path),
                timings,
            )
        )
        return document, output, path

    def check_pdf(
        self, document: dict[str, Any], path: Path, profile: dict[str, Any]
    ) -> list[rules.Finding]:
        return rules.check_all(
            path,
            standard=profile['standard'],
            bleed=profile['bleed_mm'] > 0,
            images=[
                rules.ExpectedImage(None, slot['ppi']) for _page, slot in placed_slots(document)
            ],
            texts=page_texts(document),
        )

    def refuse_left_out_people(self, person_ids: set[str] | None = None) -> None:
        """Stop the run when an enabled person rule leaves a person out of the documents about to be made.

        A created output (book, calendar, sheet, print) leaves out every person a ``block`` or ``hide`` rule names, so
        a row run over such a rule would count photos and birthdays that are missing by the rule, not by a fault.
        ``person_ids`` narrows the check to the people the row plants or counts; ``None`` means any person.
        """
        found = [
            r
            for r in self.api.get('/library/exclusions')['rules']
            if r['subject_kind'] == 'person'
            and r['enabled']
            and r['level'] in LEFT_OUT_LEVELS
            and (person_ids is None or r['subject']['person_id'] in person_ids)
        ]
        if found:
            commands = ', '.join(f'DELETE /library/exclusions/{r["rule_id"]}' for r in found)
            refuse(
                f'{len(found)} person rule(s) leave people out of every document this row makes, so its counts would '
                f'be wrong: remove them first ({commands})'
            )

    def photo(self, image_id: str) -> dict[str, Any]:
        """One photo as served (``GET {L}/photos/{image_id}``), read once."""
        if image_id not in self._photos:
            self._photos[image_id] = dict(self.api.get(f'/library/photos/{image_id}'))
        return self._photos[image_id]

    def taken(self, image_id: str) -> str:
        return str(self.photo(image_id)['capture']['taken_local'])

    @property
    def plan(self) -> dict[str, Any]:
        """``plan.json`` of ``--prepare``: the album's files, the year and the birth dates."""
        path = self.work / 'plan.json'
        if not path.is_file():
            refuse(f'{path} is missing: run --prepare first')
        return dict(json.loads(path.read_text()))

    def album(self) -> tuple[str, list[str]]:
        """The kit's album: its id and the image ids in its served order (made by the library step)."""
        found = next(
            (a for a in paged(self.api, '/library/albums', 'albums') if a['title'] == KIT_ALBUM),
            None,
        )
        if found is None:
            refuse(f'the album {KIT_ALBUM!r} is missing: the library step makes it')
        order = [
            t['image_id']
            for t in paged(self.api, f'/library/albums/{found["album_id"]}/photos', 'photos')
        ]
        return str(found['album_id']), order
