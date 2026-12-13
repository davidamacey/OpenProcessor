"""A stored print document as the routes serve it (``INTERFACE.md`` sections 5, 10 and 11).

Pure functions over the stored ``layout`` (``print_layout/1``) and what the routes read around it: the photos
the document still holds (its member rows), those the created-output rule still lets be printed
(``Eligibility.where_added``), and the wire ids of both. A slot whose photo is not among the eligible ones, or
was erased (its member row is gone), is served ``stale``: no ``image_id``, no ``thumb_url``, no resolution, and
the texts that came from that photo (a caption, a file name, a date, a place) are served empty. Nothing is
read here and no sentence is written here: every sentence is :mod:`src.domain.print_words`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain import print_words
from src.domain.print_geometry import load_catalogue
from src.schemas.curation.library_prints import (
    MAX_WARNINGS,
    PrintCard,
    PrintDocument,
    PrintOutput,
    PrintPage,
    PrintShape,
    PrintSlot,
    PrintText,
    PrintWarning,
)
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.library.prints.layout_job import options_of, source_of
from src.services.privacy.cover_redaction import served
from src.services.privacy.redact_boxes import PhotoRedaction


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from src.db.repos import print_documents as repo, print_outputs
    from src.db.repos.photo_reads import PictureRef


@dataclass(frozen=True)
class Standing:
    """What the routes know of the photos of one document: the ones it holds, the ones that may still be
    printed, the wire id and cache key of each, and the base of the project's served URLs."""

    members: Collection[int]
    eligible: Collection[int]
    pictures: Mapping[int, PictureRef]
    redactions: Mapping[int, PhotoRedaction]
    """What is drawn over each picture of ``pictures`` (the in-app display action of faces and plates)."""
    base: str

    def printable(self, photo_key: int) -> bool:
        """Whether the slot of ``photo_key`` may be printed now."""
        return (
            photo_key in self.members and photo_key in self.eligible and photo_key in self.pictures
        )


def stamp(moment: dt.datetime) -> str:
    """A time as the wire writes it: UTC, to the second."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.UTC)
    return moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def served_slot(slot: Mapping[str, Any], standing: Standing) -> PrintSlot:
    """A stored slot: its geometry and crop always; its photo, thumbnail and resolution only while the photo
    may be printed."""
    key = int(slot['photo_key'])
    stale = not standing.printable(key)
    level = None if stale else str(slot['ppi_level'])
    picture = None if stale else standing.pictures[key]
    image_id = None if picture is None else picture.image_id
    return PrintSlot.model_validate(
        {
            'slot_id': slot['slot_id'],
            'box_mm': slot['box_mm'],
            'image_id': image_id,
            'thumb_url': None if picture is None else picture_thumbnail_url(standing.base, picture),
            **served(PhotoRedaction() if stale else standing.redactions[key]),
            'crop': slot['crop'],
            'fit': slot['fit'],
            'ppi': None if stale else slot['ppi'],
            'ppi_level': level,
            'ppi_words': None if level is None else print_words.RESOLUTION_WORDS[level],
            'locked': slot['locked'],
            'stale': stale,
        }
    )


def served_text(text: Mapping[str, Any], *, blank: bool) -> PrintText:
    """A stored text; ``blank`` for one that came from a photo that may not be printed (served empty)."""
    return PrintText.model_validate(
        {
            **{k: v for k, v in text.items() if k not in ('slot_id', 'edited')},
            'text': '' if blank else text['text'],
        }
    )


def served_page(page: Mapping[str, Any], standing: Standing) -> PrintPage:
    """A stored page with every slot and text served as above."""
    slots = [served_slot(s, standing) for s in page['slots']]
    stale = {s.slot_id for s in slots if s.stale}
    return PrintPage.model_validate(
        {
            'page_id': page['page_id'],
            'role': page['role'],
            'template_id': page['template_id'],
            'slots': [s.model_dump() for s in slots],
            'texts': [
                served_text(t, blank=t.get('slot_id') in stale).model_dump() for t in page['texts']
            ],
            'shapes': [PrintShape.model_validate(sh).model_dump() for sh in page['shapes']],
            'trim_mm': page['trim_mm'],
            'bleed_mm': page['bleed_mm'],
            'safe_mm': page['safe_mm'],
            'gutter_mm': page['gutter_mm'],
            'side': page['side'],
        }
    )


def warnings_note(shown: int, total: int) -> str | None:
    """The served sentence for a warnings list cut at the bound, else ``None``."""
    return print_words.warnings_capped(shown, total) if total > shown else None


def served_warnings(
    layout: Mapping[str, Any], pages: list[PrintPage]
) -> tuple[list[PrintWarning], int]:
    """What the layout said, then each photo that can no longer be printed, then each photo that prints
    soft or low, with the served sentence of each: the first ``MAX_WARNINGS`` and how many there were (a long
    book of small photos warns on nearly every slot; a read never fails on a cap)."""
    out = [PrintWarning.model_validate(w) for w in layout.get('warnings', [])]
    for page in pages:
        out.extend(
            PrintWarning(
                code='print_slot_stale',
                sentence=print_words.SLOT_STALE,
                page_id=page.page_id,
                slot_id=slot.slot_id,
            )
            for slot in page.slots
            if slot.stale
        )
    for page in pages:
        out.extend(
            PrintWarning(
                code=f'print_resolution_{slot.ppi_level}',
                sentence=slot.ppi_words or '',
                page_id=page.page_id,
                slot_id=slot.slot_id,
            )
            for slot in page.slots
            if slot.ppi_level in ('soft', 'low')
        )
    return out[:MAX_WARNINGS], len(out)


def output_warnings(report: Mapping[str, Any] | None) -> tuple[list[PrintWarning], int]:
    """What the export reported, each code with its served sentence, and how many warnings it had (the report
    keeps the first ones; a report from before the count says its own length). A code the words do not know
    is left out."""
    held = (report or {}).get('warnings', [])
    served = [
        PrintWarning(
            code=w['code'],
            sentence=print_words.EXPORT_WARNING_WORDS[w['code']],
            page_id=w.get('page_id'),
            slot_id=w.get('slot_id'),
        )
        for w in held
        if w.get('code') in print_words.EXPORT_WARNING_WORDS
    ]
    return served, max(len(served), int((report or {}).get('warnings_total', len(held))))


def served_output(
    print_id: str, row: print_outputs.OutputRow, base: str, *, stale: bool, progress: float
) -> PrintOutput:
    """The newest output as the routes and ``PrintDocument.output`` carry it. A done output whose file the sweep
    took, or whose document lost a photo (``stale``), reads ``stale``; the link is there only while it is done."""
    gone = row.file_deleted_at is not None or stale
    status = 'stale' if gone and row.status == 'done' else row.status
    warnings, warnings_total = output_warnings(row.report)
    return PrintOutput.model_validate(
        {
            'output_id': row.output_id,
            'status': status,
            'progress': progress,
            'layout_revision': row.layout_revision,
            'media': row.media,
            'size_bytes': row.size_bytes,
            'page_count': row.page_count,
            'warnings': [w.model_dump() for w in warnings],
            'warnings_total': warnings_total,
            'warnings_note': warnings_note(len(warnings), warnings_total),
            'file_url': f'{base}/library/prints/{print_id}/output/file'
            if status == 'done'
            else None,
            'created_at': stamp(row.created_at),
        }
    )


def served_document(
    row: repo.DocumentRow,
    standing: Standing,
    output: print_outputs.OutputRow | None,
    *,
    output_stale: bool = False,
    output_progress: float = 0.0,
) -> PrintDocument:
    """The document: its pages with eligibility applied, its warnings and its newest output (see
    :func:`served_output` for ``output_stale`` and ``output_progress``)."""
    pages = [served_page(p, standing) for p in row.layout.get('pages', [])]
    warnings, warnings_total = served_warnings(row.layout, pages)
    return PrintDocument.model_validate(
        {
            'print_id': row.print_id,
            'kind': row.kind,
            'title': row.title or print_words.KIND_WORDS[row.kind][0],
            'source': source_of(row.source_body).model_dump(exclude_none=True),
            'profile_id': row.profile_id,
            'page_size_id': row.page_size_id,
            'options': options_of(row.options).model_dump(),
            'state': row.state,
            'revision': row.revision,
            'pages': [p.model_dump() for p in pages],
            'warnings': [w.model_dump() for w in warnings],
            'warnings_total': warnings_total,
            'warnings_note': warnings_note(len(warnings), warnings_total),
            'output': (
                None
                if output is None
                else served_output(
                    row.print_id,
                    output,
                    standing.base,
                    stale=output_stale,
                    progress=output_progress,
                ).model_dump()
            ),
        }
    )


def served_card(
    card: repo.CardRow,
    cover: PictureRef | None,
    redaction: PhotoRedaction,
    base: str,
    *,
    output_stale: bool = False,
) -> PrintCard:
    """One document of the list; ``redaction`` is what is drawn over its cover; its newest output reads
    ``stale`` by the rule of the document's own ``output`` when ``output_stale``."""
    catalogue = load_catalogue()
    return PrintCard.model_validate(
        {
            'print_id': card.print_id,
            'kind': card.kind,
            'title': card.title or print_words.KIND_WORDS[card.kind][0],
            'state': card.state,
            'page_count': card.page_count,
            'photo_count': card.n_photos,
            'profile_title': catalogue.profile(card.profile_id).title,
            'page_size_title': catalogue.page_size(card.page_size_id).title,
            'cover_url': None if cover is None else picture_thumbnail_url(base, cover),
            'output_status': 'stale' if output_stale else card.output_status,
            'created_at': stamp(card.created_at),
            'updated_at': stamp(card.updated_at),
            **served(redaction),
        }
    )
