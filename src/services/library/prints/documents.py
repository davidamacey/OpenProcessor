"""The print documents a person creates and reads (``INTERFACE.md`` sections 10 and 11): the profiles and
templates the create dialog offers, and the documents themselves.

Every sentence comes from :mod:`src.domain.print_words`; the catalogue and the templates are the data files
(``examples/print/profiles.json``, ``templates.json``). Routes call one function of this module each.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.session import project_tx
from src.domain import print_words
from src.domain.print_defaults import paper_size_of
from src.domain.print_geometry import PrintCatalogue, Profile, load_catalogue
from src.domain.print_layout import Template, load_templates
from src.schemas.curation.library_prints import (
    PageSize,
    PrintKindInfo,
    PrintProfile,
    PrintProfiles,
    PrintSize,
    PrintTemplate,
    PrintTemplates,
    TemplateSlot,
    TemplateText,
)
from src.services.library import settings as library_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_prints import PrintKind

DEFAULT_PROFILE_ID = 'office'
"""The profile of an office printer: the one that takes every kind and needs no shop."""


def _profile(p: Profile) -> PrintProfile:
    return PrintProfile(
        profile_id=p.profile_id,
        title=p.title,
        description=p.description,
        kinds=list(p.kinds),
        standard=p.standard,
        bleed_mm=p.bleed_mm,
        safe_mm=p.safe_mm,
        gutter_mm=p.gutter_mm,
        page_size_ids=list(p.page_size_ids),
        min_pages=p.min_pages,
        max_pages=p.max_pages,
        page_step=p.page_step,
        cover_pages=p.cover_pages,
        first_page_side=p.first_page_side,
        summary=print_words.profile_summary(p.standard, p.bleed_mm),
        source_url=p.source_url,
        checked_on=p.checked_on,
    )


def profiles_wire(catalogue: PrintCatalogue, holiday_country: str | None) -> PrintProfiles:
    """The profiles route's answer: the catalogue with the defaults of the library's country (paper size)."""
    paper = paper_size_of(holiday_country)
    return PrintProfiles(
        kinds=[
            PrintKindInfo(kind=kind, label=label, description=description)
            for kind, (label, description) in print_words.KIND_WORDS.items()
        ],
        profiles=[_profile(p) for p in catalogue.profiles],
        page_sizes=[
            PageSize(
                page_size_id=s.page_size_id,
                title=s.title,
                width_mm=s.width_mm,
                height_mm=s.height_mm,
            )
            for s in catalogue.page_sizes
        ],
        print_sizes=[
            PrintSize(
                print_size_id=s.print_size_id,
                title=s.title,
                width_mm=s.width_mm,
                height_mm=s.height_mm,
            )
            for s in catalogue.print_sizes
        ],
        default_profile_id=DEFAULT_PROFILE_ID,
        default_page_size_id=f'{paper}_portrait',
    )


async def profiles(session: AsyncSession, project: uuid.UUID) -> PrintProfiles:
    """``GET {L}/prints/profiles``: every profile, page size and print size, with this library's defaults."""
    async with project_tx(session, project):
        values = await library_settings.read_values(session, project)
    return profiles_wire(load_catalogue(), values.holiday_country)


def _template(t: Template) -> PrintTemplate:
    return PrintTemplate(
        template_id=t.template_id,
        kind=t.kind,
        role=t.role,
        title=t.title,
        n_photos=t.n_photos,
        slots=[TemplateSlot(box=list(s.box), to_trim=sorted(s.to_trim)) for s in t.slots],
        texts=[
            TemplateText(
                role=x.role,
                box=list(x.box),
                max_chars=x.max_chars,
                alt_box=None if x.alt_box is None else list(x.alt_box),
                for_slot=x.for_slot,
            )
            for x in t.texts
        ],
    )


def templates(kind: PrintKind | None) -> PrintTemplates:
    """``GET {L}/prints/templates``: the page templates, of one kind when ``kind`` is given."""
    return PrintTemplates(
        templates=[_template(t) for t in load_templates() if kind is None or t.kind == kind]
    )
