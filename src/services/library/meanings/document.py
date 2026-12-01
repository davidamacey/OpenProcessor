"""The document ``default`` of kind ``meaning_set``: its thresholds for a model and its words.

Read through the config store (``research_kinds.get_document``), validated again with the body model, so
a document an older release stored never reaches a reader half-checked. Labels and headings are served
in the library's ``language``, else English; nothing here is a word of the screen.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from src.domain.meanings import Limits, resolve_limits
from src.domain.search_floor import phrase_floor
from src.schemas.curation.meaning_set import MeaningEntry, MeaningSetBody
from src.services.config_store import research_kinds
from src.services.library.meanings import shipped_labels


if TYPE_CHECKING:
    from src.schemas.curation.library_create import MeaningKind


KIND: Final = 'meaning_set'
DOCUMENT: Final = 'default'
FALLBACK_LANGUAGE: Final = 'en'


@dataclass(frozen=True)
class LoadedSet:
    """The document at the revision read."""

    body: MeaningSetBody
    revision: int

    def entry(self, name: str) -> MeaningEntry | None:
        return next((m for m in self.body.meanings if m.name == name), None)


async def load_set() -> LoadedSet | None:
    """The bound project's document ``default``; ``None`` while it has none (or one that no longer fits
    the body model: the library then has no meanings, and a save of a valid one brings them back)."""
    doc = await research_kinds.get_document(KIND, DOCUMENT)
    if doc is None:
        return None
    try:
        return LoadedSet(MeaningSetBody.model_validate(doc.body), doc.revision)
    except ValidationError:
        return None


def limits_for(body: MeaningSetBody, model: str) -> dict[str, Limits | None]:
    """The limits of every meaning for ``model`` (``key@version``): its own entry, else the encoder's
    phrase floor, else ``None`` (not scored)."""
    floor = phrase_floor(model)
    result: dict[str, Limits | None] = {}
    for m in body.meanings:
        own = m.thresholds.get(model)
        result[m.name] = resolve_limits(
            None if own is None else (own.photo, own.group),
            floor=floor,
            keep_out=None if own is None else own.keep_out,
            keep_out_text_min=None if own is None else own.keep_out_text_min,
        )
    return result


def n_not_measured(body: MeaningSetBody, model: str) -> int:
    """How many meanings have no entry of their own for ``model``."""
    return sum(1 for m in body.meanings if model not in m.thresholds)


def label_in(labels: dict[str, str], language: str) -> str | None:
    """The text for ``language``, else English, else ``None``."""
    return labels.get(language) or labels.get(FALLBACK_LANGUAGE)


def label_of(entry: MeaningEntry | None, name: str, language: str) -> str:
    """The label of a meaning in the language; its name when the document no longer holds it."""
    return name if entry is None else (label_in(entry.labels, language) or name)


def heading_of(body: MeaningSetBody, kind: MeaningKind, language: str) -> str:
    """The heading of a kind on the browse screen; the kind's own name when the document has none."""
    labels = body.group_labels.get(kind)
    return kind if labels is None else (label_in(labels, language) or kind)


def _fold(text: str) -> str:
    """Case, accents and punctuation folded, the way the sentence parser folds what is typed."""
    plain = unicodedata.normalize('NFKD', text.casefold())
    unmarked = ''.join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r'[\W_]+', ' ', unmarked).strip()


def named_by(body: MeaningSetBody, words: str, language: str) -> str | None:
    """The meaning a typed query names: its name, its label in the language (the library's own, else the
    shipped one of :mod:`shipped_labels`) or in English, or one of its phrases, compared folded; the
    first such meaning in the document's order. A label the person edited wins over the shipped one."""
    wanted = _fold(words)
    if not wanted:
        return None
    for m in body.meanings:
        own = m.labels.get(language) or shipped_labels.meaning_label(m.name, language)
        spoken = {
            _fold(m.name),
            *(_fold(t) for t in m.phrases),
            *(_fold(t) for t in (own, m.labels.get(FALLBACK_LANGUAGE)) if t),
        }
        if wanted in spoken:
            return m.name
    return None


__all__ = [
    'DOCUMENT',
    'FALLBACK_LANGUAGE',
    'KIND',
    'LoadedSet',
    'heading_of',
    'label_in',
    'label_of',
    'limits_for',
    'load_set',
    'n_not_measured',
    'named_by',
]
