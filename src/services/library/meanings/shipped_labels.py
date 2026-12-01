"""The shipped labels of the meanings in the shipped languages: ``examples/meanings/labels.json``.

A library gets the shipped set of meanings copied once and the copy is never read again
(:mod:`src.services.library.meanings.template`), so a label added to ``default.json`` would never reach a
library made before it. These labels are read at match time instead: :func:`document.named_by` falls back to
them after the library's own label of the language, and a label the person edited always wins. Chip labels,
the browse screen and memory words are served in the library's language, English only today, so they do not
read this file yet.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, get_args

from src.domain.query_sentence_text import shipped_languages
from src.schemas.curation.library_create import MeaningKind
from src.services.config_store import templates


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

_DIR: Final = Path(__file__).resolve().parents[4] / 'examples' / 'meanings'
NAME: Final = 'labels'
SHIPPED_SET: Final = 'default'


class ShippedLabelsError(RuntimeError):
    """The labels file is missing or does not fit the shipped set (a broken install)."""


def validated(
    raw: Mapping[str, Any], meanings: Collection[str], languages: Collection[str]
) -> dict[str, dict[str, dict[str, str]]]:
    """``raw`` as ``{"meanings": {name: {code: label}}, "group_labels": {kind: {code: label}}}``.

    Raises:
        ShippedLabelsError: a name that is no meaning of the shipped set, a kind that is no meaning kind,
            a code that is no shipped language, or an empty label.
    """
    out: dict[str, dict[str, dict[str, str]]] = {}
    for section, allowed in (
        ('meanings', set(meanings)),
        ('group_labels', set(get_args(MeaningKind))),
    ):
        table = raw.get(section)
        if not isinstance(table, dict):
            msg = f'{NAME}.json has no "{section}" object'
            raise ShippedLabelsError(msg)
        for name, labels in table.items():
            if name not in allowed:
                msg = f'{NAME}.json {section}: {name!r} is not one of the shipped {section}'
                raise ShippedLabelsError(msg)
            for code, label in labels.items():
                if code not in languages or not isinstance(label, str) or not label.strip():
                    msg = f'{NAME}.json {section}.{name}: {code!r} is not a shipped language with a label'
                    raise ShippedLabelsError(msg)
        out[section] = table
    return out


@cache
def overlay() -> dict[str, dict[str, dict[str, str]]]:
    """The validated file: ``meanings`` (name, then code, then label) and ``group_labels`` (kind, then
    code, then heading). The headings wait for the lane that serves a second screen language."""
    raw = templates.load_template(_DIR, NAME)
    shipped = templates.load_template(_DIR, SHIPPED_SET)
    if raw is None or shipped is None:
        msg = f'{NAME}.json or {SHIPPED_SET}.json is missing or unreadable'
        raise ShippedLabelsError(msg)
    names = [m['name'] for m in shipped['meanings']]
    return validated(raw, names, shipped_languages())


def meaning_label(name: str, language: str) -> str | None:
    """The shipped label of the meaning ``name`` in ``language``; ``None`` for English, a language
    without one, or a meaning added after this file."""
    return overlay()['meanings'].get(name, {}).get(language)
