"""The shipped set of meanings, ``examples/meanings/default.json``, and its copy into a library.

A library with no document ``default`` of kind ``meaning_set`` gets the shipped one when the build
runs, but only when the template can be scored for the library's image model (a number of its own for
the model, or the encoder's phrase floor): otherwise nothing is stored and the status says off. The copy
is a normal first save of the document, so the library edits it from there and the template is never
read again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.config_store import research_kinds, templates
from src.services.library.meanings import document


_TEMPLATES_DIR: Final = Path(__file__).resolve().parents[4] / 'examples' / 'meanings'
NAME: Final = 'default'


class TemplateUnreadableError(RuntimeError):
    """The shipped file is missing or does not fit the body model (a broken install)."""


def shipped() -> MeaningSetBody:
    """The shipped set, validated with the body model.

    Raises:
        TemplateUnreadableError: the file is missing, unreadable or invalid.
    """
    raw = templates.load_template(_TEMPLATES_DIR, NAME)
    if raw is None:
        msg = f'the shipped set of meanings {NAME}.json is missing or unreadable'
        raise TemplateUnreadableError(msg)
    try:
        return MeaningSetBody.model_validate(raw)
    except ValueError as exc:
        msg = f'the shipped set of meanings {NAME}.json does not fit the body model: {exc}'
        raise TemplateUnreadableError(msg) from exc


def scorable_for(model: str | None) -> bool:
    """Whether at least one shipped meaning has limits for ``model`` (``key@version``)."""
    if model is None:
        return False
    return any(lim is not None for lim in document.limits_for(shipped(), model).values())


async def install() -> bool:
    """Save the shipped set as the bound project's document ``default``; ``False`` when the project
    already has one (a concurrent first save)."""
    try:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            shipped().model_dump(mode='json'),
            expected_revision=None,
            description='the shipped set of meanings',
        )
    except research_kinds.RevisionConflictError:
        return False
    return True


__all__ = ['NAME', 'TemplateUnreadableError', 'install', 'scorable_for', 'shipped']
