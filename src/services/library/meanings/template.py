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


COPY_DESCRIPTION: Final = 'the shipped set of meanings'


async def install() -> bool:
    """Save the shipped set as the bound project's document ``default``; ``False`` when the project
    already has one (a concurrent first save)."""
    try:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            shipped().model_dump(mode='json'),
            expected_revision=None,
            description=COPY_DESCRIPTION,
        )
    except research_kinds.RevisionConflictError:
        return False
    return True


async def refresh_unedited(model: str | None) -> bool:
    """Save the shipped set again over an unedited copy of it that has no number for ``model``.

    A library that was copied the shipped set while it held no thresholds for the library's model
    (its encoder changed since) would show its things off for good. The copy is still the shipped one
    when it is at revision 1 with the description :data:`COPY_DESCRIPTION` and holds no entry for
    ``model``; then, and only when the shipped set can be scored for ``model``, it is saved again from
    the shipped body at ``expected_revision=1``. An edited document is left alone (its status lists
    the meanings as not measured), and a save that loses to a concurrent one changes nothing.
    Returns whether a new revision was saved.
    """
    if model is None or not scorable_for(model):
        return False
    loaded = await document.load_set()
    doc = await research_kinds.get_document(document.KIND, document.DOCUMENT)
    if loaded is None or doc is None:
        return False
    if loaded.revision != 1 or doc.description != COPY_DESCRIPTION:
        return False
    if document.n_not_measured(loaded.body, model) != len(loaded.body.meanings):
        return False
    try:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            shipped().model_dump(mode='json'),
            expected_revision=1,
            description=COPY_DESCRIPTION,
        )
    except research_kinds.RevisionConflictError:
        return False
    return True


__all__ = [
    'COPY_DESCRIPTION',
    'NAME',
    'TemplateUnreadableError',
    'install',
    'refresh_unedited',
    'scorable_for',
    'shipped',
]
