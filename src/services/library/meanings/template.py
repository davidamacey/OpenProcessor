"""The shipped set of meanings, ``examples/meanings/default.json``, and its copy into a library.

A library with no document ``default`` of kind ``meaning_set`` gets the shipped one when the build
runs, but only when the template can be scored for the library's image model (a number of its own for
the model, or the encoder's phrase floor): otherwise nothing is stored and the status says off. The copy
is a normal first save of the document, stamped with the digest of its body.

An unedited copy follows the shipped set: when a release changes the set, the build saves it again over
every copy a person has not edited (a new revision, so the library's meanings run once more over its
photos). A copy a person edited is left alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.db.repos.config import body_sha256
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.config_store import research_kinds, templates
from src.services.library.meanings import document


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.db.repos.config_base import ConfigDoc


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
_DIGEST_CHARS: Final = 16


def copy_description(body_json: Mapping[str, Any]) -> str:
    """The description of a copy: :data:`COPY_DESCRIPTION` and the digest of the body saved with it.

    The digest is ``body_sha256`` of the JSON body, the one the config store keeps with every revision.
    A later save by a person keeps this description but changes the body, so the two stop agreeing.
    """
    return f'{COPY_DESCRIPTION} (sha256 {body_sha256(body_json)[:_DIGEST_CHARS]})'


def _is_unedited(doc: ConfigDoc) -> bool:
    """Whether the stored copy is still what a release saved.

    Either the digest in its description matches the raw stored body (at any revision), or it is at
    revision 1 with the plain description (a copy made before the digest existed).
    """
    if doc.revision == 1 and doc.description == COPY_DESCRIPTION:
        return True
    return doc.description == copy_description(doc.body)


async def install() -> bool:
    """Save the shipped set as the bound project's document ``default``; ``False`` when the project
    already has one (a concurrent first save)."""
    body = shipped().model_dump(mode='json')
    try:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            body,
            expected_revision=None,
            description=copy_description(body),
        )
    except research_kinds.RevisionConflictError:
        return False
    return True


async def refresh_unedited(model: str | None) -> bool:
    """Save the shipped set again over an unedited copy of it that differs from it.

    A copy is unedited when :func:`_is_unedited` says so. It differs when the two bodies, each
    validated with the current body model and dumped, are unequal; comparing validated dumps keeps a
    field the model later adds with a default from making every copy look different. Only when the
    shipped set can be scored for ``model`` is the copy saved again, at ``expected_revision`` of the
    one read of the document, so an edit made since is never overwritten (a save that loses to a
    concurrent one changes nothing). A stored body that no longer validates is not a copy to refresh.
    An edited document is left alone: its status lists the meanings as not measured. Returns whether a
    new revision was saved.
    """
    if model is None or not scorable_for(model):
        return False
    doc = await research_kinds.get_document(document.KIND, document.DOCUMENT)
    if doc is None or not _is_unedited(doc):
        return False
    try:
        stored = MeaningSetBody.model_validate(doc.body).model_dump(mode='json')
    except ValueError:
        return False
    body = shipped().model_dump(mode='json')
    if stored == body:
        return False
    try:
        await research_kinds.save_document(
            document.KIND,
            document.DOCUMENT,
            body,
            expected_revision=doc.revision,
            description=copy_description(body),
        )
    except research_kinds.RevisionConflictError:
        return False
    return True


__all__ = [
    'COPY_DESCRIPTION',
    'NAME',
    'TemplateUnreadableError',
    'copy_description',
    'install',
    'refresh_unedited',
    'scorable_for',
    'shipped',
]
