"""The library's export template: the document ``default`` of kind ``export_template``, else empty.

What a library says about its owner in every file that leaves the app (creator, rights, credit, usage terms).
:func:`load` reads it inside the caller's project transaction, once per job; a library that never saved the document
has the empty template at revision 0, and a stored body the model no longer accepts refuses (fail closed): an export
never silently drops a rights line a person set. :func:`get_template` and :func:`put_template` are the routes'
reads and writes (``GET`` and ``PUT {L}/exports/template``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from src.db.repos import config as config_repo
from src.db.session import project_tx
from src.domain.sidecar_tags import ExportTemplate as TemplateTexts
from src.schemas.curation.export_template import ExportTemplateBody
from src.schemas.curation.library_tidy import ExportTemplate, ExportTemplatePut
from src.services.config_store import research_kinds
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

KIND: Final = 'export_template'
DOCUMENT: Final = 'default'


class StoredTemplateError(RuntimeError):
    """The stored export template does not fit the body model (save it again to repair it)."""


@dataclass(frozen=True)
class Template:
    """The template at the revision read; ``revision`` 0 is the empty one, never saved."""

    body: ExportTemplateBody
    revision: int

    @property
    def texts(self) -> TemplateTexts:
        """The template as the pure builder takes it."""
        return TemplateTexts(
            self.body.creator, self.body.rights, self.body.credit, self.body.usage_terms
        )


async def load(session: AsyncSession, project_id: uuid.UUID) -> Template:
    """The bound library's template.

    Raises:
        StoredTemplateError: the stored document no longer fits its model.
    """
    doc = await config_repo.get_config(session, project_id=project_id, kind=KIND, name=DOCUMENT)
    if doc is None:
        return Template(ExportTemplateBody(), 0)
    try:
        return Template(ExportTemplateBody.model_validate(doc.body), doc.revision)
    except ValidationError as exc:
        msg = f'the stored {KIND} {DOCUMENT!r} (revision {doc.revision}) no longer fits its model'
        raise StoredTemplateError(msg) from exc


def _wire(template: Template) -> ExportTemplate:
    return ExportTemplate(
        **template.body.model_dump(),
        revision=template.revision,
        json_schema=ExportTemplateBody.model_json_schema(),
    )


async def get_template(session: AsyncSession, project: uuid.UUID) -> ExportTemplate:
    """``GET {L}/exports/template``: the saved template, else the empty one at revision 0."""
    async with project_tx(session, project):
        try:
            return _wire(await load(session, project))
        except StoredTemplateError as exc:
            raise rejection(
                409,
                'validation_failed',
                f'{exc}; save the template again to repair it',
                reasons=[str(exc)],
            ) from exc


async def put_template(
    session: AsyncSession, project: uuid.UUID, body: ExportTemplatePut
) -> ExportTemplate:
    """``PUT {L}/exports/template``: save a new revision (``expected_revision`` 0 creates it; 409 on a stale
    one, 422 for a text the model refuses)."""
    texts = body.model_dump(exclude={'expected_revision'})
    try:
        await research_kinds.save_document(
            KIND, DOCUMENT, texts, expected_revision=body.expected_revision or None
        )
    except research_kinds.RevisionConflictError as exc:
        raise rejection(
            409,
            'revision_conflict',
            f'the export template is at revision {exc.current_revision}',
            current_revision=exc.current_revision,
        ) from exc
    except research_kinds.InvalidConfigBodyError as exc:
        reasons = [f'{".".join(str(p) for p in e["loc"])}: {e["msg"]}' for e in exc.errors]
        raise rejection(422, 'validation_failed', str(exc), reasons=reasons) from exc
    return await get_template(session, project)
