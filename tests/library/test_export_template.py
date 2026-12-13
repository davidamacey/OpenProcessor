"""The export template: the body model, the default, the stored document and the save (plan 17 section 9)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.export_template import MAX_TEMPLATE_CHARS, ExportTemplateBody
from src.schemas.curation.library_tidy import ExportTemplatePut
from src.services.config_store import research_kinds
from src.services.library import export_template


PROJECT = uuid.UUID(int=3)


def test_a_text_is_one_trimmed_line_and_empty_is_nothing() -> None:
    body = ExportTemplateBody(creator='  Bob Smith ', rights='', credit=None)
    assert (body.creator, body.rights, body.credit, body.usage_terms) == (
        'Bob Smith',
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    'bad', ['two\nlines', 'tab\there', 'nul\x00', 'x' * (MAX_TEMPLATE_CHARS + 1)]
)
def test_a_text_with_a_control_character_or_over_the_limit_is_refused(bad: str) -> None:
    with pytest.raises(ValidationError):
        ExportTemplateBody(creator=bad)


def test_an_unknown_key_is_refused_not_ignored() -> None:
    with pytest.raises(ValidationError):
        ExportTemplateBody.model_validate({'creator': 'x', 'licence': 'y'})


@pytest.mark.asyncio
async def test_a_library_that_never_saved_one_has_the_empty_template_at_revision_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(export_template.config_repo, 'get_config', none)
    loaded = await export_template.load(None, PROJECT)  # type: ignore[arg-type]
    assert loaded.revision == 0
    assert loaded.texts.creator is None


@pytest.mark.asyncio
async def test_a_stored_template_is_read_and_one_the_model_no_longer_accepts_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: dict[str, Any] = {'body': {'creator': 'Bob', 'rights': '(c) Bob'}, 'revision': 4}

    async def get(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(**stored)

    monkeypatch.setattr(export_template.config_repo, 'get_config', get)
    loaded = await export_template.load(None, PROJECT)  # type: ignore[arg-type]
    assert (loaded.revision, loaded.texts.creator, loaded.texts.rights) == (4, 'Bob', '(c) Bob')
    stored['body'] = {'creator': 'Bob', 'old_key': 1}
    with pytest.raises(export_template.StoredTemplateError):
        await export_template.load(None, PROJECT)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_stale_revision_is_409_and_a_refused_text_is_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def tx(*_a: Any, **_k: Any):
        yield None

    monkeypatch.setattr(export_template, 'project_tx', tx)
    body = ExportTemplatePut(
        creator='Bob', rights=None, credit=None, usage_terms=None, expected_revision=2
    )

    async def stale(*_a: Any, **_k: Any) -> None:
        raise research_kinds.RevisionConflictError(3)

    monkeypatch.setattr(research_kinds, 'save_document', stale)
    with pytest.raises(RequestRejectedError) as conflict:
        await export_template.put_template(None, PROJECT, body)  # type: ignore[arg-type]
    assert conflict.value.status_code == 409
    assert conflict.value.detail['error'] == 'revision_conflict'

    async def invalid(*_a: Any, **_k: Any) -> None:
        raise research_kinds.InvalidConfigBodyError([{'loc': ('creator',), 'msg': 'bad'}])

    monkeypatch.setattr(research_kinds, 'save_document', invalid)
    with pytest.raises(RequestRejectedError) as refused:
        await export_template.put_template(None, PROJECT, body)  # type: ignore[arg-type]
    assert refused.value.status_code == 422


@pytest.mark.asyncio
async def test_a_save_stores_the_four_texts_as_the_document_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved: list[Any] = []

    async def save(kind: str, name: str, body: dict[str, Any], **kw: Any) -> None:
        saved.append((kind, name, body, kw))

    async def read(*_a: Any, **_k: Any) -> Any:
        return 'served'

    monkeypatch.setattr(research_kinds, 'save_document', save)
    monkeypatch.setattr(export_template, 'get_template', read)
    body = ExportTemplatePut(
        creator='Bob', rights='(c)', credit=None, usage_terms=None, expected_revision=0
    )
    served: Any = await export_template.put_template(None, PROJECT, body)  # type: ignore[arg-type]
    assert served == 'served'
    assert saved == [
        (
            'export_template',
            'default',
            {'creator': 'Bob', 'rights': '(c)', 'credit': None, 'usage_terms': None},
            {'expected_revision': None},
        )
    ]
