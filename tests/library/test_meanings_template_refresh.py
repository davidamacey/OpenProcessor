"""An unedited copy of the shipped meanings is saved again when it has no number for the model.

A library copied the shipped set while the set held nothing for its model (the install's encoder
changed since): its things would stay off for good. The copy is refreshed only while it is still the
shipped one (revision 1, the copy's description, no entry for the model); a document a person edited
is left alone, and a save that loses to a concurrent one changes nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.library.meanings import build, document, template


if TYPE_CHECKING:
    from src.schemas.curation.meaning_set import MeaningSetBody


MODEL = 'pe_core_l14_336@1'  # the shipped set holds numbers for it


def _without(body: MeaningSetBody, model: str) -> MeaningSetBody:
    copy = body.model_copy(deep=True)
    for meaning in copy.meanings:
        meaning.thresholds = {k: v for k, v in meaning.thresholds.items() if k != model}
    return copy


class _Store:
    """The config store: one document, its revision and description; every save is recorded."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        body: MeaningSetBody | None = None,
        revision: int = 1,
        description: str = template.COPY_DESCRIPTION,
    ) -> None:
        self.saves: list[dict[str, Any]] = []
        self.conflict = False
        self.body = _without(template.shipped(), MODEL) if body is None else body
        self.revision = revision
        self.description = description

        async def load_set() -> document.LoadedSet:
            return document.LoadedSet(self.body, self.revision)

        async def get_document(_kind: str, _name: str) -> Any:
            return SimpleNamespace(description=self.description, revision=self.revision)

        async def save_document(_kind: str, _name: str, body: Any, **kw: Any) -> None:
            if self.conflict:
                raise template.research_kinds.RevisionConflictError(2)
            self.saves.append({'body': body, **kw})

        monkeypatch.setattr(document, 'load_set', load_set)
        monkeypatch.setattr(template.research_kinds, 'get_document', get_document)
        monkeypatch.setattr(template.research_kinds, 'save_document', save_document)


@pytest.mark.asyncio
async def test_an_unedited_copy_without_the_model_is_saved_again_from_the_shipped_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch)
    assert await template.refresh_unedited(MODEL) is True
    (saved,) = store.saves
    assert saved['expected_revision'] == 1
    assert saved['description'] == template.COPY_DESCRIPTION
    assert saved['body'] == template.shipped().model_dump(mode='json')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('revision', 'description'),
    [(2, template.COPY_DESCRIPTION), (1, 'my own set'), (3, 'my own set')],
)
async def test_an_edited_document_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, revision: int, description: str
) -> None:
    store = _Store(monkeypatch, revision=revision, description=description)
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_a_copy_that_already_has_the_model_is_not_saved_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch, body=template.shipped())
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_nothing_is_saved_when_the_shipped_set_has_no_number_for_the_model_either(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch)
    assert await template.refresh_unedited('some_other_model@9') is False
    assert await template.refresh_unedited(None) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_a_concurrent_save_wins_on_the_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store(monkeypatch)
    store.conflict = True
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_the_build_refreshes_the_copy_before_it_reads_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``prepare`` reads the state again after a refresh, so the run sees the new limits."""
    reads: list[str] = []
    cur = SimpleNamespace(loaded=object(), model=MODEL, on=False)

    async def current(_project: Any) -> Any:
        reads.append('read')
        return cur

    async def refresh(model: str | None) -> bool:
        reads.append(f'refresh {model}')
        return True

    monkeypatch.setattr(build, '_current', current)
    monkeypatch.setattr(template, 'refresh_unedited', refresh)
    assert await build.prepare(None) == 'off'  # type: ignore[arg-type]
    assert reads == ['read', f'refresh {MODEL}', 'read']
