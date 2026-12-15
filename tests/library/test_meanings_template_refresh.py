"""An unedited copy of the shipped meanings is saved again whenever the shipped set differs from it.

A copy is unedited when the digest in its description equals the digest of its raw stored body (any
revision), or when it is at revision 1 with the plain copy description (a copy made before the digest
existed). Body, description and revision come from one read of the document, so an edit between two
reads cannot be overwritten. The two bodies are compared as validated dumps, so a field the schema
later adds with a default never makes a copy look edited or different. A document a person edited is
left alone, and a save that loses to a concurrent one changes nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.library.meanings import build, document, template
from tests._fake_args import fake_arg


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
        self.reads = 0
        self.load_set_calls = 0
        self.raw: dict[str, Any] | None = None  # the stored JSON, when it is not the body's dump
        self.body = _without(template.shipped(), MODEL) if body is None else body
        self.revision = revision
        self.description = description

        async def load_set() -> document.LoadedSet:
            self.load_set_calls += 1
            return document.LoadedSet(self.body, self.revision)

        async def get_document(_kind: str, _name: str) -> Any:
            self.reads += 1
            raw = self.raw if self.raw is not None else self.body.model_dump(mode='json')
            return SimpleNamespace(body=raw, description=self.description, revision=self.revision)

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
    shipped_json = template.shipped().model_dump(mode='json')
    assert saved['description'] == template.copy_description(shipped_json)
    assert saved['body'] == shipped_json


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
    assert await build.prepare(fake_arg(None)) == 'off'
    assert reads == ['read', f'refresh {MODEL}', 'read']


def _stamped(raw: dict[str, Any]) -> str:
    return template.copy_description(raw)


@pytest.mark.asyncio
async def test_a_revision_1_copy_that_holds_the_model_but_lacks_a_later_row_is_saved_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row added in a later release: the old copy already holds numbers for the model."""
    body = template.shipped().model_copy(deep=True)
    snow = next(m for m in body.meanings if m.name == 'snow')
    snow.thresholds = {}
    assert document.n_not_measured(body, MODEL) < len(
        body.meanings
    )  # the copy has entries for MODEL
    store = _Store(monkeypatch, body=body)
    assert await template.refresh_unedited(MODEL) is True
    assert store.saves[0]['expected_revision'] == 1


@pytest.mark.asyncio
async def test_a_stamped_copy_at_a_later_revision_is_saved_again_at_that_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch, revision=3)
    store.description = _stamped(store.body.model_dump(mode='json'))
    assert await template.refresh_unedited(MODEL) is True
    (saved,) = store.saves
    assert saved['expected_revision'] == 3


@pytest.mark.asyncio
async def test_a_stamped_description_over_an_edited_body_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The description was copied back by hand; the digest no longer matches the body."""
    store = _Store(monkeypatch, revision=3)
    stamped = _stamped(store.body.model_dump(mode='json'))
    store.body.meanings[0].phrases[0] = 'a photo edited by a person'
    store.description = stamped
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_the_document_is_read_once_and_the_validated_reader_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch)
    assert await template.refresh_unedited(MODEL) is True
    assert store.reads == 1
    assert store.load_set_calls == 0


@pytest.mark.asyncio
async def test_a_raw_body_missing_a_defaulted_field_still_matches_its_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A schema default added later is absent from old stored JSON; the digest is of what was stored."""
    store = _Store(monkeypatch, revision=3)
    raw = store.body.model_dump(mode='json')
    for entry in raw['meanings']:
        entry.pop('data_guards')
    store.raw = raw
    store.description = _stamped(raw)
    assert await template.refresh_unedited(MODEL) is True
    assert len(store.saves) == 1


@pytest.mark.asyncio
async def test_a_copy_equal_to_the_shipped_set_in_every_value_is_not_saved_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch, body=template.shipped(), revision=3)
    raw = template.shipped().model_dump(mode='json')
    for entry in raw['meanings']:
        entry.pop('data_guards')
    store.raw = raw
    store.description = _stamped(raw)
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_a_stored_body_that_no_longer_validates_is_not_a_copy_to_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch)
    store.raw = {'meanings': 'not a list'}
    assert await template.refresh_unedited(MODEL) is False
    assert store.saves == []


@pytest.mark.asyncio
async def test_install_stamps_the_description_with_the_digest_of_the_body_it_saves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(monkeypatch)
    assert await template.install() is True
    (saved,) = store.saves
    assert saved['expected_revision'] is None
    assert saved['description'] == template.copy_description(saved['body'])
    assert saved['description'].startswith(template.COPY_DESCRIPTION + ' (sha256 ')
