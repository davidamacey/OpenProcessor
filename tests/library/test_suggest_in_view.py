"""Search suggest under the exclusion rules (audit L3, ruled): a class a hide rule names is not
offered, a keyword no photo in view holds is not offered (as an album or a place), and the typed
words are not offered as a text search when a hide text rule names them.

The DB case is ``test_exclusion_surfaces.py::test_a_suggestion_never_names_what_a_hide_rule_names``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_search_reads as reads
from src.domain.library_visibility import ActiveRule
from src.schemas.curation.library_search import SuggestQuery
from src.services.library import search
from src.services.library.exclusion_filters import ViewFilter, view_filter_of
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


def test_the_view_names_the_classes_and_words_a_hide_rule_names() -> None:
    rules = (
        ActiveRule(1, 'class', 'hide', {'class_name': 'kayak'}),
        ActiveRule(2, 'text', 'hide', {'text': ' Invoice '}),
        ActiveRule(3, 'class', 'block', {'class_name': 'car'}),
    )
    view = view_filter_of(
        LibraryScope(
            project_id=uuid.UUID(int=3),
            location_policy='store',
            class_families={'kayak': (1,), 'car': (2,)},
            class_family_names={'kayak': ('kayak',), 'car': ('car',)},
            exclusion_rules=rules,
        )
    )
    assert (view.hidden_classes, view.hidden_texts) == (
        frozenset({'kayak'}),
        frozenset({'invoice'}),
    )


def test_a_keyword_is_offered_only_while_a_photo_in_view_holds_it() -> None:
    sql = reads.keywords_sql(('w1',))
    assert 'EXISTS (SELECT 1 FROM membership_state' in sql
    assert 'w1' in sql
    assert 'EXISTS' not in reads.keywords_sql(())


def _suggested(monkeypatch: pytest.MonkeyPatch, typed: str) -> tuple[list[Any], list[Any]]:
    asked: list[Any] = []

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def the_view(_s: Any, _p: Any) -> ViewFilter:
        return ViewFilter(
            where=('w',), hidden_classes=frozenset({'kayak'}), hidden_texts=frozenset({'invoice'})
        )

    async def none(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def keywords(_s: Any, _p: Any, _prefix: str, view: Any) -> list[str]:
        asked.append(('keywords', tuple(view.where)))
        return []

    async def classes(_s: Any, _p: Any, _prefix: str, hidden: Any) -> list[str]:
        asked.append(('classes', list(hidden)))
        return []

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(search, 'project_tx', no_tx)
    monkeypatch.setattr(search.settings_repo, 'location_policy_in', policy)
    monkeypatch.setattr(search, 'view_filter', the_view)
    for name in (
        'countries_held',
        'suggest_regions',
        'suggest_towns',
        'suggest_people',
        'suggest_albums',
    ):
        monkeypatch.setattr(reads, name, none)
    monkeypatch.setattr(reads, 'suggest_keywords', keywords)
    monkeypatch.setattr(reads, 'suggest_classes', classes)
    said = asyncio.run(search.suggest(fake_session(), uuid.UUID(int=3), SuggestQuery(q=typed)))
    return said.items, asked


def test_the_suggestions_leave_out_the_named_classes_and_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items, asked = _suggested(monkeypatch, 'INVOICE')
    assert asked == [('keywords', ('w',)), ('classes', ['kayak'])]
    assert not [i for i in items if i.kind == 'text']


def test_other_words_are_offered_as_a_text_search(monkeypatch: pytest.MonkeyPatch) -> None:
    items, _asked = _suggested(monkeypatch, 'invoices')
    assert [i.label for i in items if i.kind == 'text'] == ['invoices']
