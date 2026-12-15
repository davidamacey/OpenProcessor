"""A search names the space it searches and the space its vector was made in (ES-C2).

A mismatch is a programming error and raises ``EmbeddingSpaceMismatchError``; a matching query
searches the vector table the registry names for the space, whatever that table is called.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from _embedding_registry_fake import new_space

from src.domain.embedding_spaces import EmbeddingSpaceMismatchError, Target, require_query_space
from src.services.curation import semantic_search
from src.services.curation.semantic_search_run import QueryVector
from tests.curation import search_fakes


OTHER_ITEM = new_space(Target.ITEM, 'mobileclip2_s2', text_model='pe_text_encoder')
OTHER_BOX = new_space(Target.BOX, 'mobileclip2_s2', text_model='pe_text_encoder')


def _encoder() -> MagicMock:
    enc = MagicMock()
    enc.text_model = 'pe_text_encoder'
    enc.encode_text = MagicMock(return_value=np.ones((1, 4), dtype=np.float32))
    return enc


async def _text(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'session': object(),
        'pe_encoder': _encoder(),
        'executor': None,
        'query': 'q',
        'page': 1,
        'page_size': 10,
    }
    return await semantic_search.semantic_text_search(**{**args, **kwargs})


def test_an_item_query_of_another_space_raises() -> None:
    with pytest.raises(EmbeddingSpaceMismatchError):
        require_query_space(OTHER_ITEM, 'pe_core_l14_336_v1')


def test_a_box_query_of_another_space_raises() -> None:
    with pytest.raises(EmbeddingSpaceMismatchError):
        require_query_space(OTHER_BOX, 'pe_core_l14_336_v1')


def test_a_matching_query_does_not_raise() -> None:  # smoke: a matching query does not raise
    require_query_space(OTHER_ITEM, OTHER_ITEM.space_key)


@pytest.mark.asyncio
async def test_a_search_over_a_flipped_primary_space_searches_its_table(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedding_registry.add(OTHER_ITEM, primary=True)
    calls = search_fakes.install(monkeypatch)
    await _text()
    assert calls.tables == [OTHER_ITEM.vector_table]
    assert calls.spaces_searched == [OTHER_ITEM.space_key]


@pytest.mark.asyncio
async def test_a_vector_of_the_wrong_space_reaching_the_search_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_fakes.install(monkeypatch)

    async def wrong_space(*_a: Any) -> dict[str, QueryVector]:
        return {'pe_core_l14_336_v1': QueryVector('[0.1,0.2]', OTHER_ITEM.space_key)}

    monkeypatch.setattr(semantic_search, 'text_vectors', wrong_space)
    with pytest.raises(EmbeddingSpaceMismatchError):
        await _text()


@pytest.mark.asyncio
async def test_search_filters_do_not_depend_on_which_space_is_searched(
    embedding_registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filter is an ``item_state`` predicate: the same for every space the search reads."""
    embedding_registry.add(OTHER_ITEM)
    calls = search_fakes.install(monkeypatch)
    await _text()
    await _text(space_key=OTHER_ITEM.space_key)
    assert calls.wheres[0] == calls.wheres[1]
