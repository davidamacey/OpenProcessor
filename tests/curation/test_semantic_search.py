"""Unit tests for :mod:`src.services.curation.semantic_search` (text search and the filter).

The database reads are stood in for by ``_search_fakes``; ``tests/db/test_vector_search.py`` proves
the SQL. What these prove: the filter a search builds, that the query vector is made before the
transaction opens, and the page the search serves.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from _embedding_registry_fake import default_space

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter import PENDING_REVIEW, FilterScope, near_dups
from src.db.repos.vector_search import Hit
from src.domain.embedding_spaces import Target
from src.domain.item_filter import ItemFilter
from src.services.curation import semantic_search
from src.services.curation.semantic_search import prepare_filter
from tests.curation import search_fakes


PE_DIM = 4
SPACE = default_space(Target.ITEM)


def _fake_encoder() -> MagicMock:
    enc = MagicMock()
    enc.text_model = 'pe_text_encoder'
    vec = np.zeros((1, PE_DIM), dtype=np.float32)
    vec[0, 0] = 1.0
    enc.encode_text = MagicMock(return_value=vec)
    return enc


# =============================================================================
# prepare_filter
# =============================================================================


def test_prepare_filter_default_excludes_validated_and_dismissed_and_holdout() -> None:
    flt = prepare_filter(None)
    assert PENDING_REVIEW in flt.extra
    assert 'NOT s.holdout' in flt.extra
    assert 'NOT s.excluded' not in flt.extra  # PENDING_REVIEW already says it


def test_prepare_filter_include_test_keeps_holdout_items() -> None:
    assert 'NOT s.holdout' not in prepare_filter(None, include_test=True).extra


def test_prepare_filter_cluster_uid_waits_for_lane_s6a() -> None:
    """The cluster family moves with lane S6a: until then a cluster is refused, never ignored."""
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(None, cluster_uid=uuid.uuid4())
    assert raised.value.status_code == 400
    assert 'cluster_uids' in str(raised.value.detail)


def test_prepare_filter_date_range_binds_the_given_bounds() -> None:
    flt = prepare_filter(None, date_from='2024-01-01', date_to='2024-02-01T10:00:00')
    assert 's.created_at >= CAST(:search_from AS timestamptz)' in flt.extra
    assert 's.created_at <= CAST(:search_to AS timestamptz)' in flt.extra
    assert flt.params == {'search_from': '2024-01-01', 'search_to': '2024-02-01T10:00:00'}


def test_prepare_filter_a_bad_date_is_400() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(None, date_from='last week')
    assert raised.value.status_code == 400


def test_prepare_filter_min_blur_ratio_keeps_the_stricter_floor() -> None:
    flt = prepare_filter(ItemFilter(min_blur_ratio=0.5), min_blur_ratio=0.2)
    assert flt.item_filter.min_blur_ratio == 0.5
    assert prepare_filter(None, min_blur_ratio=0.2).item_filter.min_blur_ratio == 0.2


def test_prepare_filter_a_tab_names_its_own_cohort() -> None:
    """A tab replaces the default review-queue clause with its own cohort."""
    flt = prepare_filter(None, tab='to_label')
    assert flt.item_filter.review_tab == 'to_label'
    assert PENDING_REVIEW not in flt.extra
    assert PENDING_REVIEW in prepare_filter(None).extra


@pytest.mark.parametrize(
    ('tab', 'needle'),
    [('no_such_tab', 'unknown review tab'), ('outliers', 'review_tab'), ('uncertainty', 'probe')],
)
def test_prepare_filter_refuses_a_tab_it_cannot_answer_before_any_query(
    tab: str, needle: str
) -> None:
    """An unknown tab, or one whose family has not moved, is a 400 here, never a 500 later."""
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(None, tab=tab)
    assert raised.value.status_code == 400
    assert needle in str(raised.value.detail)


def test_prepare_filter_hide_near_duplicates_hides_the_non_representative_dedup_members() -> None:
    flt = prepare_filter(None, hide_near_duplicates=True)
    (hidden,) = [c for c in flt.extra if 'near_dup_members' in c]
    assert hidden == near_dups.hidden_clause()
    assert hidden.startswith('NOT EXISTS (')
    assert 'NOT m.is_representative' in hidden
    assert "m.purpose = 'dedup'" in hidden
    assert 'near_dup_members' not in ' '.join(prepare_filter(None).extra)


def test_prepare_filter_refuses_a_family_that_has_not_moved() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        prepare_filter(ItemFilter(viz_box=[0.0, 0.0, 1.0, 1.0]))
    assert raised.value.status_code == 400


# =============================================================================
# semantic_text_search
# =============================================================================


async def _text(**kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'session': object(),
        'pe_encoder': _fake_encoder(),
        'executor': None,
        'query': 'white pickup truck',
        'page': 1,
        'page_size': 10,
    }
    return await semantic_search.semantic_text_search(**{**args, **kwargs})


@pytest.mark.asyncio
async def test_semantic_text_search_empty_query_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    encoder = _fake_encoder()
    result = await _text(pe_encoder=encoder, query='   ')
    assert result['items'] == []
    assert result['total'] == 0
    assert result['space'] == SPACE.space_key
    encoder.encode_text.assert_not_called()
    assert calls.transactions == 0


@pytest.mark.asyncio
async def test_semantic_text_search_actually_offloads_to_the_given_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The blocking encode runs on the executor's thread, never on the event loop's."""
    search_fakes.install(monkeypatch)
    seen: list[str] = []
    loop_thread = threading.current_thread().name

    def encode(_texts: list[str]) -> np.ndarray:
        seen.append(threading.current_thread().name)
        return np.ones((1, PE_DIM), dtype=np.float32)

    encoder = _fake_encoder()
    encoder.encode_text = encode
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='search-encode') as pool:
        await _text(pe_encoder=encoder, executor=pool)
    assert seen
    assert seen[0].startswith('search-encode')
    assert seen[0] != loop_thread


@pytest.mark.asyncio
async def test_the_query_is_encoded_before_the_transaction_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No session is held across the encoder call (LANE_RULES 3.10)."""
    calls = search_fakes.install(monkeypatch)
    encoder = _fake_encoder()
    opened_at_encode: list[int] = []
    original = encoder.encode_text

    def encode(texts: list[str]) -> np.ndarray:
        opened_at_encode.append(calls.transactions)
        return original(texts)

    encoder.encode_text = encode
    await _text(pe_encoder=encoder)
    assert opened_at_encode == [0]
    assert calls.transactions == 1


@pytest.mark.asyncio
async def test_semantic_text_search_serves_the_ranked_page_with_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    calls.answer(SPACE.space_key, Hit(7, 0.1), Hit(5, 0.3))
    calls.unembedded = 4
    result = await _text()
    assert [(i['crop_id'], i['semantic_score'], i['score_space']) for i in result['items']] == [
        ('crop-7', pytest.approx(0.9), SPACE.space_key),
        ('crop-5', pytest.approx(0.7), SPACE.space_key),
    ]
    assert (result['total'], result['page'], result['page_size']) == (2, 1, 10)
    assert result['unembedded_in_scope'] == 4
    assert calls.vectors == ['[1.0,0.0,0.0,0.0]']


@pytest.mark.asyncio
async def test_semantic_text_search_min_score_drops_the_weaker_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    calls.answer(SPACE.space_key, Hit(7, 0.1), Hit(5, 0.3), Hit(6, 0.6))
    result = await _text(min_score=0.65)
    assert [i['crop_id'] for i in result['items']] == ['crop-7', 'crop-5']
    assert result['total'] == 2


@pytest.mark.asyncio
async def test_semantic_text_search_pages_by_slicing_the_ranked_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    calls.answer(SPACE.space_key, *(Hit(k, k / 100) for k in range(1, 8)))
    page_two = await _text(page=2, page_size=3)
    assert [i['crop_id'] for i in page_two['items']] == ['crop-4', 'crop-5', 'crop-6']
    assert calls.depths == [6]  # the depth covers through the end of the page, not more
    assert page_two['total'] == 6


@pytest.mark.asyncio
async def test_semantic_text_search_depth_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = search_fakes.install(monkeypatch)
    await _text(page=100, page_size=200)
    assert calls.depths == [2000]


@pytest.mark.asyncio
async def test_semantic_text_search_no_hits_returns_empty_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_fakes.install(monkeypatch)
    result = await _text()
    assert result['items'] == []
    assert result['total'] == 0


@pytest.mark.asyncio
async def test_semantic_text_search_filters_reach_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = search_fakes.install(monkeypatch)
    await _text(date_from='2024-01-01', include_test=True)
    (where,) = calls.wheres
    assert PENDING_REVIEW in where.where
    assert 'NOT s.holdout' not in where.where
    assert where.params['search_from'] == '2024-01-01'


@pytest.mark.asyncio
async def test_a_refused_filter_never_reaches_the_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    search_fakes.install(monkeypatch)
    encoder = _fake_encoder()
    with pytest.raises(RequestRejectedError):
        await _text(pe_encoder=encoder, cluster_uid=uuid.uuid4())
    encoder.encode_text.assert_not_called()


def test_the_encode_call_is_never_inline_on_the_event_loop() -> None:
    source = inspect.getsource(semantic_search._text_vectors)
    assert 'run_in_executor_bound' in source
    assert 'pe_encoder.encode_text(' not in source


@pytest.mark.asyncio
async def test_the_event_loop_is_free_while_the_encoder_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_fakes.install(monkeypatch)
    ticks: list[int] = []

    async def ticker() -> None:
        for n in range(5):
            ticks.append(n)
            await asyncio.sleep(0.01)

    def slow(_texts: list[str]) -> np.ndarray:
        time.sleep(0.08)
        return np.ones((1, PE_DIM), dtype=np.float32)

    encoder = _fake_encoder()
    encoder.encode_text = slow
    with ThreadPoolExecutor(max_workers=1) as pool:
        async with asyncio.TaskGroup() as group:
            group.create_task(_text(pe_encoder=encoder, executor=pool))
            group.create_task(ticker())
    assert len(ticks) == 5


# =============================================================================
# search_where
# =============================================================================


@pytest.mark.asyncio
async def test_search_where_is_the_item_filter_with_the_review_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scope(*_a: object) -> FilterScope:
        return FilterScope()

    monkeypatch.setattr(semantic_search, 'resolve_scope', scope)
    flt = prepare_filter(ItemFilter(min_area=0.1), date_from='2024-01-01')
    where = await semantic_search.search_where(
        search_fakes.NO_SESSION, search_fakes.PROJECT, flt, without_item=7
    )
    assert PENDING_REVIEW in where.where
    assert 's.area >= ' in where.where
    assert where.where.endswith('AND s.item_key <> :search_self')
    assert where.params['search_self'] == 7
    assert where.params['search_from'] == '2024-01-01'


@pytest.mark.asyncio
async def test_search_where_a_malformed_band_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scope(*_a: object) -> FilterScope:
        return FilterScope()

    monkeypatch.setattr(semantic_search, 'resolve_scope', scope)
    flt = prepare_filter(ItemFilter(conf_min=0.9, conf_max=0.1))
    with pytest.raises(RequestRejectedError) as raised:
        await semantic_search.search_where(search_fakes.NO_SESSION, search_fakes.PROJECT, flt)
    assert raised.value.status_code == 400
    assert 'conf_min' in str(raised.value.detail)
