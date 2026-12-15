"""The VLM worker's work list as the statement it sends and the poll around it (no database).

The plans at library size are ``tests/db/test_vlm_work_list_plans.py`` (pending the wave run)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.curation import vlm_pending
from src.db.queries.item_filter import FilterSql
from src.db.repos import vlm_work
from src.db.repos.vlm_work import PendingCrop
from src.services.curation.vlm_policy import VlmPolicy
from src.services.curation.vlm_scope import ScopeCache, scope_filter
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
CUTOFF = datetime(2026, 11, 20, tzinfo=UTC)


class _Session:
    def __init__(self) -> None:
        self.sql: list[str] = []
        self.params: list[dict[str, Any]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> list[Any]:
        self.sql.append(' '.join(str(statement).split()))
        self.params.append(params)
        return []


async def _statement(**over: Any) -> tuple[str, dict[str, Any]]:
    session = _Session()
    args: dict[str, Any] = {
        'after': 0,
        'limit': 10,
        'busy': [],
        'scope': FilterSql('', {}),
        'embedded': FilterSql(
            'EXISTS (SELECT 1 FROM vec.v1_i_pe_abc v WHERE v.subject_key = s.item_key)', {}
        ),
        'classifier_sources': ['det_model'],
        'skip_conf': 0.8,
        'retry_cutoff': CUTOFF,
        **over,
    }
    await vlm_work.pending_ids(fake_session(session), PROJECT, **args)
    return session.sql[0], session.params[0]


@pytest.mark.asyncio
async def test_the_work_list_is_one_key_ordered_limited_statement_on_the_record() -> None:
    sql, params = await _statement()
    assert sql.startswith(
        'SELECT s.item_key, s.crop_id FROM item_state s WHERE s.project_id = :p '
        'AND s.item_key > :after'
    )
    assert sql.endswith('ORDER BY s.item_key LIMIT :limit')
    assert (params['p'], params['after'], params['limit']) == (PROJECT, 0, 10)
    assert 'opensearch' not in sql.lower()


@pytest.mark.asyncio
async def test_the_work_list_never_offers_a_locked_validated_or_excluded_item() -> None:
    from src.db.repos.selection_reads import CLASS_LOCKED

    sql, params = await _statement()
    assert vlm_work.eligible_sql() in sql
    assert f'NOT s.class_validated AND NOT s.excluded AND NOT {CLASS_LOCKED}' in sql
    assert params['sel_import']


@pytest.mark.asyncio
async def test_an_item_with_a_vlm_opinion_is_out_unless_its_empty_answer_is_old() -> None:
    sql, params = await _statement()
    assert (
        'NOT EXISTS (SELECT 1 FROM class_opinions o WHERE o.item_key = s.item_key '
        "AND o.source = 'vlm' AND (o.outcome <> 'empty' OR o.created_at >= :retry_cutoff "
        'OR s.class_source = :open_vocab_target))'
    ) in sql
    assert params['retry_cutoff'] == CUTOFF


@pytest.mark.asyncio
async def test_a_target_item_is_asked_once_and_a_propagated_one_never() -> None:
    sql, params = await _statement()
    assert 's.class_source = :open_vocab_target' in sql  # any VLM opinion keeps a target out
    assert 's.class_source IS DISTINCT FROM :propagated' in sql
    assert (params['open_vocab_target'], params['propagated']) == (
        'open_vocab_target',
        'assist_propagated',
    )


@pytest.mark.asyncio
async def test_a_confident_classifier_settles_the_item_and_an_empty_source_list_is_one_array() -> (
    None
):
    sql, params = await _statement(classifier_sources=[])
    # coalesce: an item with no source or no confidence is not settled (NOT NULL would drop it)
    assert (
        'NOT coalesce(s.class_source = ANY(CAST(:classifier_sources AS text[])) '
        'AND s.class_confidence >= :skip_conf, false)'
    ) in sql
    assert (params['classifier_sources'], params['skip_conf']) == ([], 0.8)


@pytest.mark.asyncio
async def test_the_ids_in_flight_travel_as_one_uuid_array() -> None:
    sql, params = await _statement(busy=[uuid.UUID(int=5).hex, uuid.UUID(int=3).hex])
    assert 's.crop_id <> ALL(CAST(:busy AS uuid[]))' in sql
    assert params['busy'] == [uuid.UUID(int=5), uuid.UUID(int=3)]


@pytest.mark.asyncio
async def test_the_scope_and_the_embedded_filter_are_inlined_with_their_own_parameters() -> None:
    scope = scope_filter(VlmPolicy(scope='uncertain', conf_max=0.6), reps=None, part=None)
    assert scope is not None
    sql, params = await _statement(scope=scope)
    assert '(s.class_confidence < :conf_max OR s.class_confidence IS NULL)' in sql
    assert 'vec.v1_i_pe_abc' in sql
    assert params['conf_max'] == 0.6


def test_the_scope_filter_off_selects_nothing_and_a_sample_is_a_stable_hash() -> None:
    assert scope_filter(VlmPolicy(scope='off'), reps=None, part=None) is None
    half = scope_filter(VlmPolicy(scope='all', sample_frac=0.5), reps=None, part=None)
    assert half is not None
    assert half.where == '(abs(hashtext(s.crop_id::text)) % 10000) / 10000.0 < :frac'
    assert half.params == {'frac': 0.5}
    assert 'random' not in half.where
    whole = scope_filter(VlmPolicy(scope='all'), reps=None, part=None)
    assert whole is not None
    assert whole.where == ''


def test_representatives_without_the_id_set_fails_closed() -> None:
    with pytest.raises(ValueError, match='representative'):
        scope_filter(VlmPolicy(scope='representatives'), reps=None, part=PROJECT)


# --- the poll ---------------------------------------------------------------------------------


class _Cache:
    def __init__(self, policy: VlmPolicy) -> None:
        self.policy = policy

    async def get(self, _session: Any, _project: Any, _slug: str) -> tuple[VlmPolicy, None, None]:
        return self.policy, None, None


@pytest.fixture
def poll(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(
        calls=[],
        sessions=0,
        remaining=None,
        sources=['det_model'],
        found=[PendingCrop(7, 'c1')],
    )

    @asynccontextmanager
    async def session_cm() -> Any:
        seen.sessions += 1
        yield object()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def resolve(_s: Any, _p: Any, _f: Any) -> Any:
        return SimpleNamespace()

    async def pending(_s: Any, _p: Any, **kw: Any) -> list[PendingCrop]:
        seen.calls.append(kw)
        return seen.found[: kw['limit']]

    async def left(_s: Any, _p: Any, _policy: Any) -> int | None:
        return seen.remaining

    monkeypatch.setattr(vlm_pending, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(vlm_pending, 'async_session_factory', lambda: session_cm)
    monkeypatch.setattr(vlm_pending, 'project_tx', tx)
    monkeypatch.setattr(vlm_pending, 'resolve_scope', resolve)
    monkeypatch.setattr(
        vlm_pending, 'item_filter_sql', lambda _f, _s: FilterSql('EXISTS (SELECT 1)', {})
    )
    monkeypatch.setattr(vlm_pending, 'pending_ids', pending)
    monkeypatch.setattr(vlm_pending, 'budget_left', left)
    monkeypatch.setattr(vlm_pending, 'classifier_class_sources', lambda: seen.sources)
    return seen


async def _fetch(policy: VlmPolicy, **over: Any) -> list[str]:
    over.setdefault('cursor', vlm_pending.SweepCursor())
    return await vlm_pending.fetch_pending_ids(
        slug='default',
        scope_cache=fake_as(ScopeCache, _Cache(policy)),
        batch_size=64,
        classifier_skip_conf=0.8,
        **over,
    )


@pytest.mark.asyncio
async def test_a_poll_is_one_session_and_passes_the_in_flight_ids_and_the_retry_window(
    poll: SimpleNamespace,
) -> None:
    assert await _fetch(VlmPolicy(scope='all'), exclude_ids=['x1', 'x2']) == ['c1']
    assert poll.sessions == 1
    (call,) = poll.calls
    assert (call['limit'], call['busy'], call['skip_conf']) == (64, ['x1', 'x2'], 0.8)
    window = datetime.now(UTC) - call['retry_cutoff']
    assert 23.9 * 3600 < window.total_seconds() < 24.1 * 3600


@pytest.mark.asyncio
async def test_the_scope_off_and_a_spent_budget_ask_nothing_and_the_budget_caps_the_batch(
    poll: SimpleNamespace,
) -> None:
    assert await _fetch(VlmPolicy(scope='off')) == []
    poll.remaining = 0
    assert await _fetch(VlmPolicy(scope='all', max_crops_per_day=5)) == []
    assert poll.calls == []
    poll.remaining = 3
    await _fetch(VlmPolicy(scope='all', max_crops_per_day=5))
    assert poll.calls[0]['limit'] == 3


@pytest.mark.asyncio
async def test_an_empty_classifier_source_list_warns_once(
    poll: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    poll.sources = []
    vlm_pending._warn_classifier_sources_empty_once.cache_clear()
    await _fetch(VlmPolicy(scope='all'))
    await _fetch(VlmPolicy(scope='all'))
    assert capsys.readouterr().out.count('classifier_class_sources() is empty') == 1


def _crops(first: int, n: int) -> list[PendingCrop]:
    return [PendingCrop(first + i, f'c{first + i}') for i in range(n)]


@pytest.mark.asyncio
async def test_a_poll_reads_after_the_cursor_and_moves_it_to_the_last_key_it_returned(
    poll: SimpleNamespace,
) -> None:
    cursor = vlm_pending.SweepCursor()
    poll.found = _crops(10, 64)
    assert len(await _fetch(VlmPolicy(scope='all'), cursor=cursor)) == 64
    poll.found = _crops(80, 64)
    await _fetch(VlmPolicy(scope='all'), cursor=cursor)
    assert [c['after'] for c in poll.calls] == [0, 73]
    assert cursor.after == 143
    assert cursor.swept_at is None  # two full polls: the sweep is not at the end


@pytest.mark.asyncio
async def test_a_short_poll_ends_the_sweep_and_the_next_polls_read_only_the_tail(
    poll: SimpleNamespace,
) -> None:
    cursor = vlm_pending.SweepCursor()
    poll.found = _crops(10, 5)
    await _fetch(VlmPolicy(scope='all'), cursor=cursor)
    assert cursor.swept_at is not None
    poll.found = []
    for _ in range(3):
        await _fetch(VlmPolicy(scope='all'), cursor=cursor)
    assert [c['after'] for c in poll.calls] == [0, 14, 14, 14]  # no read of the range already swept


def test_the_range_is_swept_again_from_the_first_item_after_the_resweep_interval() -> None:
    cursor = vlm_pending.SweepCursor(after=900, swept_at=100.0)
    assert cursor.start(100.0 + vlm_pending.RESWEEP_AFTER_S - 1) == 900
    assert cursor.start(100.0 + vlm_pending.RESWEEP_AFTER_S) == 0
    assert cursor.swept_at is None


def test_a_chunk_released_unlabelled_rewinds_the_cursor_to_the_first_item() -> None:
    cursor = vlm_pending.SweepCursor(after=900, swept_at=100.0)
    cursor.rewind()
    assert (cursor.after, cursor.swept_at) == (0, None)
