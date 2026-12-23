"""What an auto-label run selects, and that it never sends what it may not write.

The statements are ``src/db/repos/vlm_work.py`` (plans and picks: ``tests/db/test_vlm_work_list_plans.py``,
pending the wave run). Here: the ``WHERE`` the run builds from its options and policy, the cursor
that walks it, the text of the page statement, and a whole run on a fake VLM over a record that holds
a person's class, an import's, a combine's and a frozen holdout item.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry

from curation.autolabel_record_fakes import PROJECT, VECTOR_TABLE, AutolabelRecord, Item
from src.db.queries.item_filter import FilterSql
from src.db.repos import vlm_work
from src.domain.item_filter import ItemFilter
from src.services.curation.autolabel import selection as sel
from src.services.curation.vlm_policy import VlmPolicy
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_models import AttributeValue, VlmClassPrediction
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK
from tests._fake_args import fake_session


NOW = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
CLUSTER = uuid.uuid5(uuid.NAMESPACE_URL, 'autolabel-cluster')


async def _select(**over: Any) -> sel.VlmSelection:
    args: dict[str, Any] = {
        'class_id': None,
        'cluster_uid': None,
        'classifier_confidence_skip_vlm': 0.8,
        'item_filter': None,
        'max_vlm_crops': 0,
        'scope_override': None,
        'now': NOW,
    }
    return await sel.resolve_vlm_selection(**{**args, **over})


# --- the WHERE a run builds ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_default_sweep_carries_the_skip_rules_and_both_cutoffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord().install(monkeypatch)
    monkeypatch.setattr(sel, 'classifier_class_sources', lambda: frozenset({'det_model'}))
    selection = await _select()
    assert selection.where is not None
    assert selection.cap is None
    params = selection.where.params
    assert params['al_classifier_sources'] == ['det_model']
    assert params['al_skip_conf'] == 0.8
    assert params['al_combined_cutoff'] == NOW - timedelta(hours=24)
    assert params['retry_cutoff'] == NOW - timedelta(hours=24)
    assert 'FROM vec.' in selection.where.where  # only embedded items reach the VLM


@pytest.mark.asyncio
async def test_the_selection_asks_for_a_vector_and_its_scope_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord().install(monkeypatch)
    selection = await _select()
    assert selection.where is not None
    assert f'FROM {VECTOR_TABLE}' in selection.where.where
    assert f'FROM {VECTOR_TABLE}' in selection.embedded_scope.where
    assert f'FROM {VECTOR_TABLE}' not in selection.scope.where


@pytest.mark.asyncio
async def test_a_filter_that_asks_for_vectorless_states_only_selects_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord().install(monkeypatch)
    selection = await _select(item_filter=ItemFilter(embedding_state=['deferred']))
    assert selection.embedded_scope.where == 'FALSE'
    assert 'vector_gaps' in selection.scope.where  # the scope itself still asks for the filter


@pytest.mark.asyncio
async def test_a_run_with_no_scope_of_its_own_labels_the_whole_project_whatever_the_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored scope is for the background worker. An explicit Auto-label run that names none
    means "label the whole project": never silently empty because the worker's scope is off."""
    AutolabelRecord(policy=VlmPolicy(scope='off')).install(monkeypatch)
    selection = await _select()
    assert selection.where is not None
    assert selection.empty_reason is None


@pytest.mark.asyncio
async def test_policy_off_selects_nothing_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run started with ``vlm_scope=off`` asked for nothing, and the reason says so."""
    AutolabelRecord(policy=VlmPolicy(scope='all')).install(monkeypatch)
    selection = await _select(scope_override='off')
    assert selection.where is None
    assert selection.empty_reason == "this run's VLM scope is 'off'"


@pytest.mark.asyncio
async def test_the_vlm_scope_parameter_beats_the_stored_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord(policy=VlmPolicy(scope='off')).install(monkeypatch)
    assert (await _select(scope_override='all')).where is not None
    uncertain = await _select(scope_override='uncertain')
    assert uncertain.where is not None
    assert uncertain.where.params['conf_max'] == 0.8


@pytest.mark.asyncio
async def test_the_planned_count_is_what_the_run_will_label_before_its_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord(policy=VlmPolicy(scope='off')).install(monkeypatch)
    counted: list[Any] = []

    async def count(selection: Any) -> int:
        counted.append(selection)
        return 40

    monkeypatch.setattr(sel, 'count_selected', count)
    plan = await sel.plan_vlm_stage(
        class_id=None,
        cluster_uid=None,
        classifier_confidence_skip_vlm=0.8,
        item_filter=None,
        max_vlm_crops=25,
        scope_override=None,
    )
    assert (plan.scope, plan.selected, plan.cap, plan.empty_reason) == ('all', 25, 25, None)
    off = await sel.plan_vlm_stage(
        class_id=None,
        cluster_uid=None,
        classifier_confidence_skip_vlm=0.8,
        item_filter=None,
        max_vlm_crops=0,
        scope_override='off',
    )
    assert (off.selected, off.empty_reason) == (0, "this run's VLM scope is 'off'")


@pytest.mark.asyncio
async def test_representatives_scope_reads_the_served_representatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord(policy=VlmPolicy(scope='representatives', per_cluster=2)).install(monkeypatch)
    asked: list[int] = []
    part = uuid.uuid4()

    async def served(_session: Any, _project: Any, *, per_cluster: int) -> Any:
        asked.append(per_cluster)
        return {uuid.UUID(int=1).hex}, part

    monkeypatch.setattr(sel, 'served_representatives', served)
    selection = await _select(scope_override='representatives')
    assert selection.where is not None
    assert asked == [2]
    assert selection.where.params['reps'] == [uuid.UUID(int=1)]
    assert selection.where.params['part'] == part


@pytest.mark.asyncio
async def test_a_cluster_run_ignores_the_policy_and_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AutolabelRecord(policy=VlmPolicy(scope='off', max_crops_per_day=1), budget=0).install(
        monkeypatch
    )
    selection = await _select(cluster_uid=CLUSTER)
    assert selection.where is not None
    assert selection.cap is None
    assert 'al_skip_conf' not in selection.where.params  # no sweep rules on an explicit request
    assert [str(CLUSTER)] in selection.where.params.values()


@pytest.mark.asyncio
async def test_the_cap_is_the_smaller_of_max_crops_and_what_the_budget_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = AutolabelRecord(policy=VlmPolicy(scope='all', max_crops_per_day=4), budget=3).install(
        monkeypatch
    )
    assert (await _select()).cap == 3
    assert (await _select(max_vlm_crops=2)).cap == 2
    assert (await _select(max_vlm_crops=50)).cap == 3
    record.budget = 0
    spent = await _select()
    assert (spent.where, spent.cap) == (None, 0)
    assert spent.empty_reason == "today's VLM budget (4 crops) is spent"


# --- the cursor ------------------------------------------------------------------------------


def _cursor(record: AutolabelRecord, cap: int | None = None) -> sel.SelectionCursor:
    return sel.SelectionCursor(FilterSql('', {}), cap)


@pytest.mark.asyncio
async def test_the_cursor_meets_each_item_once_in_key_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = AutolabelRecord({None: [f'c{n}' for n in range(7)]}).install(monkeypatch)
    cursor = _cursor(record)
    seen: list[str] = []
    while page := await cursor.take(3):
        seen.extend(page)
    assert seen == [f'c{n}' for n in range(7)]
    assert record.pages == [(0, 3), (3, 3), (6, 3), (7, 3)]
    assert cursor.taken == 7


@pytest.mark.asyncio
async def test_the_cursor_stops_at_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    record = AutolabelRecord({None: [f'c{n}' for n in range(7)]}).install(monkeypatch)
    cursor = _cursor(record, cap=4)
    assert await cursor.take(3) == ['c0', 'c1', 'c2']
    assert await cursor.take(3) == ['c3']
    assert await cursor.take(3) == []
    assert record.pages == [(0, 3), (3, 1)]  # the last page asks for what the cap leaves


@pytest.mark.asyncio
async def test_two_workers_never_read_the_same_page(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    record = AutolabelRecord({None: [f'c{n}' for n in range(9)]}).install(monkeypatch)
    cursor = _cursor(record)
    gate = asyncio.Event()
    page = record.page

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await gate.wait()  # the read is still running when the other worker asks
        return await page(*args, **kwargs)

    monkeypatch.setattr(sel.vlm_work, 'autolabel_page', slow)
    first = asyncio.create_task(cursor.take(3))
    second = asyncio.create_task(cursor.take(3))
    await asyncio.sleep(0)
    gate.set()
    got = [*await first, *await second]
    assert sorted(got) == got == [f'c{n}' for n in range(6)]


# --- the statements' text --------------------------------------------------------------------


class _Session:
    def __init__(self) -> None:
        self.sql: list[str] = []
        self.params: list[dict[str, Any]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.sql.append(' '.join(str(statement).split()))
        self.params.append(params)

        class _Rows:
            def __iter__(self) -> Any:
                return iter([])

            def scalar_one(self) -> int:
                return 0

        return _Rows()


@pytest.mark.asyncio
async def test_the_page_is_one_keyset_statement_over_the_eligible_items() -> None:
    session = _Session()
    where = FilterSql('s.class_id = ANY(CAST(:flt0 AS integer[]))', {'flt0': [3]})
    await vlm_work.autolabel_page(
        fake_session(session), PROJECT, where=where, after_key=41, limit=10
    )
    sql, params = session.sql[0], session.params[0]
    assert sql.startswith('SELECT s.item_key, s.crop_id FROM item_state s WHERE')
    assert vlm_work.eligible_sql() in sql
    assert 's.class_id = ANY(CAST(:flt0 AS integer[]))' in sql
    assert sql.endswith('AND s.item_key > :al_after ORDER BY s.item_key LIMIT :al_limit')
    assert 'updated_at' not in sql
    assert (params['al_after'], params['al_limit'], params['flt_project']) == (41, 10, PROJECT)


@pytest.mark.asyncio
async def test_the_count_has_the_same_fragments_and_can_leave_out_the_eligibility() -> None:
    session = _Session()
    where = FilterSql('s.class_id = 3', {})
    await vlm_work.autolabel_count(fake_session(session), PROJECT, where=where)
    await vlm_work.autolabel_count(fake_session(session), PROJECT, where=where, eligible=False)
    eligible, unvalidated = session.sql
    assert vlm_work.eligible_sql() in eligible
    assert vlm_work.eligible_sql() not in unvalidated
    assert 'NOT s.class_validated' in unvalidated
    assert 's.class_id = 3' in eligible
    assert 's.class_id = 3' in unvalidated


@pytest.mark.asyncio
async def test_a_failed_count_is_an_error_not_a_minus_one(monkeypatch: pytest.MonkeyPatch) -> None:
    async def down(*_a: Any, **_k: Any) -> Any:
        raise ConnectionError('database down')

    AutolabelRecord().install(monkeypatch)
    monkeypatch.setattr(sel.vlm_work, 'autolabel_count', down)
    with pytest.raises(ConnectionError):
        await sel.count_unvalidated_remaining(FilterSql('', {}))


# --- the dashboard snapshot ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_health_snapshot_reads_the_summaries_and_the_vector_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.db.repos.vector_state_counts import StateCounts
    from src.services.curation.autolabel import health_snapshot as hs

    class _Tx:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def totals(_session: Any, projects: list[Any]) -> Any:
        return {projects[0]: SimpleNamespace(items=9, validated=2)}

    async def classes(_session: Any, _project: Any) -> Any:
        return [SimpleNamespace(total=3), SimpleNamespace(total=2)]

    async def space(_session: Any, _project: Any, _target: Any) -> Any:
        return SimpleNamespace(vector_table=VECTOR_TABLE, id=uuid.UUID(int=7))

    async def by_state(*_a: Any, **_k: Any) -> StateCounts:
        return StateCounts(embedded=5, not_selected=1, deferred=2, failed=1)

    monkeypatch.setattr(hs, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(hs, 'project_tx', lambda session, _p: _Tx())
    monkeypatch.setattr(hs, 'project_totals', totals)
    monkeypatch.setattr(hs, 'class_count_rows', classes)
    monkeypatch.setattr(hs.embedding_spaces, 'get_primary_space', space)
    monkeypatch.setattr(hs.vector_state_counts, 'count_by_state', by_state)
    monkeypatch.setattr(hs, 'current_project_id', lambda: PROJECT)
    assert await hs.pipeline_health_snapshot() == {
        'total_crops': 9,
        'validated': 2,
        'unvalidated': 7,
        'has_class': 5,
        'unembedded': 4,
    }


# --- a whole run: it never sends what it may not write ---------------------------------------


class _Labeler:
    identity = VlmIdentity('env@None', 'test-vlm')
    model = 'fake-vlm'
    _pack = GENERIC_ITEM_PACK
    crop_max_side = None

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def assist_batch(self, crops: list[Any], *_a: Any, **_k: Any) -> list[Any]:
        self.sent.extend(c.img_id for c in crops)
        return [
            VlmClassPrediction(
                img_id=c.img_id,
                class_name='sportscar',
                confidence='high',
                attributes={'color': AttributeValue(value='red', confidence='high')},
            )
            for c in crops
        ]


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_a_run_writes_opinions_and_assist_answers_and_leaves_a_decision_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.vlm_record_world import VlmWorld, item
    from src.routers.curation.pipeline_public import pipeline_auto_label
    from src.services.curation import auto_label_run
    from src.services.curation.autolabel import vlm_stage

    record = AutolabelRecord(
        items=[
            Item(1, 'plain'),
            Item(2, 'person', class_source='human', validated=True),
            Item(3, 'imported', class_source='external_label', validated=True),
            # a class a combine carried from a person of the source project is a human class
            Item(4, 'carried', class_source='human', validated=False),
            Item(5, 'frozen', holdout=True),
            Item(6, 'shelved', excluded=True),
            Item(7, 'import_guess', class_source='external_label', validated=False),
        ]
    ).install(monkeypatch)
    world = VlmWorld({c.crop_id: item() for c in record.items})
    world.install(monkeypatch, with_registry=False)
    labeler = _Labeler()
    assist: dict[str, dict[str, Any]] = {}

    async def write_assist(_meta: Any, rows: Any, _crops: Any) -> int:
        assist.update(rows)
        return len(rows)

    monkeypatch.setattr(vlm_stage, 'get_vlm_labeler', lambda *_a, **_k: labeler)
    monkeypatch.setattr(vlm_stage, 'resolve_pack', lambda *_a, **_k: GENERIC_ITEM_PACK)
    monkeypatch.setattr(vlm_stage, 'write_assist_answers', write_assist)
    monkeypatch.setattr(auto_label_run, 'resolve_run_prompt_pack', _pack_none)
    monkeypatch.setattr(vlm_stage, 'require_item_attributes', lambda *_a, **_k: None)
    registry = InMemoryRegistry()
    registry.seed_rows([{'class_id': 7, 'class_name': 'sportscar'}])
    use_registry(registry)
    monkeypatch.setattr(
        'src.services.labeling.vlm_class_names.format_class_catalog', lambda *_a, **_k: ''
    )

    summary = await pipeline_auto_label(run_vlm=True, vlm_attributes=True)

    wanted = {'plain', 'import_guess'}
    assert set(labeler.sent) == wanted
    assert set(world.written) == wanted
    assert set(assist) == wanted
    assert {row['class_name'] for row in assist.values()} == {'sportscar'}
    assert summary['stages']['vlm']['updated'] == 2
    assert summary['stages']['unvalidated_after_promote'] == 2
    # the dashboard's "left for a person" counts what a person has not validated, even the locked
    assert summary['final']['unvalidated'] == 5


async def _pack_none(_prompt_pack: Any) -> tuple[None, None]:
    return None, None
