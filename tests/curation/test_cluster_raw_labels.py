"""Raw VLM label clustering: pure clustering logic plus the end-to-end contract with
``GET /review/raw_label_clusters`` (the script writes the ``raw_label_clusters`` rows that endpoint reads)."""

from __future__ import annotations

import collections
import uuid
from typing import Any

import numpy as np
import pytest

from src.services.curation import raw_label_clusters as rlc


# =============================================================================
# The record, as the script and the endpoint read and write it
# =============================================================================


class FakeLabelRecord:
    """The raw labels of one project (an opinion per item) and its ``raw_label_clusters`` rows.

    The statements are ``src/db/repos/raw_labels.py`` and ``results.upsert_results`` (their SQL and
    plans: ``tests/db/test_raw_labels.py``); here the flow is under test. ``upsert`` keeps a row
    unless its values differ, as the statement does."""

    def __init__(self, opinions: list[tuple[str | None, str, str | None]]) -> None:
        self.opinions = opinions  # (raw label, outcome, class name)
        self.rows: dict[str, dict[str, Any]] = {}
        self.upserts: list[list[str]] = []

    async def label_counts(
        self, _session: Any, _project: Any, *, max_terms: int, unmatched_only: bool
    ) -> list[tuple[str, int]]:
        counts = collections.Counter(
            raw
            for raw, outcome, _cls in self.opinions
            if raw is not None and (outcome == 'unmatched' or not unmatched_only)
        )
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:max_terms]

    async def upsert(self, _session: Any, _project: Any, writes: Any) -> int:
        changed = 0
        for write in writes:
            assert write.table == 'raw_label_clusters'
            self.upserts.append([r['raw_label'] for r in write.rows])
            for row in write.rows:
                if self.rows.get(row['raw_label']) != row:
                    self.rows[row['raw_label']] = dict(row)
                    changed += 1
        return changed

    async def clustered(self, _session: Any, _project: Any) -> list[Any]:
        from src.db.repos.raw_labels import ClusteredLabel

        groups: dict[tuple[str, str | None], list[str]] = collections.defaultdict(list)
        for raw, outcome, cls in self.opinions:
            if raw is not None and raw in self.rows:
                groups[(raw, cls)].append(outcome)
        return [
            ClusteredLabel(
                self.rows[raw]['label_cluster_id'],
                self.rows[raw]['cluster_name'],
                raw,
                cls,
                len(outcomes),
                outcomes.count('unmatched'),
            )
            for (raw, cls), outcomes in sorted(
                groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or '')
            )
        ]

    def install(self, monkeypatch: pytest.MonkeyPatch, script: Any) -> None:
        from contextlib import asynccontextmanager

        from src.services.curation import review_terms

        @asynccontextmanager
        async def tx(*_a: Any, **_k: Any) -> Any:
            yield object()

        async def analyser(*_a: Any, **_k: Any) -> int:
            return 7

        monkeypatch.setattr(script, 'current_project_id', lambda: uuid.UUID(int=1))
        monkeypatch.setattr(script, 'async_session_factory', lambda: lambda: tx())
        monkeypatch.setattr(script, 'project_tx', tx)
        monkeypatch.setattr(script, 'get_or_create_analyser', analyser)
        monkeypatch.setattr(script, 'upsert_results', self.upsert)
        monkeypatch.setattr(script.raw_labels, 'label_counts', self.label_counts)
        monkeypatch.setattr(review_terms, 'project_tx', tx)
        monkeypatch.setattr(review_terms.raw_labels, 'raw_label_clusters', self.clustered)


def _corpus() -> FakeLabelRecord:
    rows: list[tuple[str | None, str, str | None]] = []

    def add(raw: str | None, count: int, outcome: str, class_name: str | None = None) -> None:
        rows.extend([(raw, outcome, class_name)] * count)

    add('pickup truck', 6, 'unmatched')
    add('pick-up truck', 4, 'unmatched')
    add('pickup-truck', 3, 'matched', 'truck')
    add('forklift', 5, 'unmatched')
    add('fork lift', 3, 'unmatched')
    add('zebra crossing', 1, 'unmatched')  # below min_count -> singleton
    add(None, 4, 'matched', 'car')  # no raw label: never read
    return FakeLabelRecord(rows)


# =============================================================================
# Pure logic
# =============================================================================


class TestClusterTerms:
    def test_stable_id_is_positive_int32_and_deterministic(self) -> None:
        a = rlc.stable_label_cluster_id('pickup truck')
        assert a == rlc.stable_label_cluster_id('pickup truck')
        assert 0 <= a <= 0x7FFFFFFF
        assert a != rlc.stable_label_cluster_id('forklift')

    def test_hash_embed_groups_spelling_variants(self) -> None:
        v = rlc.hash_embed(['pickup truck', 'pick-up truck', 'forklift'])
        assert float(v[0] @ v[1]) > float(v[0] @ v[2])
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, rtol=1e-5)

    def test_clusters_named_after_most_frequent_member(self) -> None:
        terms = ['pickup truck', 'pick-up truck', 'forklift', 'fork lift', 'zebra crossing']
        counts = [6, 4, 5, 3, 1]
        out = rlc.cluster_terms(terms, counts, rlc.hash_embed, distance_threshold=0.6)
        assert out['pick-up truck'].cluster_name == 'pickup truck'
        assert out['pick-up truck'].label_cluster_id == out['pickup truck'].label_cluster_id
        assert out['fork lift'].cluster_name == 'forklift'
        assert out['forklift'].label_cluster_id != out['pickup truck'].label_cluster_id
        # Below min_count: its own singleton, zero distance.
        assert out['zebra crossing'].cluster_name == 'zebra crossing'
        assert out['zebra crossing'].distance == 0.0

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match='same length'):
            rlc.cluster_terms(['a'], [1, 2], rlc.hash_embed)

    def test_rank_orders_by_item_volume(self) -> None:
        a = rlc.ClusterAssignment(1, 'big', 0.0)
        b = rlc.ClusterAssignment(2, 'small', 0.0)
        ranked = rlc.rank_clusters({'x': a, 'y': a, 'z': b}, {'x': 3, 'y': 4, 'z': 5})
        assert [c['cluster_name'] for c in ranked] == ['big', 'small']
        assert ranked[0]['n_items'] == 7
        assert ranked[0]['sample_terms'][0] == {'label': 'y', 'count': 4}


# =============================================================================
# Script <-> endpoint contract
# =============================================================================


@pytest.fixture
def script_mod():
    from scripts.curation import cluster_raw_labels

    return cluster_raw_labels


@pytest.mark.asyncio
async def test_script_writes_one_row_per_raw_label_that_the_review_endpoint_reads(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation import review_terms

    record = _corpus()
    record.install(monkeypatch, script_mod)

    # Before the script runs, the endpoint is the documented empty state.
    before = await review_terms.raw_label_clusters(None, uuid.UUID(int=1), 50, 5)  # type: ignore[arg-type]
    assert before['status'] == 'empty'

    summary = await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6)
    # one row per label, not per item (the corpus has 22 labelled opinions)
    assert summary['write'] == {'labels': 6, 'changed': 6}
    assert set(record.rows) == {
        'pickup truck', 'pick-up truck', 'pickup-truck', 'forklift', 'fork lift', 'zebra crossing',
    }  # fmt: skip
    for label, row in record.rows.items():
        assert row['label_cluster_id'] == rlc.stable_label_cluster_id(row['cluster_name']), label
        assert row['analyser_id'] == 7
    assert record.upserts == [sorted(record.rows)]  # in label order, so two runs cannot deadlock

    after = await review_terms.raw_label_clusters(None, uuid.UUID(int=1), 50, 5)  # type: ignore[arg-type]
    assert after['status'] == 'ok'
    by_name = {c['cluster_name']: c for c in after['clusters']}
    pickup = by_name['pickup truck']
    assert pickup['n_crops'] == 13
    assert pickup['n_unmatched'] == 10
    assert {s['label'] for s in pickup['sample_terms']} == {
        'pickup truck',
        'pick-up truck',
        'pickup-truck',
    }
    assert pickup['parent_class_suggestion'] == 'truck'
    assert by_name['forklift']['n_crops'] == 8
    assert by_name['forklift']['parent_class_suggestion'] is None
    # Ranked by volume.
    assert after['clusters'][0]['cluster_name'] == 'pickup truck'


@pytest.mark.asyncio
async def test_dry_run_writes_nothing(script_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    record = _corpus()
    record.install(monkeypatch, script_mod)
    summary = await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6, dry_run=True)
    assert summary['n_clusters'] >= 3
    assert record.upserts == []
    assert record.rows == {}


@pytest.mark.asyncio
async def test_unmatched_only_skips_resolved_labels(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _corpus()
    record.install(monkeypatch, script_mod)
    await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6, unmatched_only=True)
    assert 'pickup-truck' not in record.rows  # only ever resolved
    assert 'pickup truck' in record.rows


@pytest.mark.asyncio
async def test_a_second_run_over_the_same_labels_changes_nothing(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _corpus()
    record.install(monkeypatch, script_mod)
    first = await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6)
    stored = {k: dict(v) for k, v in record.rows.items()}
    second = await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6)
    assert (first['write']['changed'], second['write']['changed']) == (6, 0)
    assert record.rows == stored  # same ids, so the screen's keys stay


@pytest.mark.asyncio
async def test_a_label_past_max_terms_keeps_the_row_an_earlier_run_gave_it(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _corpus()
    record.install(monkeypatch, script_mod)
    await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6)
    before = dict(record.rows['zebra crossing'])
    await script_mod.run(embed=rlc.hash_embed, distance_threshold=0.6, max_terms=2)
    assert record.rows['zebra crossing'] == before
    assert len(record.rows) == 6


def test_auto_embedder_falls_back_to_hash(script_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise ImportError('not installed')

    monkeypatch.setattr(script_mod, '_pe_embedder', _boom)
    monkeypatch.setattr(script_mod, '_st_embedder', _boom)
    fn, label = script_mod.resolve_embedder('auto', 'm')
    assert label == 'hash'
    assert fn is rlc.hash_embed


@pytest.mark.asyncio
async def test_unmatched_terms_serves_the_total_and_the_top_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager

    from src.services.curation import review_terms

    @asynccontextmanager
    async def tx(*_a: Any, **_k: Any) -> Any:
        yield

    async def total(_s: Any, _p: Any) -> int:
        return 14

    async def terms(_s: Any, _p: Any, *, size: int) -> list[tuple[str, int]]:
        assert size == 2
        return [('pickup truck', 10), ('forklift', 4)]

    monkeypatch.setattr(review_terms, 'project_tx', tx)
    monkeypatch.setattr(review_terms.raw_labels, 'unmatched_total', total)
    monkeypatch.setattr(review_terms.raw_labels, 'unmatched_terms', terms)
    assert await review_terms.unmatched_terms(None, uuid.UUID(int=1), 2) == {  # type: ignore[arg-type]
        'total_unmatched': 14,
        'top_terms': [
            {'label': 'pickup truck', 'count': 10},
            {'label': 'forklift', 'count': 4},
        ],
    }
