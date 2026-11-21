"""Tests for :mod:`src.routers.curation.pipeline`.

Includes the ``TestPipelineSkipFilter`` class, exercising the sweep's skip rule for a recent
combined call. The combined-VLM-path cohort
tests that used to live in ``test_label_combined_wireup.py`` were
deleted with the ``_process_crop``/cohort-gate code they exercised —
see ``test_region_cascade_integrity.py`` and ``test_write_guards.py``
for the live pipeline's equivalent coverage.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry

from curation.autolabel_record_fakes import AutolabelRecord, Item


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.fixture(autouse=True)
def _no_crops_to_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The items these runs select are plain readable crops."""
    from curation.vlm_record_world import VlmWorld

    VlmWorld({}, anything=True).install(monkeypatch, with_registry=False, empty_answers=True)


class TestPipelineSkipFilter:
    """The sweep leaves out what a combined call classified in the last 24 h."""

    def test_the_sweep_skips_a_recent_combined_call_by_the_opinion_key(self) -> None:
        from src.db.repos import vlm_work

        sweep = vlm_work.sweep_sql(
            classifier_sources=['det_model'],
            skip_conf=0.8,
            combined_cutoff=datetime(2026, 11, 20, tzinfo=UTC),
            retry_cutoff=datetime(2026, 11, 20, tzinfo=UTC),
        )
        text = ' '.join(sweep.where.split())
        assert (
            'NOT coalesce((SELECT true FROM class_opinions c WHERE c.item_key = s.item_key AND '
            "c.source = 'vlm' AND c.via = 'combined' AND c.created_at >= :al_combined_cutoff), "
            'false)'
        ) in text
        # no class_source narrowing wraps it: any source that a combined call classified is skipped
        assert sweep.params['al_combined_cutoff'] == datetime(2026, 11, 20, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_the_cutoff_is_24_hours_before_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.services.curation.autolabel.selection import resolve_vlm_selection

        record = AutolabelRecord().install(monkeypatch)
        now = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
        selection = await resolve_vlm_selection(
            class_id=None,
            cluster_uid=None,
            classifier_confidence_skip_vlm=0.8,
            item_filter=None,
            max_vlm_crops=0,
            scope_override=None,
            now=now,
        )
        assert selection.where is not None
        assert selection.where.params['al_combined_cutoff'] == now - timedelta(hours=24)
        assert record.wheres == []


def install_registry(*classes: tuple[int, str]) -> None:
    """Make a registry holding ``(class_id, class_name)`` the bound project's."""
    registry = InMemoryRegistry()
    registry.seed_rows([{'class_id': i, 'class_name': n} for i, n in classes])
    use_registry(registry)


class TestPipelineClassIdScoping:
    """Task (d): ``class_id`` scopes the auto-label pipeline's cohort to a single registry class."""

    @staticmethod
    def _registry() -> None:
        install_registry((3, 'wooden_pallet'), (7, 'forklift'))

    @pytest.mark.asyncio
    async def test_class_id_unset_behavior_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No ``class_id`` -> the page carries no class filter and every class's items are in
        scope (pre-existing behavior)."""
        from src.routers.curation.pipeline_public import pipeline_auto_label

        self._registry()
        record = AutolabelRecord({3: ['pallet-1', 'pallet-2'], 7: ['forklift-1']}).install(
            monkeypatch
        )

        summary = await pipeline_auto_label(
            opensearch=object(),
            vlm_batch_size=32,
            vlm_concurrency=8,
            max_vlm_crops=0,
            classifier_confidence_skip_vlm=0.80,
            run_vlm=True,
            class_id=None,
        )

        assert summary['class_id'] is None
        assert record.pages, 'sanity: the page was read'
        assert 's.class_id = ANY' not in record.wheres[0].where
        # All three items across both classes are in scope.
        assert summary['stages']['unvalidated_after_promote'] == 3

    @pytest.mark.asyncio
    async def test_class_id_set_scopes_query_and_cohort(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``class_id=3`` -> the page asks for class 3, and only that class's two items are in
        scope: the other class's item never appears."""
        from src.routers.curation.pipeline_public import pipeline_auto_label

        self._registry()
        record = AutolabelRecord({3: ['pallet-1', 'pallet-2'], 7: ['forklift-1']}).install(
            monkeypatch
        )

        summary = await pipeline_auto_label(
            opensearch=object(),
            vlm_batch_size=32,
            vlm_concurrency=8,
            max_vlm_crops=0,
            classifier_confidence_skip_vlm=0.80,
            run_vlm=True,
            class_id=3,
        )

        assert summary['class_id'] == 3
        assert record._class_of(record.wheres[0]) == [3]
        assert summary['stages']['unvalidated_after_promote'] == 2


class TestVlmStageExplainsEmptySelection:
    """A ``run_vlm=true`` run that selects nothing must say why (fresh project)."""

    @staticmethod
    async def _run(run_vlm: bool) -> dict[str, Any]:
        from src.routers.curation.pipeline_public import pipeline_auto_label

        return await pipeline_auto_label(
            opensearch=object(),
            vlm_batch_size=32,
            vlm_concurrency=8,
            max_vlm_crops=0,
            classifier_confidence_skip_vlm=0.80,
            run_vlm=run_vlm,
            class_id=None,
        )

    @pytest.mark.asyncio
    async def test_fresh_project_reports_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        install_registry((3, 'x'))
        AutolabelRecord().install(monkeypatch)
        vlm = (await self._run(True))['stages']['vlm']
        assert vlm['skipped'] is True
        assert 'no unvalidated items' in vlm['reason']

    @pytest.mark.asyncio
    async def test_unembedded_items_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        install_registry((3, 'x'))
        AutolabelRecord(items=[Item(1, 'a', 3, embedded=False)]).install(monkeypatch)
        vlm = (await self._run(True))['stages']['vlm']
        assert 'none embedded' in vlm['reason']

    @pytest.mark.asyncio
    async def test_every_item_swept_out_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        install_registry((3, 'x'))
        AutolabelRecord(items=[Item(1, 'a', 3, swept_out=True)]).install(monkeypatch)
        vlm = (await self._run(True))['stages']['vlm']
        assert 'excluded from the sweep' in vlm['reason']

    @pytest.mark.asyncio
    async def test_run_vlm_false_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        install_registry((3, 'x'))
        AutolabelRecord().install(monkeypatch)
        vlm = (await self._run(False))['stages']['vlm']
        assert 'run_vlm=false' in vlm['reason']
