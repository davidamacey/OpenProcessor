"""``parent_classes`` restricts the region stage to matching items: ingest
seeds only those (``region_seed_status``) and the detection worker only
fetches those (``_fetch_pending``, which hands the profile's parents to the SQL poll). Matched on
``class_name`` or ``proposal_name``, case-insensitively (``lower()`` in the statement); an empty set
matches every item. The match itself runs in PostgreSQL: ``tests/db/test_region_writes.py`` plans it."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from scripts.curation.worker import cascade
from src.config.region_state import RegionStatus
from src.db.repos.region_results import pending_region_statement
from src.services.curation.item_doc import DetectedItem, region_seed_status


PROJECT = uuid.UUID('01a1f653-62b8-76b4-966a-c935b412020a')


@pytest.fixture
def profile_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.config import DetectionProfile
    from src.services.detection import profile_registry

    def _activate(parent_classes: str) -> None:
        profile_registry._reset_registry_for_tests()
        profile_registry.register_profile(
            DetectionProfile(
                name='wheel',
                parent_classes=frozenset(p.strip() for p in parent_classes.split(',') if p.strip()),
            ),
            default=True,
        )

    yield _activate
    profile_registry._reset_registry_for_tests()


def _item(class_name: str | None = None, proposal_name: str | None = None) -> DetectedItem:
    return DetectedItem(
        bbox_pixel=(0, 0, 10, 10), score=0.9, class_name=class_name, proposal_name=proposal_name
    )


def _sql(parents: list[str]) -> str:
    statement = pending_region_statement(PROJECT, limit=8, parent_classes=parents)
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    return str(compiled) + repr(compiled.params)


async def _parents_the_poll_asked_for(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: dict[str, Any] = {}

    async def poll(_session: Any, _project: Any, **kwargs: Any) -> list[Any]:
        asked.update(kwargs)
        return []

    @asynccontextmanager
    async def tx(session: Any, _project: Any):
        yield session

    @asynccontextmanager
    async def session():
        yield object()

    monkeypatch.setattr(cascade, 'pending_region_items', poll)
    monkeypatch.setattr(cascade, 'project_tx', tx)
    monkeypatch.setattr(cascade, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(cascade, 'current_project_id', lambda: PROJECT)
    await cascade._fetch_pending(batch_size=8)
    return list(asked['parent_classes'])


class TestSeedStatus:
    def test_no_profile_seeds_nothing(self) -> None:
        assert region_seed_status() is None
        assert region_seed_status(_item('car')) is None

    @pytest.mark.parametrize(
        ('class_name', 'proposal_name'),
        [('car', None), ('Car', None), (None, 'CAR'), ('truck', 'car'), ('unknown', ' car ')],
    )
    def test_matching_items_are_seeded(
        self, profile_env: Any, class_name: str | None, proposal_name: str | None
    ) -> None:
        profile_env('Car,Bus')
        assert (
            region_seed_status(_item(class_name, proposal_name)) is RegionStatus.PENDING_DETECTION
        )

    def test_non_matching_items_are_not_seeded(self, profile_env: Any) -> None:
        profile_env('car')
        assert region_seed_status(_item('person', 'person')) is None
        assert region_seed_status(_item()) is None
        # Without an item the answer is "the region stage is on".
        assert region_seed_status() is RegionStatus.PENDING_DETECTION

    def test_empty_parent_classes_seed_everything(self, profile_env: Any) -> None:
        profile_env('')
        assert region_seed_status(_item('person')) is RegionStatus.PENDING_DETECTION
        assert region_seed_status(_item()) is RegionStatus.PENDING_DETECTION


class TestPendingQuery:
    @pytest.mark.asyncio
    async def test_the_poll_gets_the_profile_parents(
        self, profile_env: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        profile_env('Car,bus')
        assert sorted(p.lower() for p in await _parents_the_poll_asked_for(monkeypatch)) == [
            'bus',
            'car',
        ]

    def test_the_statement_matches_class_or_proposal_name_case_insensitively(self) -> None:
        sql = _sql(['bus', 'car'])
        assert 'lower(project_classes_1.name)' in sql
        assert 'lower(detections_1.proposal_name)' in sql
        assert "['bus', 'car']" in sql

    def test_the_statement_lowercases_the_parents_it_is_given(self) -> None:
        statement = pending_region_statement(PROJECT, limit=8, parent_classes=['Car'])
        assert "['car']" in repr(statement.compile(dialect=postgresql.psycopg.dialect()).params)

    @pytest.mark.asyncio
    async def test_empty_parent_classes_add_no_filter(
        self, profile_env: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        profile_env('')
        assert await _parents_the_poll_asked_for(monkeypatch) == []
        assert 'EXISTS' not in _sql([])

    @pytest.mark.asyncio
    async def test_no_profile_adds_no_filter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert await _parents_the_poll_asked_for(monkeypatch) == []
