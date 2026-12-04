"""``GET /crops`` and ``/crops/locate`` over a scripted service: the route's own work (parameters,
errors, the wire envelope) without a database. What the statements return is the database tests'
(``tests/db/test_item_reads.py``)."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos.item_reads import HiddenResult
from src.db.repos.item_records import ItemRecord, ItemStateRecord
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CarriedCounts, CropLocation, CropPage
from src.services.curation.list_locate import Absent, ListLocation


if TYPE_CHECKING:
    import pytest
    from fastapi.testclient import TestClient

BASE = '/curation/projects/default'
NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def state(**over: Any) -> ItemStateRecord:
    from dataclasses import fields

    base: dict[str, Any] = {f.name: None for f in fields(ItemStateRecord)} | {
        'photo_key': 1, 'crop_id': uuid.UUID(int=1), 'bbox': [0.1, 0.1, 0.5, 0.5], 'area': 0.16,
        'rank': 1, 'geometry_source': 'detector', 'geometry_revision': 0,
        'class_validated': False, 'class_unresolved': False, 'vlm_suggestion_dismissed': False,
        'needs_new_class': False, 'excluded': False, 'holdout': False, 'audit_sample': False,
        'combine_conflict': False, 'region_validated': False, 'region_count': 0,
        'region_rejected_count': 0, 'region_revision': 0, 'region_seen_seq': 0,
        'geometry_pinned': False, 'created_at': NOW, 'updated_at': NOW, 'vlm_class_empty': False,
    }  # fmt: skip
    return ItemStateRecord(**(base | over))


def record(n: int, **over: Any) -> ItemRecord:
    crop = uuid.UUID(int=n)
    return ItemRecord(
        item_key=n, crop_id=crop, photo_key=n, image_id=uuid.UUID(int=1000 + n),
        cache_key='aaaaaaaaaaaa', photo_source='camera', class_name=over.pop('class_name', None),
        state=state(crop_id=crop, photo_key=n, **over),
    )  # fmt: skip


def counts(
    total: Total, *, holdout: int = 0, excluded: int = 0, capped: bool = False
) -> CarriedCounts:
    return CarriedCounts(total, HiddenResult(holdout, excluded, capped))


@dataclass
class Scripted:
    """What the route's service calls answer, and what they were asked."""

    page: CropPage | Exception = field(
        default_factory=lambda: CropPage([], None, counts(Total.exact(0)))
    )
    location: CropLocation | Exception = field(
        default_factory=lambda: CropLocation(Absent('not_found'), Total.exact(0))
    )
    page_calls: list[dict[str, Any]] = field(default_factory=list)
    locate_calls: list[dict[str, Any]] = field(default_factory=list)
    record_ids: list[list[uuid.UUID]] = field(default_factory=list)
    record_masks: list[bool] = field(default_factory=list)
    by_ids: list[ItemRecord] = field(default_factory=list)


def script_services(monkeypatch: pytest.MonkeyPatch, script: Scripted) -> None:
    """Replace the object list's service calls (page, locate, records by id) with ``script``, in
    every module that imported them; the caller supplies the app and its session override."""
    from src.routers.curation import crops_list, table_view as table_route
    from src.services.curation import table_view as table_service

    async def crop_page(_session: Any, project_id: Any, f: Any, **kw: Any) -> CropPage:
        script.page_calls.append({'filter': f, **kw})
        if isinstance(script.page, Exception):
            raise script.page
        return script.page

    async def crop_locate(_session: Any, project_id: Any, f: Any, **kw: Any) -> CropLocation:
        script.locate_calls.append({'filter': f, **kw})
        if isinstance(script.location, Exception):
            raise script.location
        return script.location

    async def by_ids(_session: Any, project_id: Any, crop_ids: Any, **_kw: Any) -> list[ItemRecord]:
        script.record_ids.append(list(crop_ids))
        script.record_masks.append(bool(_kw.get('with_masks')))
        return script.by_ids

    monkeypatch.setattr(crops_list, 'current_project_id', lambda: uuid.UUID(int=77))
    monkeypatch.setattr(crops_list, 'crop_page', crop_page)
    monkeypatch.setattr(table_service, 'crop_page', crop_page)
    monkeypatch.setattr(table_route, 'current_project_id', lambda: uuid.UUID(int=77))
    monkeypatch.setattr(crops_list, 'crop_locate', crop_locate)
    monkeypatch.setattr(crops_list, 'crop_records_by_ids', by_ids)


def crops_client() -> TestClient:
    """The curation routers mounted on an app; the caller scripts the services and the session."""
    from _curation_app import mount_curation_routers
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    return TestClient(app)


def scripted_client(monkeypatch: pytest.MonkeyPatch, script: Scripted) -> TestClient:
    from src.core.db_session import get_db

    script_services(monkeypatch, script)
    client = crops_client()

    async def no_session() -> Any:
        yield object()

    client.app.dependency_overrides[get_db] = no_session  # type: ignore[attr-defined]
    return client


def refusing_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The real list service over no session: a filter of a family that has not moved is refused
    before any statement runs, so the answer is the one the route serves."""
    from src.core.db_session import get_db
    from src.routers.curation import crops_list

    monkeypatch.setattr(crops_list, 'current_project_id', lambda: uuid.UUID(int=77))
    client = crops_client()

    async def no_session() -> Any:
        yield NoStatementSession()

    client.app.dependency_overrides[get_db] = no_session  # type: ignore[attr-defined]
    return client


class NoStatementSession:
    """A session that opens a scoped block but answers no statement: a refusal raised while the
    filter is built still reaches the route, a read would fail the test."""

    def in_transaction(self) -> bool:
        return False

    async def execute(self, *_a: Any, **_kw: Any) -> Any:
        msg = 'a refused filter must not reach a statement'
        raise AssertionError(msg)


def assert_not_moved(
    client: TestClient, family: str, field: str, *, path: str = '/crops', **params: Any
) -> None:
    """``GET {path}`` with ``params`` answers the served 400 that names ``field`` and its
    ``family`` (``src/db/queries/item_filter/registry.py`` ``PENDING``)."""
    r = client.get(f'{BASE}{path}', params=params)
    assert r.status_code == 400, r.text
    detail = r.json()['detail']
    assert field in detail, detail
    assert f'the {family} filter has not moved' in detail, detail


__all__ = [
    'BASE',
    'ListLocation',
    'NoStatementSession',
    'Scripted',
    'assert_not_moved',
    'counts',
    'record',
    'refusing_client',
    'script_services',
    'scripted_client',
]
