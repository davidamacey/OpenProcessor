"""The groups of plate text: folded-text order, keyset paging, the tier shown on the box, and
no group while the mode is off. The statements run in ``tests/db/test_plate_text_reads.py``."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from typing import Any

import pytest

from src.db.repos.plate_text_groups import GroupRow, RepresentativeRow
from src.services.curation import plate_text_groups as svc
from src.services.curation.list_cursor import CursorError


PROJECT = uuid.UUID(int=77)
STAMP = dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC)
FOLDS = ['AB-12', 'MN8BV5CX2ZL4', 'QW3RT7YU1OP9', 'ZZ-99', 'ZZ-98X']


class _Repo:
    """The three reads over a fixed list of folds, honouring ``after`` and ``limit`` as SQL does."""

    def __init__(self) -> None:
        self.after_seen: list[str | None] = []
        self.totals = 0
        self.rep_calls = 0

    async def group_rows(self, _s: Any, _p: Any, after: str | None, limit: int) -> list[GroupRow]:
        self.after_seen.append(after)
        rest = [f for f in sorted(FOLDS) if after is None or f > after]
        return [GroupRow(f, 2, STAMP, STAMP + dt.timedelta(minutes=1)) for f in rest[:limit]]

    async def group_total(self, _s: Any, _p: Any) -> tuple[int, bool]:
        self.totals += 1
        return len(FOLDS), False

    async def representatives(
        self, _s: Any, _p: Any, folds: list[str]
    ) -> dict[str, RepresentativeRow]:
        self.rep_calls += 1
        return {
            f: RepresentativeRow(f, uuid.UUID(int=n + 1), 'b2', [0.1, 0.1, 0.2, 0.3])
            for n, f in enumerate(folds)
        }


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> _Repo:
    fake = _Repo()

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def raw(*_a: Any) -> str:
        return 'raw'

    async def marked(*_a: Any) -> bool:
        return True

    async def not_covered(*_a: Any) -> bool:
        return False

    monkeypatch.setattr(svc, 'project_tx', tx)
    monkeypatch.setattr(svc, 'project_mode', raw)
    monkeypatch.setattr(svc, 'region_text_marked', marked)
    monkeypatch.setattr(svc, 'plate_crops_covered', not_covered)
    monkeypatch.setattr(svc, 'project_api_base', lambda: '/curation/projects/p')

    async def crop_cache_keys(_s: Any, _p: Any, crop_ids: Any) -> dict[str, str]:
        return dict.fromkeys(crop_ids, 'aaaaaaaaaaaa')

    monkeypatch.setattr(svc.photo_reads, 'crop_cache_keys', crop_cache_keys)
    for name in ('group_rows', 'group_total', 'representatives'):
        monkeypatch.setattr(svc, name, getattr(fake, name))
    return fake


@pytest.mark.asyncio
async def test_a_page_lists_the_folded_texts_in_order_with_their_representative(
    repo: _Repo,
) -> None:
    page = await svc.list_groups(object(), PROJECT, None, 3)  # type: ignore[arg-type]

    assert [g.text for g in page.groups] == ['AB-12', 'MN8BV5CX2ZL4', 'QW3RT7YU1OP9']
    assert page.effective_mode == 'raw'
    assert (page.total, page.total_capped) == (5, False)
    first = page.groups[0]
    assert first.n_items == 2
    rep = first.representative
    assert rep.same_text_as == f'{rep.crop_id}:{rep.box_id}'
    assert rep.thumbnail_url == (
        f'/curation/projects/p/crops/{rep.crop_id}/region_thumbnail?box_id=b2&c=aaaaaaaaaaaa'
    )
    assert page.next_cursor is not None


@pytest.mark.asyncio
async def test_the_next_page_resumes_after_the_last_text_and_counts_once(repo: _Repo) -> None:
    first = await svc.list_groups(object(), PROJECT, None, 3)  # type: ignore[arg-type]
    second = await svc.list_groups(object(), PROJECT, first.next_cursor, 3)  # type: ignore[arg-type]

    assert repo.after_seen == [None, 'QW3RT7YU1OP9']
    assert [g.text for g in second.groups] == ['ZZ-98X', 'ZZ-99']
    assert second.next_cursor is None
    assert second.total == 5
    assert repo.totals == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('cursor', ['not-a-cursor', 'e30='])
async def test_a_cursor_this_route_did_not_serve_is_refused(repo: _Repo, cursor: str) -> None:
    with pytest.raises(CursorError):
        await svc.list_groups(object(), PROJECT, cursor, 3)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_no_group_is_served_while_the_mode_is_off(
    repo: _Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def off(*_a: Any) -> str:
        return 'off'

    monkeypatch.setattr(svc, 'project_mode', off)

    page = await svc.list_groups(object(), PROJECT, None, 3)  # type: ignore[arg-type]

    assert (page.effective_mode, page.groups, page.total, page.next_cursor) == ('off', [], 0, None)
    assert repo.after_seen == []
    assert repo.rep_calls == 0
