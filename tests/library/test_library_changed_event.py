"""``library.changed``: one frame per commit group that changes what the library timeline shows.

Offline: the payload and the frame it becomes on the project's stream, the revision it carries (the timeline's own
hash over the default month list), who announces (a library, never a workspace) and where the three commit paths
call it (an ingest group, a registered video, a chunk of a trash, restore, lock, archive or hide act). The
transaction rule itself (a rolled-back group writes no row, the wake-up follows the commit) is
``tests/events/test_publish_transactional.py``.
"""

from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.domain.library_filter import UNDATED, UNDATED_BUCKET
from src.services.events import sse
from src.services.library import changes
from src.services.library.timeline import buckets_revision
from tests._fake_args import fake_session, fake_uuid


if TYPE_CHECKING:
    from src.db.repos.events import EventRow
    from src.services.events.listener import Subscription


SRC = Path(__file__).resolve().parents[2] / 'src'
PROJECT = '00000000-0000-4000-8000-000000000001'


def _months(
    monkeypatch: pytest.MonkeyPatch, rows: list[tuple[dt.date, int]]
) -> list[tuple[Any, Any]]:
    """The read of the shown photos per month, replaced; the calls it got."""
    asked: list[tuple[Any, Any]] = []

    async def shown(session: Any, project: Any) -> list[tuple[dt.date, int]]:
        asked.append((session, project))
        return rows

    monkeypatch.setattr(changes, 'shown_photos_per_month', shown)
    return asked


@pytest.mark.asyncio
async def test_the_revision_is_the_timelines_hash_of_the_default_month_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _months(
        monkeypatch,
        [(dt.date(2026, 11, 1), 3), (UNDATED_BUCKET, 2), (dt.date(2026, 12, 1), 12)],
    )
    session = object()
    revision = await changes.default_revision(fake_session(session), fake_uuid(PROJECT))
    served = [('2026-12', 12), ('2026-11', 3), (UNDATED, 2)]
    assert revision == buckets_revision(served)
    assert asked == [(session, PROJECT)]


@pytest.mark.asyncio
async def test_the_revision_follows_a_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _months(monkeypatch, [(dt.date(2026, 12, 1), 12)])
    before = await changes.default_revision(fake_session(object()), fake_uuid(PROJECT))
    _months(monkeypatch, [(dt.date(2026, 12, 1), 13)])
    after = await changes.default_revision(fake_session(object()), fake_uuid(PROJECT))
    assert before != after
    assert 0 <= before < 2**53, 'it fits a JavaScript number'


def test_the_service_holds_no_sql_the_repository_reads_the_counts() -> None:
    source = (SRC / 'services/library/changes.py').read_text(encoding='utf-8')
    assert 'text(' not in source
    assert '.execute(' not in source


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any], Any, Any]]:
    seen: list[tuple[str, dict[str, Any], Any, Any]] = []

    async def apublish(event_type: str, payload: Any, *, project: Any, session: Any) -> None:
        seen.append((event_type, dict(payload), project, session))

    async def revision(_session: Any, _project: Any) -> int:
        return 4242

    monkeypatch.setattr(changes, 'apublish', apublish)
    monkeypatch.setattr(changes, 'default_revision', revision)
    return seen


def _bound(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setattr(
        changes, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(kind=kind))
    )


@pytest.mark.asyncio
async def test_a_library_announces_one_frame_with_the_contract_payload(
    monkeypatch: pytest.MonkeyPatch, published: list[Any]
) -> None:
    _bound(monkeypatch, 'library')
    session = object()
    await changes.announce_library_changed(fake_session(session), fake_uuid(PROJECT), added=3)
    assert published == [
        (
            'library.changed',
            {'topic': 'library', 'revision': 4242, 'added': 3, 'kind': 'photos'},
            PROJECT,
            session,
        )
    ]


@pytest.mark.asyncio
async def test_a_workspace_has_no_timeline_and_announces_nothing(
    monkeypatch: pytest.MonkeyPatch, published: list[Any]
) -> None:
    _bound(monkeypatch, 'workspace')
    await changes.announce_library_changed(fake_session(object()), fake_uuid(PROJECT), added=3)
    assert published == []


def test_the_frame_is_named_library_changed_and_follows_the_library_topic() -> None:
    row = SimpleNamespace(
        xid=1,
        id=9,
        type='library.changed',
        payload={'topic': 'library', 'revision': 7, 'added': 1, 'kind': 'photos', 'ts': 1.0},
    )
    sub = SimpleNamespace(slug='holiday')
    frame = sse._frame(cast('Subscription', sub), cast('EventRow', row), 'library', None)
    assert frame is not None
    assert frame.event == 'library.changed'
    assert frame.data == {
        'topic': 'library',
        'revision': 7,
        'added': 1,
        'kind': 'photos',
        'ts': 1.0,
        'type': 'library.changed',
        'project': 'holiday',
    }
    assert sse._frame(cast('Subscription', sub), cast('EventRow', row), 'crop', None) is None, (
        'a crop-topic client does not get it'
    )


def _calls_of(path: str, name: str) -> list[ast.Call]:
    tree = ast.parse((SRC / path).read_text(encoding='utf-8'))
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, 'id', getattr(n.func, 'attr', '')) == name
    ]


@pytest.mark.parametrize(
    'path',
    [
        'services/curation/ingest_index.py',
        'services/library/video/uploads.py',
        'services/library/annotations.py',
    ],
)
def test_each_commit_path_announces_in_exactly_one_place(path: str) -> None:
    assert len(_calls_of(path, 'announce_library_changed')) == 1


def test_the_ingest_group_announces_after_its_photos_are_stored_and_in_the_same_transaction() -> (
    None
):
    source = (SRC / 'services/curation/ingest_index.py').read_text(encoding='utf-8')
    stored = source.index('await apublish_crops_created(made, session=session)')
    announced = source.index('await announce_library_changed(session, project')
    committed = source.index('async def _commit(')
    assert stored < announced < committed, (
        'inside _store_group, which _commit runs in its transaction'
    )


def test_only_the_moves_that_change_the_default_timeline_announce() -> None:
    from src.services.library.annotations import VISIBILITY_MOVES

    assert frozenset({'trashed', 'restored', 'locked', 'archived', 'hidden'}) == VISIBILITY_MOVES
