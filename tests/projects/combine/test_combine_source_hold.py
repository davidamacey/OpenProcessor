"""A photo erased, or taken out of reach by the rules, between a page's read and its copy: the write
transaction holds the source photos it copies, asks the send's ``keep`` again under the source's binding,
and first removes what was already placed for a photo it leaves out, under the original's hash lock.

Offline: the row lock, the rows and the front are fakes; the waiting on a running erasure is PostgreSQL's
row lock (``FOR KEY SHARE`` against the erasure's ``FOR UPDATE``), proven over real rows in
``tests/library/test_send_carries_corrections.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.services.projects.combine import record_copy, runs, source_hold
from src.services.projects.combine.page_plan import Matched, PagePlan
from src.services.projects.combine.storage import KeyPlan
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest

SOURCE: Any = SimpleNamespace(id=uuid.UUID(int=1), slug='lib')
TARGET: Any = SimpleNamespace(id=uuid.UUID(int=2), slug='cars', lock_key=9)


def _photo(key: int) -> Any:
    return SimpleNamespace(
        photo_key=key, storage_key=f'key-{key}', content_sha256=bytes([key]) * 32
    )


def test_an_erased_source_photo_is_neither_stored_nor_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def hold(_s: Any, source_id: uuid.UUID, keys: Any, keep: Any = None) -> set[int]:
        asked.append((source_id, sorted(keys), keep))
        return {1, 3} & set(keys)

    monkeypatch.setattr(source_hold.runs, 'hold_source_photos', hold)
    matched = Matched(photo=_photo(3), target_key=30, copied_here=False)
    gone_match = Matched(photo=_photo(4), target_key=40, copied_here=False)
    plan = PagePlan((_photo(1), _photo(2)), (matched, gone_match), (), ())
    rule: Any = object()
    kept, gone, dropped = asyncio.run(
        source_hold.hold_sources(fake_session(), SOURCE, plan, keep=rule)
    )
    assert [p.photo_key for p in kept.new] == [1]
    assert [m.photo.photo_key for m in kept.duplicate] == [3]
    assert [p.photo_key for p in gone] == [2]
    assert dropped == 2  # the new one and the merge
    assert asked == [(SOURCE.id, [1, 2, 3, 4], rule)]


def test_the_rules_are_asked_again_under_the_sources_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound: list[uuid.UUID] = []
    begun: list[bool] = []

    class _Session:
        async def connection(self) -> None:
            begun.append(True)

    @contextlib.asynccontextmanager
    async def rebound(_s: Any, project: uuid.UUID) -> AsyncIterator[None]:
        assert begun  # a transaction not yet begun cannot be bound to another project
        bound.append(project)
        yield
        bound.pop()

    async def hold(_s: Any, keys: Any) -> set[int]:
        assert bound == [SOURCE.id]
        return set(keys) - {2}

    async def keep(_s: Any, project: uuid.UUID, keys: Any) -> list[int]:
        assert bound == [SOURCE.id]
        assert (project, keys) == (SOURCE.id, [1, 3])
        return [1]  # 3 was trashed, hidden or locked since the page was read

    monkeypatch.setattr(runs, 'rebound_project', rebound)
    monkeypatch.setattr(runs, 'hold_photos', hold)
    held = asyncio.run(
        runs.hold_source_photos(fake_session(_Session()), SOURCE.id, [1, 2, 3], keep)
    )
    assert held == {1}


class _Removal:
    """The hash lock, the rows that name an original or a key, and the front, in the order asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, named: set[str], held: set[str]) -> None:
        self.steps: list[Any] = []

        async def lock(_s: Any, key: int, shas: Any) -> None:
            self.steps.append(('lock', key, sorted(shas)))

        async def count(_s: Any, _p: uuid.UUID, shas: Any) -> dict[str, int]:
            self.steps.append(('count',))
            return {s: 1 for s in shas if s in named}

        async def at_keys(_s: Any, _p: uuid.UUID, keys: Any) -> dict[str, list[Any]]:
            return {k: [object()] for k in keys if k in held}

        async def forget(project_key: int, keys: Any) -> int:
            self.steps.append(('forget', project_key, list(keys)))
            return len(keys)

        monkeypatch.setattr(source_hold, 'lock_original_hashes', lock)
        monkeypatch.setattr(source_hold, 'count_rows_naming_original', count)
        monkeypatch.setattr(source_hold, 'stored_at_keys', at_keys)
        monkeypatch.setattr(
            source_hold, 'get_photo_path_client', lambda: SimpleNamespace(forget_originals=forget)
        )


def test_only_what_no_row_names_is_removed_and_under_the_hash_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copied, named_copy = tmp_path / 'copied.jpg', tmp_path / 'named.jpg'
    copied.write_bytes(b'x')
    named_copy.write_bytes(b'y')
    sha2, sha4 = _photo(2).content_sha256.hex(), _photo(4).content_sha256.hex()
    removal = _Removal(monkeypatch, named={sha4}, held={'target-3'})
    plans = [
        KeyPlan('copied', 'key-1', 'target-1', None, copied),
        KeyPlan('kept', 'key-2', None),
        KeyPlan('copied', 'key-3', 'target-3', None, named_copy),
        KeyPlan('kept', 'key-4', None),  # the same bytes were uploaded into the target meanwhile
    ]
    placed = {'key-1': 'target-1', 'key-2': 'target-2', 'key-3': 'target-3', 'key-4': 'target-4'}

    asyncio.run(
        source_hold.unplace(
            fake_session(),
            TARGET,
            {f'key-{n}': _photo(n).content_sha256.hex() for n in (1, 2, 3, 4)},
            plans,
            placed,
        )
    )

    assert (copied.exists(), named_copy.exists()) == (False, True)
    assert removal.steps == [
        ('lock', 9, sorted([sha2, sha4])),
        ('count',),
        ('forget', 9, ['target-2']),
    ]


def test_the_removal_commits_before_the_page_is_written_and_the_drop_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []
    plan = PagePlan((_photo(1), _photo(2)), (), (), ())

    @contextlib.asynccontextmanager
    async def session() -> AsyncIterator[object]:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> AsyncIterator[None]:
        steps.append('begin')
        yield
        steps.append('commit')

    async def read_plan(*_a: Any) -> Any:
        return record_copy._Seen(plan, {})

    async def place(*_a: Any) -> Any:
        return {'key-1': 'target-1', 'key-2': 'target-2'}, Counter()

    async def hold(_s: Any, _src: Any, asked: PagePlan, *, keep: Any) -> Any:
        steps.append(f'hold {[p.photo_key for p in asked.new]}')
        gone = tuple(p for p in asked.new if p.photo_key == 2)
        kept = PagePlan(tuple(p for p in asked.new if p.photo_key != 2), (), (), ())
        return kept, gone, len(gone)

    async def unplace(_s: Any, _t: Any, gone: Any, *_a: Any) -> None:
        steps.append(f'remove {sorted(gone)}')

    class _Writer:
        def __init__(self, _s: Any, _c: Any, _i: int, _p: Any, seen: Any, _placed: Any) -> None:
            self.plan = seen.plan

        async def run(self) -> record_copy.PageResult:
            steps.append(f'write {[p.photo_key for p in self.plan.new]}')
            return record_copy.PageResult(Counter(images_copied=1), 0)

    monkeypatch.setattr(record_copy, '_read_plan', read_plan)
    monkeypatch.setattr(record_copy, 'place_files', place)
    monkeypatch.setattr(record_copy, 'target_key', _plan)
    monkeypatch.setattr(record_copy, 'async_session_factory', lambda: session)
    monkeypatch.setattr(record_copy, 'project_tx', tx)
    monkeypatch.setattr(record_copy, '_Writer', _Writer)
    monkeypatch.setattr(source_hold, 'hold_sources', hold)
    monkeypatch.setattr(source_hold, 'unplace', unplace)
    ctx: Any = SimpleNamespace(sources=(SOURCE,), target=TARGET, keep=None)

    page: Any = SimpleNamespace(photos=())
    result = asyncio.run(record_copy.copy_page(ctx, 0, page))

    assert steps == [
        'begin', 'hold [1, 2]', "remove ['key-2']", 'commit',
        'begin', 'hold [1]', 'write [1]', 'commit',
    ]  # fmt: skip
    assert result.counts == Counter(images_copied=1, images_left_out_by_rules=1)


def _plan(source_key: str, **_k: Any) -> KeyPlan:
    return KeyPlan('kept', source_key, None)
