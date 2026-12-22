"""What a copy placed in the target and never wrote a row for: the job's checkpoint names a page's photos
before their files are placed, a resumed job removes what no row names before it copies again, and the
periodic sweep does the same for a job that will not run again (failed, canceled).

Offline: the pages, the rows, the hash lock and the front are fakes. The statements the sweep runs are
planned in ``tests/db/test_send_copy_plans.py`` (marker ``db``).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.services.periodic import copy_leftovers
from src.services.periodic.runner import TickReport
from src.services.projects.combine import execute, record_copy, source_hold


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

SHA = 'ab' * 32
SOURCE: Any = SimpleNamespace(id=uuid.UUID(int=1), slug='lib', lock_key=4)
TARGET: Any = SimpleNamespace(id=uuid.UUID(int=2), slug='cars', lock_key=9, status='active')
KEY = f'store/projects/4/originals/ab/{SHA}'
PLACED = f'store/projects/9/originals/ab/{SHA}'


@contextlib.asynccontextmanager
async def _session() -> AsyncIterator[object]:
    yield object()


@contextlib.asynccontextmanager
async def _tx(_s: Any, _p: Any) -> AsyncIterator[None]:
    yield


def _removal(monkeypatch: pytest.MonkeyPatch, named: set[str]) -> list[Any]:
    steps: list[Any] = []

    async def lock(_s: Any, key: int, shas: Any) -> None:
        steps.append(('lock', key, list(shas)))

    async def count(_s: Any, _p: uuid.UUID, shas: Any) -> dict[str, int]:
        return {s: 1 for s in shas if s in named}

    async def forget(project_key: int, keys: Any) -> int:
        steps.append(('forget', project_key, list(keys)))
        return len(keys)

    monkeypatch.setattr(source_hold, 'async_session_factory', lambda: _session)
    monkeypatch.setattr(source_hold, 'project_tx', _tx)
    monkeypatch.setattr(source_hold, 'lock_original_hashes', lock)
    monkeypatch.setattr(source_hold, 'count_rows_naming_original', count)
    monkeypatch.setattr(
        source_hold, 'get_photo_path_client', lambda: SimpleNamespace(forget_originals=forget)
    )
    return steps


def test_what_was_placed_and_no_row_names_is_removed_from_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _removal(monkeypatch, named=set())
    asyncio.run(source_hold.settle_placed(TARGET, 'lib', [[KEY, SHA]]))
    assert steps == [('lock', 9, [SHA]), ('forget', 9, [PLACED])]


def test_the_originals_of_landed_stills_no_row_names_are_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _removal(monkeypatch, named=set())
    asyncio.run(source_hold.settle_stills(TARGET, [SHA]))
    assert steps == [('lock', 9, [SHA]), ('forget', 9, [PLACED])]


def test_a_placed_original_a_row_names_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = _removal(monkeypatch, named={SHA})
    asyncio.run(source_hold.settle_placed(TARGET, 'lib', [[KEY, SHA]]))
    assert steps == [('lock', 9, [SHA])]


@dataclass(frozen=True)
class _PageCtx:
    target: Any = field(default_factory=lambda: TARGET)
    sources: tuple[Any, ...] = (SOURCE,)
    op_ids: tuple[uuid.UUID, ...] = field(default_factory=lambda: (uuid.UUID(int=3),))
    job_id: uuid.UUID = field(default_factory=lambda: uuid.UUID(int=4))
    vector_plan: Any = field(default_factory=dict)


@dataclass
class _Ctx:
    resume_from: Any
    steps: list[Any]

    def cancelled(self) -> bool:
        return False

    def lost(self) -> bool:
        return False

    async def checkpoint(self, cursor: Any) -> None:
        self.steps.append(('checkpoint', cursor))

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def _copy_all(monkeypatch: pytest.MonkeyPatch, resume_from: Any) -> list[Any]:
    steps: list[Any] = []
    photo = SimpleNamespace(photo_key=1, storage_key=KEY, content_sha256=bytes.fromhex(SHA))

    async def read_page(_record: Any, **_kw: Any) -> Any:
        steps.append('read')
        return SimpleNamespace(photos=(photo,), last_key=1, n_left_out_by_rules=2, exhausted=True)

    async def copy_page(*_a: Any) -> Any:
        steps.append('copy')
        return record_copy.PageResult(Counter(images_copied=1), 0)

    async def settle(target: Any, source_slug: str, photos: Any) -> None:
        steps.append(('settle', target.slug, source_slug, photos))

    async def close(*_a: Any) -> None:
        return None

    monkeypatch.setattr(execute, 'read_page', read_page)
    monkeypatch.setattr(execute.record_copy, 'copy_page', copy_page)
    monkeypatch.setattr(execute.source_hold, 'settle_placed', settle)
    monkeypatch.setattr(execute, '_close_operation', close)
    plan: Any = SimpleNamespace(
        request=SimpleNamespace(
            sources=[SimpleNamespace(include=SimpleNamespace(label_states=[]))]
        ),
        selection=None,
        images_total=1,
    )
    page_ctx: Any = _PageCtx()
    ctx: Any = _Ctx(resume_from, steps)
    asyncio.run(execute._copy_all(ctx, plan, page_ctx, [{}]))
    return steps


def test_a_page_is_named_in_the_checkpoint_before_its_files_are_placed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _copy_all(monkeypatch, None)
    assert [s if isinstance(s, str) else s[0] for s in steps] == [
        'read', 'checkpoint', 'copy', 'checkpoint',
    ]  # fmt: skip
    before, after = steps[1][1], steps[3][1]
    assert before['placing'] == {'source': 'lib', 'photos': [[KEY, SHA]]}
    # the page is read again on resume: its counts are not yet in the cursor it resumes from
    assert (before['last'], before['counts']) == ({}, {})
    assert 'placing' not in after
    assert after['counts'] == {'images_left_out_by_rules': 2, 'images_copied': 1}


def test_a_resumed_job_settles_what_it_was_placing_before_it_copies_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placing = {'source': 'lib', 'photos': [[KEY, SHA]]}
    steps = _copy_all(monkeypatch, {'placing': placing, 'last': {}, 'counts': {}})
    assert steps[:2] == [('settle', 'cars', 'lib', [[KEY, SHA]]), 'read']


LANDED = [1, 'a' * 32, 2.0, SHA]


class _Sweep:
    """The stopped jobs the sweep reads, a page at a time, and what it does with each."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        checkpoint: dict[str, Any],
        *,
        busy: bool = False,
        library: Any = SOURCE,
        pages: int = 1,
    ) -> None:
        self.steps: list[Any] = []
        self.jobs = [uuid.UUID(int=7 + n) for n in range(pages)]
        self.job = self.jobs[0]
        self.keep: Any = object()

        def dead_copies(after: uuid.UUID | None) -> list[Any]:
            left = [j for j in self.jobs if after is None or j > after]
            return [
                copy_leftovers.DeadCopy(
                    job_id=job,
                    project_id=SOURCE.id,
                    target=TARGET,
                    source_slug='lib',
                    library=library,
                    keep=self.keep,
                    checkpoint=checkpoint,
                    busy=busy,
                )
                for job in left[:1]
            ]

        async def settle(target: Any, source_slug: str, photos: Any) -> None:
            self.steps.append(('placed', target.slug, source_slug, photos))

        async def stills(target: Any, shas: Any) -> None:
            self.steps.append(('stills', target.slug, shas))

        async def landing(job_id: Any, lib: Any, target: Any, saved: Any, keep: Any) -> set[int]:
            assert keep is self.keep
            self.steps.append(('landing', job_id, lib.slug, target.slug, saved))
            return set()

        async def drop(job: Any) -> None:
            self.steps.append(('drop', job.job_id))

        monkeypatch.setattr(copy_leftovers, 'dead_copies', dead_copies)
        monkeypatch.setattr(copy_leftovers.source_hold, 'settle_placed', settle)
        monkeypatch.setattr(copy_leftovers.source_hold, 'settle_stills', stills)
        monkeypatch.setattr(copy_leftovers, 'settle_landing', landing)
        monkeypatch.setattr(copy_leftovers, '_drop', drop)

    def run(self) -> TickReport:
        report = TickReport()
        asyncio.run(copy_leftovers.settle_dead_copies(report))
        return report


PLACING = {'source': 'lib', 'photos': [[KEY, SHA]]}


def test_a_job_that_will_not_run_again_has_its_placed_files_and_landed_stills_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sweep = _Sweep(monkeypatch, {'placing': PLACING, 'stills': {'landing': [LANDED]}})
    report = sweep.run()
    assert sweep.steps == [
        ('placed', 'cars', 'lib', [[KEY, SHA]]),
        ('landing', sweep.job, 'lib', 'cars', [LANDED]),
        ('drop', sweep.job),
    ]
    assert report.done == [str(sweep.job)]


def test_a_source_that_is_gone_still_has_what_it_left_in_the_target_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sweep = _Sweep(monkeypatch, {'placing': PLACING, 'stills': {'landing': [LANDED]}}, library=None)
    sweep.run()
    assert sweep.steps == [
        ('placed', 'cars', 'lib', [[KEY, SHA]]),
        ('stills', 'cars', [SHA]),
        ('drop', sweep.job),
    ]


def test_every_page_of_stopped_jobs_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    sweep = _Sweep(monkeypatch, {'placing': PLACING}, pages=3)
    report = sweep.run()
    assert report.done == [str(j) for j in sweep.jobs]


def test_nothing_is_removed_while_another_copy_into_the_target_is_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sweep = _Sweep(monkeypatch, {'placing': PLACING}, busy=True)
    report = sweep.run()
    assert sweep.steps == []
    assert report.skipped_busy == [str(sweep.job)]


@pytest.mark.parametrize('error', [OSError, LookupError, ValueError, RuntimeError])
def test_a_settle_that_fails_keeps_the_record_and_the_others_go_on(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    sweep = _Sweep(monkeypatch, {'placing': PLACING}, pages=2)
    first = True

    async def down(target: Any, _slug: str, _photos: Any) -> None:
        nonlocal first
        if first:
            first = False
            raise error('not now')
        sweep.steps.append(('placed', target.slug))

    monkeypatch.setattr(copy_leftovers.source_hold, 'settle_placed', down)
    report = sweep.run()
    assert sweep.steps == [('placed', 'cars'), ('drop', sweep.jobs[1])]
    assert list(report.failed) == [str(sweep.jobs[0])]
    assert report.done == [str(sweep.jobs[1])]
