"""The export selection and its manifest: what is selected, what is written, and the one transaction.

Offline: a fake session stands in for the database. The rows and the plans are checked by
``tests/db/test_export_manifest.py``.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter.training_set import exportable_clause
from src.db.repos import export_reads as repo
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

PROJECT = uuid.uuid4()


def _row(item_key: int, photo_key: int) -> SimpleNamespace:
    return SimpleNamespace(
        photo_key=photo_key,
        item_key=item_key,
        image_id=uuid.UUID(int=photo_key),
        crop_id=uuid.UUID(int=1000 + item_key),
        storage_key=f'photos/{photo_key}.jpg',
        bbox=[0.1, 0.2, 0.5, 0.6],
        class_id=3,
        class_name='car',
        holdout=item_key == 2,
        dataset_split=None,
        source_stem=None,
        stratum=None,
        hard_negative=False,
        photo_items=2,
    )


class _Stream:
    def __init__(self, rows: list[SimpleNamespace], *, fail_after: int | None) -> None:
        self._rows, self._fail_after = rows, fail_after

    async def partitions(self, size: int) -> AsyncIterator[list[SimpleNamespace]]:
        for start in range(0, len(self._rows), size):
            if self._fail_after is not None and start >= self._fail_after:
                raise RuntimeError('connection lost')
            yield self._rows[start : start + size]


class _Session:
    """Records the order of the transaction's calls."""

    def __init__(self, rows: list[SimpleNamespace], *, fail_after: int | None = None) -> None:
        self.calls: list[str] = []
        self.options: dict[str, Any] = {}
        self.statements: list[Any] = []
        self._rows, self._fail_after = rows, fail_after
        self._open = False

    async def connection(self, execution_options: dict[str, Any]) -> None:
        self.calls.append('connection')
        self.options = execution_options
        self._open = True

    async def stream(self, statement: Any) -> _Stream:
        self.calls.append('stream')
        self.statements.append(statement)
        return _Stream(self._rows, fail_after=self._fail_after)

    def in_transaction(self) -> bool:
        return self._open

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.calls.append('execute')
        self.statements.append(statement)
        image_id = uuid.UUID(int=7)
        frames = [
            SimpleNamespace(
                image_id=image_id, _asdict=lambda: {'photo_key': 7, 'image_id': image_id}
            )
        ]
        assert params == {'project': PROJECT}
        return SimpleNamespace(all=lambda: frames)

    async def commit(self) -> None:
        self.calls.append('commit')
        self._open = False

    async def rollback(self) -> None:
        self.calls.append('rollback')
        self._open = False


def _sql(statement: Any) -> str:
    return str(statement.compile(dialect=postgresql.dialect()))


def test_the_region_cohort_reads_region_statuses_not_the_validated_selection() -> None:
    sql = _sql(
        repo.region_cohort(
            PROJECT,
            statuses=['detected', 'false_positive'],
            class_ids=(1, 3),
            excluded_detector_ids=(),
        )
    )
    assert 'region_status IN' in sql
    assert 'class_id IN' in sql
    assert 'class_validated' not in sql
    assert 'class_id IN' not in _sql(
        repo.region_cohort(PROJECT, statuses=['detected'], excluded_detector_ids=())
    )


def test_the_empty_sample_is_cut_by_the_seeded_hash_of_the_item_key() -> None:
    cohort = repo.region_cohort(PROJECT, statuses=['no_region_visible'], excluded_detector_ids=())
    sampled = _sql(
        repo._manifest_statement(cohort, excluded_detector_ids=(), sample_seed=7, limit=3000)
    )
    assert sampled.count('hashint8extended(') == 2  # the cut, and the order of the rows written
    assert 'LIMIT' in sampled
    plain = _sql(repo._manifest_statement(cohort, excluded_detector_ids=()))
    assert 'hashint8extended' not in plain
    assert plain.rstrip().endswith('ORDER BY c.item_key')


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(repo, 'MANIFEST_CHUNK', 2)


@pytest.mark.asyncio
async def test_the_cohort_is_the_three_conditions_in_the_bound_project() -> None:
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    sql = _sql(cohort)
    assert 's.class_validated AND NOT s.excluded AND s.review_dismissed_at IS NULL' in sql
    assert 's.project_id =' in sql


def _compiled(statement: Any) -> tuple[str, dict[str, Any]]:
    compiled = statement.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


@pytest.mark.asyncio
async def test_the_cohort_leaves_out_the_objects_of_the_switched_off_detectors() -> None:
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=(4, 9))  # type: ignore[arg-type]
    sql, params = _compiled(cohort)
    assert 's.detector_analyser_id IS NULL OR s.detector_analyser_id <> ALL(' in sql
    assert [4, 9] in params.values()


@pytest.mark.asyncio
async def test_an_in_training_set_filter_in_an_export_uses_the_exports_ids() -> None:
    f = ItemFilter(in_training_set=True)
    cohort = await repo.export_cohort(None, PROJECT, f, excluded_detector_ids=(4,))  # type: ignore[arg-type]
    sql, params = _compiled(cohort)
    assert sql.count('detector_analyser_id <> ALL(') == 2  # the export's own and the filter's
    assert list(params.values()).count([4]) == 2


def test_the_region_cohort_applies_the_choice_too() -> None:
    sql, params = _compiled(
        repo.region_cohort(PROJECT, statuses=['detected'], excluded_detector_ids=(7,))
    )
    assert 's.detector_analyser_id <> ALL(' in sql
    assert [7] in params.values()


def test_the_photos_accounting_ignores_the_objects_of_the_switched_off_detectors() -> None:
    cohort = repo.region_cohort(PROJECT, statuses=['detected'], excluded_detector_ids=(7,))
    sql, params = _compiled(repo._manifest_statement(cohort, excluded_detector_ids=(7,)))
    assert 'o.detector_analyser_id IS NULL OR o.detector_analyser_id <> ALL(' in sql
    assert list(params.values()).count([7]) == 2  # the cohort's and the photo_items subquery's


@pytest.mark.asyncio
async def test_the_filter_narrows_the_cohort() -> None:
    plain = _sql(await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=()))  # type: ignore[arg-type]
    narrowed = _sql(
        await repo.export_cohort(
            None,  # type: ignore[arg-type]
            PROJECT,
            ItemFilter(dataset_split='val'),
            excluded_detector_ids=(),
        )
    )
    assert narrowed != plain
    assert narrowed.startswith(plain.split(' WHERE ')[0])


def test_the_exportable_clause_follows_the_alias() -> None:
    assert exportable_clause('x') == (
        'x.class_validated AND NOT x.excluded AND x.review_dismissed_at IS NULL'
    )


@pytest.mark.asyncio
async def test_the_manifest_is_one_read_only_repeatable_read_transaction(tmp_path: Path) -> None:
    session = _Session([_row(1, 10), _row(2, 11), _row(3, 12)])
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    written = await repo.write_export_manifest(
        session,  # type: ignore[arg-type]
        cohort,
        tmp_path / 'm.jsonl',
        excluded_detector_ids=(),
    )
    assert written == 3
    assert session.calls == ['connection', 'stream', 'commit']
    assert session.options == {'isolation_level': 'REPEATABLE READ', 'postgresql_readonly': True}
    sql = _sql(session.statements[0])
    assert sql.rstrip().endswith('ORDER BY c.item_key')
    assert 'LATERAL' in sql


@pytest.mark.asyncio
async def test_the_manifest_holds_the_row_tuple_in_item_key_order(tmp_path: Path) -> None:
    session = _Session([_row(1, 10), _row(2, 11), _row(3, 12)])
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    path = tmp_path / 'm.jsonl'
    await repo.write_export_manifest(session, cohort, path, excluded_detector_ids=())  # type: ignore[arg-type]
    rows = list(repo.read_manifest_rows(path))
    assert [r['item_key'] for r in rows] == [1, 2, 3]
    assert set(rows[0]) == {
        'photo_key',
        'item_key',
        'image_id',
        'crop_id',
        'storage_key',
        'bbox',
        'class_id',
        'class_name',
        'holdout',
        'dataset_split',
        'source_stem',
        'stratum',
        'hard_negative',
        'photo_items',
    }
    assert rows[1]['holdout'] is True
    assert rows[0]['image_id'] == uuid.UUID(int=10).hex
    assert rows[0]['class_name'] == 'car'
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.asyncio
async def test_a_failed_read_leaves_no_file_and_no_open_transaction(tmp_path: Path) -> None:
    session = _Session([_row(i, i) for i in range(1, 6)], fail_after=2)
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    path = tmp_path / 'm.jsonl'
    with pytest.raises(RuntimeError, match='connection lost'):
        await repo.write_export_manifest(session, cohort, path, excluded_detector_ids=())  # type: ignore[arg-type]
    assert session.calls[-1] == 'rollback'
    assert not path.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_the_negative_frames_are_read_inside_the_manifest_snapshot(tmp_path: Path) -> None:
    session = _Session([_row(1, 10), _row(2, 11), _row(3, 12)])
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    path = tmp_path / 'm.jsonl'
    await repo.write_export_manifest(
        session,  # type: ignore[arg-type]
        cohort,
        path,
        negatives_project=PROJECT,
        excluded_detector_ids=(),
    )
    assert session.calls == ['connection', 'stream', 'execute', 'commit']
    frames = repo.read_negative_rows(path)
    assert frames == [{'photo_key': 7, 'image_id': uuid.UUID(int=7).hex}]


@pytest.mark.asyncio
async def test_a_failed_read_leaves_no_negatives_file(tmp_path: Path) -> None:
    session = _Session([_row(i, i) for i in range(1, 6)], fail_after=2)
    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match='connection lost'):
        await repo.write_export_manifest(
            session,  # type: ignore[arg-type]
            cohort,
            tmp_path / 'm.jsonl',
            excluded_detector_ids=(),
            negatives_project=PROJECT,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_a_count_over_the_cap_says_so() -> None:
    class _Counting:
        def __init__(self, n: int) -> None:
            self.n, self.sql = n, ''

        async def execute(self, statement: Any) -> Any:
            self.sql = _sql(statement)
            return SimpleNamespace(scalar_one=lambda: self.n)

    cohort = await repo.export_cohort(None, PROJECT, None, excluded_detector_ids=())  # type: ignore[arg-type]
    capped = _Counting(11)
    assert await repo.count_export_cohort(capped, cohort, 10) == (10, True)  # type: ignore[arg-type]
    assert 'LIMIT' in capped.sql
    assert await repo.count_export_cohort(_Counting(4), cohort, 10) == (4, False)  # type: ignore[arg-type]


def test_a_manifest_line_is_plain_json(tmp_path: Path) -> None:
    line = repo._line(_row(1, 10))
    assert json.loads(line)['crop_id'] == uuid.UUID(int=1001).hex
