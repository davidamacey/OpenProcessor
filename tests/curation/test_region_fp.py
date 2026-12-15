"""The region false-positive matcher on the record: sub-typing, the candidate pool, the machine
verdicts of the auto pull and their chunked write.

The reads are the box stream (``tests/db/test_box_vector_stream.py`` and
``tests/db/test_region_fp_pool.py`` run the statements); here the stream is a list of blocks and the
record's writes are recorded, so what is asserted is what the matcher decides and what it hands to
``apply``.
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import numpy as np
import pytest

from src.db.repos.region_fp_rows import ItemBoxRow, NoBoxSpaceError
from src.db.repos.vector_stream import BoxVectorBlock
from src.services.clustering import region_fp as rfp
from src.services.clustering.run import RunRefusedError


A = (1.0, 0.0, 0.0)
B = (0.0, 1.0, 0.0)
FP_ANALYSER_ID = 77
DETECTOR_ANALYSER_ID = 5


def _vec(*xyz: float) -> np.ndarray:
    v = np.asarray(xyz, dtype=np.float32)
    return v / np.linalg.norm(v)


def _block(rows: list[tuple[int, int, str, tuple[float, float, float]]]) -> BoxVectorBlock:
    return BoxVectorBlock(
        keys=[r[0] for r in rows],
        crop_ids=[uuid.UUID(int=r[1]) for r in rows],
        box_ids=[r[2] for r in rows],
        matrix=np.stack([_vec(*r[3]) for r in rows]) if rows else np.zeros((0, 3), np.float32),
    )


@pytest.fixture
def fp_store_dir(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path))
    return tmp_path


def _save_centroid(vector: tuple[float, float, float]) -> None:
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    FalsePositiveCentroidStore().save(
        _vec(*vector)[None, :],
        {'trained_at': 't', 'k': 1, 'n_boxes': 1, 'subids': ['a'], 'dim': 3},
    )


class _Stream:
    """``box_vector_blocks`` over fixed blocks per states; every call is recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.blocks: dict[tuple[str, ...], list[BoxVectorBlock]] = {}
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self.missing_space = False
        monkeypatch.setattr(rfp, 'box_vector_blocks', self._read)

    async def _read(self, _session: Any, _project: Any, *, states: Any, candidates: bool = False):
        if self.missing_space:
            raise NoBoxSpaceError('the project has no primary box embedding space')
        self.calls.append((tuple(states), candidates))
        for block in self.blocks.get(tuple(states), []):
            yield block


@pytest.fixture
def stream(monkeypatch: pytest.MonkeyPatch) -> _Stream:
    return _Stream(monkeypatch)


def test_sub_type_labels_run_a_to_z_then_aa() -> None:
    assert [rfp.subtype_label(i) for i in (0, 1, 25, 26, 27, 52)] == [
        'a',
        'b',
        'z',
        'aa',
        'ab',
        'ba',
    ]
    with pytest.raises(ValueError, match='>= 0'):
        rfp.subtype_label(-1)


def test_the_pool_names_a_person_by_the_marker_the_fold_writes() -> None:
    from src.config.region_rejection import REJECT_REASON_HUMAN
    from src.db.repos.region_fp_rows import CANDIDATE_PARAMS, CANDIDATE_WHERE
    from src.domain.fold_state import FoldSettings

    assert (
        CANDIDATE_PARAMS['fp_human']
        == FoldSettings(primary_detector_name='x', precedence=()).human_detector_name
    )
    assert CANDIDATE_PARAMS['fp_human_reason'] == REJECT_REASON_HUMAN
    for name in CANDIDATE_PARAMS:
        assert f':{name}' in CANDIDATE_WHERE


# ---------------------------------------------------------------------------
# the centroids
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fp_centroids_are_sub_typed_from_the_false_positive_boxes_only(
    fp_store_dir: Any, stream: _Stream
) -> None:
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    stream.blocks[('false_positive',)] = [_block([(1, 1, 'b1', B), (2, 2, 'b1', B)])]
    stream.blocks[('accepted',)] = [_block([(3, 3, 'b1', A)])]

    result = await rfp.build_region_fp_centroids(object(), uuid.UUID(int=1))  # type: ignore[arg-type]

    assert stream.calls == [(('false_positive',), False)]
    assert result['status'] == 'success'
    assert (result['n_boxes'], result['k']) == (2, 1)
    store = FalsePositiveCentroidStore()
    assert store.load()
    assert np.asarray(store._index.reconstruct(0)) == pytest.approx(_vec(*B), abs=1e-5)
    assert store.metadata['subids'] == ['a']
    assert store.metadata['n_boxes'] == 2


@pytest.mark.asyncio
async def test_fp_centroids_without_fp_boxes_is_a_noop(fp_store_dir: Any, stream: _Stream) -> None:
    result = await rfp.build_region_fp_centroids(object(), uuid.UUID(int=1))  # type: ignore[arg-type]

    assert result == {'status': 'skipped', 'reason': 'no_fp_embeddings', 'n_boxes': 0}


@pytest.mark.asyncio
async def test_a_project_without_a_box_space_refuses_the_build(
    fp_store_dir: Any, stream: _Stream
) -> None:
    stream.missing_space = True

    with pytest.raises(RunRefusedError, match='no primary box embedding space'):
        await rfp.build_region_fp_centroids(object(), uuid.UUID(int=1))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# the candidate pool and the matches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_matches_are_the_candidates_within_the_threshold_nearest_first(
    fp_store_dir: Any, stream: _Stream
) -> None:
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    _save_centroid(B)
    store = FalsePositiveCentroidStore()
    assert store.load()
    stream.blocks[('accepted',)] = [
        _block([(1, 1, 'b1', A), (2, 2, 'b1', (0.0, 1.0, 0.1))]),
        _block([(3, 3, 'b2', B)]),
    ]

    found = await rfp.match_candidates(object(), uuid.UUID(int=1), store, 0.2)  # type: ignore[arg-type]

    assert stream.calls == [(('accepted',), True)]  # the candidate pool, not every accepted box
    assert found.scanned == 3
    assert [(m.box_key, m.box_id, m.subid_index) for m in found.hits] == [
        (3, 'b2', 0),
        (2, 'b1', 0),
    ]
    assert found.hits[0].distance == pytest.approx(0.0, abs=1e-5)
    assert found.hits[0].distance < found.hits[1].distance <= 0.2
    assert found.hits[0].crop_id == uuid.UUID(int=3)


# ---------------------------------------------------------------------------
# the machine verdict a match becomes
# ---------------------------------------------------------------------------


def _row(
    item: int,
    box_key: int,
    box_id: str,
    state: str = 'accepted',
    *,
    seq: int | None = 1,
    imported: bool = False,
    result: int | None = DETECTOR_ANALYSER_ID,
) -> ItemBoxRow:
    return ItemBoxRow(item, box_key, box_id, state, (0.1, 0.1, 0.4, 0.4), seq, imported, result)


def _tables(plan: rfp.VerdictPlan) -> dict[str, list[Any]]:
    return {w.table: list(w.rows) for w in plan.writes}


def test_a_matched_box_becomes_a_machine_false_positive_row_and_its_item_is_derived_again() -> None:
    rows = [_row(1, 10, 'b1'), _row(2, 20, 'b1'), _row(2, 21, 'b2'), _row(3, 30, 'b1')]

    plan = rfp.plan_verdicts(rows, {10, 21}, FP_ANALYSER_ID)

    tables = _tables(plan)
    assert plan.item_keys == [1, 2]
    assert plan.n_boxes == 2
    assert tables['region_boxes'] == [
        {
            'item_key': 1, 'box_id': 'b1', 'analyser_id': FP_ANALYSER_ID, 'region_seq': 1,
            'bbox': [0.1, 0.1, 0.4, 0.4], 'state': 'false_positive',
        },
        {
            'item_key': 2, 'box_id': 'b2', 'analyser_id': FP_ANALYSER_ID, 'region_seq': 1,
            'bbox': [0.1, 0.1, 0.4, 0.4], 'state': 'false_positive',
        },
    ]  # fmt: skip
    # item 1 has no other box: false_positive; item 2 keeps its accepted sibling: detected
    assert tables['item_region_results'] == [
        {
            'item_key': 1, 'analyser_id': DETECTOR_ANALYSER_ID, 'status': 'false_positive',
            'verified': False,
        },
        {
            'item_key': 2, 'analyser_id': DETECTOR_ANALYSER_ID, 'status': 'detected',
            'verified': True,
        },
    ]  # fmt: skip


def test_the_items_region_result_keeps_its_own_analyser() -> None:
    plan = rfp.plan_verdicts([_row(1, 10, 'b1', result=DETECTOR_ANALYSER_ID)], {10}, FP_ANALYSER_ID)

    (result,) = _tables(plan)['item_region_results']
    assert result['analyser_id'] == DETECTOR_ANALYSER_ID != FP_ANALYSER_ID


@pytest.mark.parametrize(
    'row',
    [
        _row(1, 10, 'b1', 'rejected'),
        _row(1, 10, 'b1', 'false_positive'),
        _row(1, 10, 'b1', imported=True),
        _row(1, 10, 'b1', seq=None),
    ],
    ids=['rejected since', 'already false positive', 'an import box', 'no machine row'],
)
def test_a_box_the_fold_no_longer_holds_as_an_accepted_machine_box_is_not_written(
    row: ItemBoxRow,
) -> None:
    plan = rfp.plan_verdicts([row], {10}, FP_ANALYSER_ID)

    assert plan == rfp.VerdictPlan([], [], 0)


def test_an_item_without_a_region_result_gets_the_box_verdict_only() -> None:
    plan = rfp.plan_verdicts([_row(1, 10, 'b1', result=None)], {10}, FP_ANALYSER_ID)

    assert list(_tables(plan)) == ['region_boxes']


# ---------------------------------------------------------------------------
# the pull: what reaches ``apply``
# ---------------------------------------------------------------------------


class _Record:
    """The record's functions the pull calls, replaced by recorders."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, rows: list[ItemBoxRow]) -> None:
        self.rows = rows
        self.locked: list[list[int]] = []
        self.applied: list[dict[str, Any]] = []
        self.sessions = 0

        async def item_keys_of_boxes(_s: Any, keys: Any) -> list[int]:
            return sorted({r.item_key for r in self.rows if r.box_key in set(keys)})

        async def lock_items(_s: Any, keys: Any) -> list[int]:
            self.locked.append(list(keys))
            return list(keys)

        async def item_box_rows(_s: Any, keys: Any) -> list[ItemBoxRow]:
            return [r for r in self.rows if r.item_key in set(keys)]

        async def analyser(_s: Any, **_kw: Any) -> int:
            return FP_ANALYSER_ID

        async def context(_s: Any, _p: Any) -> str:
            return 'context'

        async def apply(_s: Any, project: Any, **kw: Any) -> None:
            self.applied.append({'project': project, **kw})

        monkeypatch.setattr(rfp, 'item_keys_of_boxes', item_keys_of_boxes)
        monkeypatch.setattr(rfp, 'lock_items', lock_items)
        monkeypatch.setattr(rfp, 'item_box_rows', item_box_rows)
        monkeypatch.setattr(rfp, 'get_or_create_analyser', analyser)
        monkeypatch.setattr(rfp, 'fold_context', context)
        monkeypatch.setattr(rfp, 'apply', apply)

    @contextlib.asynccontextmanager
    async def open_session(self):
        self.sessions += 1
        yield object()


PROJECT = uuid.UUID(int=9)


@pytest.mark.asyncio
async def test_the_pull_writes_machine_rows_through_apply_and_counts_what_it_wrote(
    fp_store_dir: Any, stream: _Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_centroid(B)
    stream.blocks[('accepted',)] = [_block([(10, 1, 'b1', B), (11, 2, 'b1', A), (20, 3, 'b1', B)])]
    record = _Record(
        monkeypatch, [_row(1, 10, 'b1'), _row(2, 11, 'b1'), _row(3, 20, 'b1', 'rejected')]
    )

    result = await rfp.auto_assign_fp_from_centroids(record.open_session, PROJECT, threshold=0.2)

    # key 20 matched but the fold holds it as rejected under the item lock: not written
    assert result == {
        'status': 'success',
        'n_boxes_scanned': 3,
        'n_boxes_moved': 1,
        'threshold': 0.2,
    }
    (applied,) = record.applied
    assert applied['project'] == PROJECT
    assert applied['item_keys'] == [1]
    assert [
        (w.table, w.rows[0]['state']) for w in applied['results'] if w.table == 'region_boxes'
    ] == [('region_boxes', 'false_positive')]


@pytest.mark.asyncio
async def test_the_pull_writes_in_chunks_of_items(
    fp_store_dir: Any, stream: _Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rfp, 'WRITE_ITEMS', 2)
    _save_centroid(B)
    stream.blocks[('accepted',)] = [_block([(10 + i, i, 'b1', B) for i in range(5)])]
    record = _Record(monkeypatch, [_row(i, 10 + i, 'b1') for i in range(5)])

    result = await rfp.auto_assign_fp_from_centroids(record.open_session, PROJECT, threshold=0.2)

    assert result['n_boxes_moved'] == 5
    assert record.locked == [[0, 1], [2, 3], [4]]
    assert [a['item_keys'] for a in record.applied] == [[0, 1], [2, 3], [4]]
    assert record.sessions == 1 + 3  # one read, one transaction per chunk


@pytest.mark.asyncio
async def test_the_pull_without_centroids_reads_and_writes_nothing(
    fp_store_dir: Any, stream: _Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _Record(monkeypatch, [_row(1, 10, 'b1')])

    result = await rfp.auto_assign_fp_from_centroids(record.open_session, PROJECT)

    assert result['status'] == 'skipped'
    assert (stream.calls, record.applied, record.sessions) == ([], [], 0)


@pytest.mark.asyncio
async def test_a_pull_with_no_match_writes_nothing(
    fp_store_dir: Any, stream: _Stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_centroid(B)
    stream.blocks[('accepted',)] = [_block([(10, 1, 'b1', A)])]
    record = _Record(monkeypatch, [_row(1, 10, 'b1')])

    result = await rfp.auto_assign_fp_from_centroids(record.open_session, PROJECT, threshold=0.2)

    assert (result['n_boxes_scanned'], result['n_boxes_moved']) == (1, 0)
    assert record.applied == []
