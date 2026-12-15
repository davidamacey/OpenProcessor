"""What a library write keeps of the ``expressions`` branch and of the focus grid (plan 17 sections 3.4, 3.7 and 6): each
face's two scores in its own row, the counts of the photo's main faces in ``photo_face_traits``, the grid in
``photo_focus_grids``, and the ledger rows that tell "judged", "failed", "stage off" and "not asked" apart. Offline: the
engine's answer is built by hand and the writer's repositories are recorders."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.clients import frame_engine
from src.db.repos.analysers import LedgerEntry
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.focus_grid import cell_edges, grid_shape, quantise
from src.services.curation import ingest_library
from src.services.curation.ingest_library import (
    LibraryAnalysers,
    LibraryPhoto,
    library_answer,
    library_rows,
    store_library,
)
from src.services.engine_faces import face_result
from src.services.engine_inference import Engine
from tests._fake_args import fake_session, fake_space_row, fake_uuid


W, H = 1000, 800
# a main face, a main face (150 is more than half of 200), and a stranger of 80 pixels
BOXES = np.array([[100, 100, 300, 300], [500, 100, 650, 250], [800, 600, 880, 680]], np.float32)
SCORES = np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.9]], np.float32)
ANALYSERS = LibraryAnalysers(face=1, text=2, grouping=3, signals=5, expressions=4, focus=6)


def _faces(n: int = 3, *, embedded: list[bool] | None = None) -> dict[str, Any]:
    kept = [True] * n if embedded is None else embedded
    return {
        engine_out.FACE_BOXES: BOXES[:n],
        engine_out.FACE_SCORES: np.full(n, 0.9, np.float32),
        engine_out.FACE_LANDMARKS: np.zeros((n, 10), np.float32),
        engine_out.FACE_BLUR_SUMS: np.zeros((n, 3), np.int64),
        engine_out.FACE_OVERFLOW: np.array([0], np.int32),
        engine_out.FACE_EMBEDDINGS: np.ones((sum(kept), 512), np.float32),
        engine_out.FACE_EMBEDDED: np.array(kept, np.bool_),
    }


def _answer(
    *,
    n: int = 3,
    scores: np.ndarray | None = None,
    expressed: list[bool] | None = None,
    embedded: list[bool] | None = None,
    failed: str | None = None,
    expressions: bool = True,
    extra: dict[str, Any] | None = None,
    branches: tuple[str, ...] = (),
) -> frame_engine.EngineAnswer:
    outputs: dict[str, Any] = {
        engine_out.SIZE: np.array([W, H], np.int32),
        **_faces(n, embedded=embedded),
    }
    states: dict[str, Any] = {'faces': ('ok', ''), 'face_embed': ('ok', '')}
    if expressions:
        outputs[engine_out.FACE_EXPRESSIONS] = SCORES[:n] if scores is None else scores
        outputs[engine_out.FACE_EXPRESSED] = np.array(
            [True] * n if expressed is None else expressed, np.bool_
        )
        states['expressions'] = ('ok', '')
    states.update(dict.fromkeys(branches, ('ok', '')))
    if failed is not None:
        states[failed] = ('error', 'model_error')
    outputs.update(extra or {})
    return frame_engine.EngineAnswer(wire.STATUS_OK, 'gpu', states, outputs)


def _lib(answer: frame_engine.EngineAnswer, width: int, height: int, **kw: Any) -> Any:
    """``library_answer`` of an answer with no text branch."""
    return library_answer(answer, width, height, text_on=False, **kw)


def _photo(answer: Any, key: int = 7) -> LibraryPhoto:
    return LibraryPhoto(key, 'a' * 32, W, H, answer)


# -- the reader of the answer ---------------------------------------------------------------------


def test_the_face_result_reads_the_two_scores_of_each_face() -> None:
    got = face_result(Engine(_answer(), W, H), embedded=True, expressions=True)
    assert got['face_eyes_closed'] == pytest.approx([0.9, 0.1, 0.9])
    assert got['face_smile'] == pytest.approx([0.1, 0.9, 0.9])


def test_a_face_the_engine_did_not_judge_has_no_score_not_zero() -> None:
    nan = np.array([[0.9, 0.1], [np.nan, np.nan], [0.9, 0.9]], np.float32)
    answer = _answer(scores=nan, expressed=[True, False, True])
    got = face_result(Engine(answer, W, H), embedded=True, expressions=True)
    assert got['face_eyes_closed'] == pytest.approx([0.9, None, 0.9])
    assert got['face_smile'][1] is None


def test_the_scores_follow_the_faces_the_result_keeps() -> None:
    # the second face was not embedded: it is dropped with its row of every list, scores included
    answer = _answer(embedded=[True, False, True])
    got = face_result(Engine(answer, W, H), embedded=True, expressions=True)
    assert got['num_faces'] == 2
    assert got['face_eyes_closed'] == pytest.approx([0.9, 0.9])
    assert got['face_smile'] == pytest.approx([0.1, 0.9])


def test_a_result_without_the_flag_has_no_score_keys() -> None:
    got = face_result(Engine(_answer(), W, H), embedded=True)
    assert 'face_eyes_closed' not in got
    assert 'face_smile' not in got


def test_a_failed_expressions_branch_is_a_failure_not_an_empty_score() -> None:
    from src.utils.upstream_errors import UpstreamError

    with pytest.raises(UpstreamError):
        face_result(Engine(_answer(failed='expressions'), W, H), embedded=True, expressions=True)


# -- the outcome of the branch --------------------------------------------------------------------


def test_the_answer_says_done_when_the_plan_ran_the_branch() -> None:
    answer = _lib(_answer(), W, H, faces_on=True, expressions_on=True)
    assert answer.expressions == 'done'
    assert answer.faces is not None
    assert answer.faces['face_smile'][1] == pytest.approx(0.9)


def test_a_failed_branch_keeps_the_faces_and_says_why() -> None:
    answer = _lib(_answer(failed='expressions'), W, H, faces_on=True, expressions_on=True)
    assert (answer.expressions, answer.expressions_reason) == ('failed', 'model_error')
    assert answer.faces is not None
    assert 'face_eyes_closed' not in answer.faces
    assert answer.faces_status == 'done'


def test_a_stage_that_is_off_while_faces_are_on_says_skipped() -> None:
    answer = _lib(_answer(expressions=False), W, H, faces_on=True, expressions_on=False)
    assert answer.expressions == 'skipped'


@pytest.mark.parametrize(
    ('faces_on', 'expressions_on'), [(True, None), (False, True), (False, False), (False, None)]
)
def test_a_write_that_is_not_about_expressions_says_nothing_of_them(
    faces_on: bool, expressions_on: bool | None
) -> None:
    answer = _lib(
        _answer(expressions=False), W, H, faces_on=faces_on, expressions_on=expressions_on
    )
    assert answer.expressions == 'absent'


# -- the rows ----------------------------------------------------------------------------------------


def _rows(answer: Any, analysers: LibraryAnalysers = ANALYSERS) -> ingest_library.LibraryRows:
    return library_rows([_photo(answer)], analysers)


def _ledger(rows: ingest_library.LibraryRows, kind: str) -> list[LedgerEntry]:
    return [e for e in rows.ledger if e.kind == kind]


def test_a_judged_photo_writes_the_scores_in_the_face_rows_and_its_counts() -> None:
    rows = _rows(_lib(_answer(), W, H, faces_on=True, expressions_on=True))
    assert [r['eyes_closed'] for r in rows.faces] == pytest.approx([0.9, 0.1, 0.9])
    assert [r['smile'] for r in rows.faces] == pytest.approx([0.1, 0.9, 0.9])
    # the stranger of 80 pixels is under half of the largest face (200): two main faces, one closed, one smiling
    assert rows.traits == [
        {
            'photo_key': 7,
            'analyser_id': 4,
            'judged_faces': 2,
            'closed_faces': 1,
            'smiling_faces': 1,
        }
    ]
    assert _ledger(rows, 'face_expressions') == [LedgerEntry(7, 'face_expressions', 4, 'done')]


def test_a_photo_with_no_face_gets_a_row_of_zeros_so_no_face_differs_from_not_judged() -> None:
    answer = _answer(n=0, scores=np.zeros((0, 2), np.float32))
    rows = _rows(_lib(answer, W, H, faces_on=True, expressions_on=True))
    assert rows.faces == []
    assert [(t['judged_faces'], t['closed_faces'], t['smiling_faces']) for t in rows.traits] == [
        (0, 0, 0)
    ]


def test_a_face_not_judged_is_written_null_and_is_in_no_count() -> None:
    nan = np.array([[np.nan, np.nan], [0.1, 0.9], [np.nan, np.nan]], np.float32)
    answer = _answer(scores=nan, expressed=[False, True, False])
    rows = _rows(_lib(answer, W, H, faces_on=True, expressions_on=True))
    assert (rows.faces[0]['eyes_closed'], rows.faces[0]['smile']) == (None, None)
    # the largest face (200) was not judged: the main faces are the ones of at least 100, one of them judged
    assert (rows.traits[0]['judged_faces'], rows.traits[0]['smiling_faces']) == (1, 1)


@pytest.mark.parametrize('on', [False, None])
def test_a_stage_off_or_unasked_write_leaves_the_score_columns_out_of_the_rows(
    on: bool | None,
) -> None:
    rows = _rows(_lib(_answer(expressions=False), W, H, faces_on=True, expressions_on=on))
    assert rows.faces
    assert all('eyes_closed' not in r and 'smile' not in r for r in rows.faces)
    assert rows.traits == []


def test_a_stage_that_is_off_is_a_skipped_row_for_stage_off() -> None:
    rows = _rows(_lib(_answer(expressions=False), W, H, faces_on=True, expressions_on=False))
    assert _ledger(rows, 'face_expressions') == [
        LedgerEntry(7, 'face_expressions', 4, 'skipped', 'stage_off')
    ]


def test_a_failed_branch_is_a_failed_row_and_no_count() -> None:
    rows = _rows(_lib(_answer(failed='expressions'), W, H, faces_on=True, expressions_on=True))
    assert _ledger(rows, 'face_expressions') == [
        LedgerEntry(7, 'face_expressions', 4, 'failed', 'model_error')
    ]
    assert rows.traits == []
    assert all('eyes_closed' not in r for r in rows.faces)


def test_faces_off_writes_no_score_no_count_and_no_row() -> None:
    answer = _lib(_answer(expressions=False), W, H, faces_on=False, expressions_on=True)
    rows = _rows(answer, LibraryAnalysers(face=1, text=2, grouping=3, signals=None))
    assert rows.faces == []
    assert rows.traits == []
    assert _ledger(rows, 'face_expressions') == []


def test_a_photo_with_an_outcome_needs_the_groups_analyser() -> None:
    answer = _lib(_answer(), W, H, faces_on=True, expressions_on=True)
    with pytest.raises(ValueError, match='expressions'):
        _rows(answer, LibraryAnalysers(face=1, text=2, grouping=3, signals=None))


def test_the_reprocess_of_the_text_leaves_the_face_part_alone() -> None:
    answer = _lib(_answer(), W, H, faces_on=True, expressions_on=True)
    rows = library_rows([_photo(answer)], ANALYSERS, faces_part=False)
    assert rows.traits == []
    assert _ledger(rows, 'face_expressions') == []


# -- what the transaction writes --------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.writes: list[Any] = []

    async def upsert(self, _session: Any, _project: Any, writes: Any) -> int:
        self.writes += [w for w in writes if w.rows]
        return 0


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    rec = _Recorder()

    async def an_id(_session: Any, *_args: Any) -> int:
        return 9

    async def nothing(*_args: Any, **_kwargs: Any) -> Any:
        return {}

    async def keys_of(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
        return {i: n for n, i in enumerate(ids, 1)}

    monkeypatch.setattr(ingest_library, 'upsert_results', rec.upsert)
    for name in (
        'face_detector_analyser',
        'photo_text_analyser',
        'face_grouping_analyser',
        'signals_analyser',
        'face_expressions_analyser',
        'focus_grid_analyser',
    ):
        monkeypatch.setattr(ingest_library, name, an_id)
    monkeypatch.setattr(ingest_library, 'face_keys_by_id', keys_of)
    for name in (
        'replace_colours',
        'lock_faces',
        'store_face_states',
        'put_photo_text',
        'refresh_search_copy',
        'insert_vectors',
        'replace_vectors',
    ):
        monkeypatch.setattr(ingest_library, name, nothing)
    return rec


@pytest.mark.asyncio
async def test_a_judged_and_an_unjudged_photo_are_written_with_their_own_columns(
    recorder: _Recorder,
) -> None:
    judged = _photo(_lib(_answer(), W, H, faces_on=True, expressions_on=True), key=1)
    stage_off = _photo(
        _lib(_answer(expressions=False), W, H, faces_on=True, expressions_on=False), key=2
    )
    stage_off = LibraryPhoto(2, 'b' * 32, W, H, stage_off.answer)
    await store_library(
        fake_session(object()),
        fake_uuid(object()),
        1,
        fake_space_row(object()),
        [judged, stage_off],
    )
    faces = [w for w in recorder.writes if w.table == 'faces']
    shapes = sorted(tuple(sorted(w.rows[0])) for w in faces)
    assert len(faces) == 2
    assert any('eyes_closed' in s for s in shapes)
    assert any('eyes_closed' not in s for s in shapes)
    # every row of one write shares its columns, as the upsert requires
    for write in faces:
        assert len({tuple(r) for r in write.rows}) == 1
    traits = [w for w in recorder.writes if w.table == 'photo_face_traits']
    assert [r['photo_key'] for w in traits for r in w.rows] == [1]


@pytest.mark.asyncio
async def test_a_write_with_the_stage_off_never_names_the_score_columns(
    recorder: _Recorder,
) -> None:
    """A refresh whose choice leaves the stage out keeps the scores a face has: the update names no score column."""
    stage_off = _photo(_lib(_answer(expressions=False), W, H, faces_on=True, expressions_on=False))
    await store_library(
        fake_session(object()),
        fake_uuid(object()),
        1,
        fake_space_row(object()),
        [stage_off],
        replacing=True,
    )
    [faces] = [w for w in recorder.writes if w.table == 'faces']
    assert all('eyes_closed' not in r and 'smile' not in r for r in faces.rows)
    assert not [w for w in recorder.writes if w.table == 'photo_face_traits']


# -- the focus grid ---------------------------------------------------------------------------------


def _grid(variance_of_first: float | None = None) -> np.ndarray:
    rows, cols = grid_shape(W, H)
    xs, ys = cell_edges(cols, W), cell_edges(rows, H)
    cells = [
        [(xs[c + 1] - xs[c]) * (ys[r + 1] - ys[r]), 0, 0] for r in range(rows) for c in range(cols)
    ]
    grid = np.array(cells, np.int64).reshape(rows, cols, 3)
    if variance_of_first is not None:
        grid[0, 0, 2] = int(grid[0, 0, 0] * variance_of_first)
    return grid


_SUMS = np.array([[W * H, 0, W * H * 25, 0, 0]], np.int64)


def _signals_answer(grid: np.ndarray | None, **kw: Any) -> frame_engine.EngineAnswer:
    extra: dict[str, Any] = {engine_out.QUALITY_SUMS: _SUMS}
    if grid is not None:
        extra[engine_out.SHARPNESS_GRID] = grid
    return _answer(expressions=False, extra=extra, branches=('signals',), **kw)


def test_the_grid_of_the_signals_answer_is_stored_as_bytes() -> None:
    answer = _lib(_signals_answer(_grid(400.0)), W, H, faces_on=True)
    assert answer.focus is not None
    assert (answer.focus.cols, answer.focus.rows) == (32, 26)
    assert answer.focus.cells[0] == quantise(400.0)
    rows = _rows(answer)
    assert rows.focus == [
        {'photo_key': 7, 'analyser_id': 6, 'cols': 32, 'rows': 26, 'grid': answer.focus.cells}
    ]
    assert _ledger(rows, 'focus_grid') == [LedgerEntry(7, 'focus_grid', 6, 'done')]
    assert rows.signals[0]['photo_key'] == 7  # the photo's own signals row is written as before


def test_a_grid_that_is_not_the_photos_is_refused_and_never_stored() -> None:
    answer = _lib(_signals_answer(np.zeros((3, 3, 3), np.int64)), W, H, faces_on=True)
    assert answer.focus is None
    assert answer.focus_failed == 'grid_refused'
    rows = _rows(answer)
    assert rows.focus == []
    assert _ledger(rows, 'focus_grid') == [
        LedgerEntry(7, 'focus_grid', 6, 'failed', 'grid_refused')
    ]


def test_a_failed_signals_branch_has_no_grid_and_a_failed_row() -> None:
    answer = _lib(_signals_answer(None, failed='signals'), W, H, faces_on=True)
    assert answer.focus is None
    assert answer.focus_failed == 'model_error'
    assert _ledger(_rows(answer), 'focus_grid')[0].state == 'failed'


def test_a_stage_off_signals_is_a_skipped_grid_row() -> None:
    answer = _lib(_answer(expressions=False), W, H, faces_on=True, signals_on=False)
    assert _ledger(_rows(answer), 'focus_grid') == [
        LedgerEntry(7, 'focus_grid', 6, 'skipped', 'stage_off')
    ]


def test_an_answer_that_is_not_about_signals_has_no_grid_row() -> None:
    answer = _lib(_answer(expressions=False), W, H, faces_on=True)
    rows = _rows(answer)
    assert rows.focus == []
    assert _ledger(rows, 'focus_grid') == []


@pytest.mark.asyncio
async def test_the_focus_scope_writes_only_the_grid_and_leaves_the_signals_row_alone(
    recorder: _Recorder,
) -> None:
    photo = _photo(_lib(_signals_answer(_grid(400.0)), W, H, faces_on=False))
    ledger = await ingest_library.store_focus(
        fake_session(object()), fake_uuid(object()), [photo], 6
    )
    assert [w.table for w in recorder.writes] == ['photo_focus_grids']
    assert ledger == [LedgerEntry(7, 'focus_grid', 6, 'done')]


# -- landmarks are never stored or logged (plan 17 section 3.7, item 7) -------------------------------


def test_the_engine_answers_two_scores_per_face_and_no_landmark() -> None:
    assert engine_out.BRANCH_OUTPUTS['expressions'] == (
        engine_out.FACE_EXPRESSIONS,
        engine_out.FACE_EXPRESSED,
    )
    assert engine_out.FACE_EXPRESSION_COLUMNS == ('eyes_closed', 'smile')


def test_a_face_row_holds_the_scores_and_the_detectors_five_points_and_nothing_of_the_mesh() -> (
    None
):
    row = _rows(_lib(_answer(), W, H, faces_on=True, expressions_on=True)).faces[0]
    assert set(row) - {'eyes_closed', 'smile'} == {
        'face_id', 'photo_key', 'analyser_id', 'bbox', 'landmarks', 'det_score', 'quality',
        'sharpness', 'yaw_deg', 'side_px', 'person_item_key',
    }  # fmt: skip
    assert len(row['landmarks']) == 10


def test_the_columns_of_the_stored_tables_name_no_mesh_or_blendshape() -> None:
    from src.db.models.gallery import PhotoFaceTrait
    from src.db.models.items import Face

    columns = {c.name for t in (Face, PhotoFaceTrait) for c in t.__table__.columns}
    assert not [c for c in columns if 'mesh' in c or 'blendshape' in c or 'landmark_478' in c]
