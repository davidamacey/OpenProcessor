"""Ingest of a library photo stores the engine's sharpness and exposure (``photo_signals``) and each
face's sharpness (``faces.sharpness``) in the photo's transaction.

The reduction of the engine's sums is held to run R5's own functions
(``scripts/research/photo_quality/signals.py``) on the same pictures.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scripts.research.photo_quality import signals as r5
from src.clients import frame_engine
from src.db.repos import analysers
from src.domain import (
    colours as colour_domain,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
)
from src.domain.frame_engine_wire import PROTOCOL_VERSION
from src.domain.quality_signals import (
    EXPOSURE_HIGH,
    EXPOSURE_LOW,
    LONG_EDGE,
    face_sharpness,
    fitted_size,
    photo_quality,
    sharpness_from_sums,
)
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest_index import commit_group
from src.services.curation.ingest_library import LIBRARY_BRANCHES, library_answer
from src.services.engine_faces import face_result
from src.services.engine_inference import Engine
from tests._fake_args import fake_session
from tests.library.conftest import library_record
from tests.library.test_library_ingest import (  # fixtures and builders of the library ingest tests
    H,
    LibraryWrites,
    W,
    _answer,
    _library_answer,
    _photo,
    _service,
    bound_library,
    writes,
)
from tests.storage._fakes import FakeResult, FakeSession


__all__ = [
    'bound_library',
    'library_record',
    'writes',
]  # pytest finds a fixture by the name in this module


def _refl(i: int, n: int) -> int:
    """The neighbour a mirrored border reads, without repeating the edge; itself on one pixel."""
    if n == 1:
        return 0
    return -i if i < 0 else (2 * n - 2 - i if i >= n else i)


def _sums(grey: np.ndarray) -> list[int]:
    """The five integers the engine answers for a grey picture (the device's mirror)."""
    h, w = grey.shape
    lap = np.array(
        [
            [
                int(grey[y, _refl(x - 1, w)])
                + int(grey[y, _refl(x + 1, w)])
                + int(grey[_refl(y - 1, h), x])
                + int(grey[_refl(y + 1, h), x])
                - 4 * int(grey[y, x])
                for x in range(w)
            ]
            for y in range(h)
        ],
        np.int64,
    )
    return [
        int(lap.size),
        int(lap.sum()),
        int((lap * lap).sum()),
        int((grey <= EXPOSURE_LOW).sum()),
        int((grey >= EXPOSURE_HIGH).sum()),
    ]


def _picture(w: int, h: int, seed: int, *, dark: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    rgb[rng.random((h, w)) < dark] = 0
    return r5.grey_bt601(rgb)


@pytest.mark.parametrize(
    ('w', 'h', 'dark'), [(3, 3, 0.0), (5, 7, 0.0), (64, 48, 0.0), (40, 30, 0.4), (9, 2, 0.0)]
)
def test_the_reduction_is_run_r5s_number_on_the_same_sums(w: int, h: int, dark: float) -> None:
    grey = _picture(w, h, seed=w * 31 + h, dark=dark)
    got = photo_quality(_sums(grey), w, h)
    assert got.sharpness == r5.laplacian_variance(grey)
    low, high = r5.exposure_shares(grey)
    assert got.exposure == max(low, high)
    assert (got.exposure > r5.EXPOSURE_SHARE) == r5.exposure_bad(low, high)


def test_a_one_pixel_side_gives_zero_sharpness_as_r5_does() -> None:
    grey = _picture(9, 1, seed=3)
    sums = _sums(grey)
    n, total, squares = sums[:3]
    assert (n * squares - total * total) / (n * n) > 0  # the device mirror alone would say sharp
    assert r5.laplacian_variance(grey) == 0.0
    assert photo_quality(sums, 9, 1).sharpness == 0.0
    assert photo_quality(_sums(_picture(1, 9, seed=4)), 1, 9).sharpness == 0.0


def test_the_fitted_picture_decides_the_side_not_the_frame() -> None:
    sums = [1024, 10, 400, 0, 0]
    assert fitted_size(5000, 1, LONG_EDGE) == (1024, 1)
    assert photo_quality(sums, 5000, 1).sharpness == 0.0
    assert photo_quality([6291456, 0, 6291456 * 25, 0, 0], 4000, 3000).sharpness == 25.0


@pytest.mark.parametrize(
    ('w', 'h'),
    [(100, 50), (64, 64), (65, 64), (4000, 3000), (3000, 4000), (5000, 7), (7, 5000), (333, 1000)],
)
def test_the_fitted_size_is_pils_thumbnail_size(w: int, h: int) -> None:
    side = 64
    image = Image.new('L', (w, h))
    image.thumbnail((side, side))
    assert fitted_size(w, h, side) == image.size


def test_a_picture_without_pixels_is_refused() -> None:
    with pytest.raises(ValueError, match='pixels'):
        photo_quality([0, 0, 0, 0, 0], 100, 100)


def test_the_sharpness_formula_is_the_exact_integer_variance() -> None:
    assert sharpness_from_sums(10, 0, 250, 5, 2) == 25.0
    assert sharpness_from_sums(10, 0, 250, 1, 10) == 0.0
    assert sharpness_from_sums(0, 0, 0, 5, 2) == 0.0


def test_a_face_box_under_two_pixels_on_a_side_has_zero_sharpness() -> None:
    rows = np.array([[100, 0, 2500], [40, 5, 400], [0, 0, 0], [30, 0, 900]], np.int64)
    boxes = np.array(
        [[10, 10, 20, 20], [10, 10, 11, 50], [900, 900, 950, 950], [0, 0, 6, 5]], np.float32
    )
    got = face_sharpness(rows, boxes, 800, 600)
    assert got[0] == 25.0  # (100 * 2500 - 0) / 100^2
    assert got[1] == 0.0  # one pixel wide
    assert got[2] == 0.0  # outside the frame: the engine sums nothing
    assert got[3] == 30 * 900 / 900  # the clamped box is 6 x 5


def test_the_clamp_of_a_face_box_rounds_half_to_even_as_the_engine_does() -> None:
    rows = np.array([[10, 0, 100]], np.int64)
    # 10.5 -> 10 and 11.5 -> 12: two pixels wide; rounding halves up would give one
    wide = face_sharpness(rows, np.array([[10.5, 10, 11.5, 20]], np.float32), 100, 100)
    assert wide[0] > 0.0
    # 12.5 -> 12 and 13.5 -> 14: two pixels wide again
    assert face_sharpness(rows, np.array([[12.5, 10, 13.5, 20]], np.float32), 100, 100)[0] > 0.0
    # 11.5 -> 12 and 12.5 -> 12: nothing inside
    assert face_sharpness(rows, np.array([[11.5, 10, 12.5, 20]], np.float32), 100, 100) == [0.0]


# -- the answer ---------------------------------------------------------------------------------

BLUR = np.array([[3000, 0, 3000 * 49], [0, 0, 0], [400, 0, 400 * 9]], np.int64)


def _faces_engine(embedded: list[bool]) -> Engine:
    n = len(embedded)
    boxes = np.array([[400, 300, 800, 700], [2000, 1000, 2001, 1400], [10, 10, 60, 60]], np.float32)
    outputs: dict[str, Any] = {
        engine_out.FACE_BOXES: boxes[:n],
        engine_out.FACE_SCORES: np.full(n, 0.9, np.float32),
        engine_out.FACE_LANDMARKS: np.zeros((n, 10), np.float32),
        engine_out.FACE_BLUR_SUMS: BLUR[:n],
        engine_out.FACE_OVERFLOW: np.array([0], np.int32),
        engine_out.FACE_EMBEDDINGS: np.ones((sum(embedded), 512), np.float32),
        engine_out.FACE_EMBEDDED: np.array(embedded, np.bool_),
    }
    branches: dict[str, tuple[wire.BranchState, str]] = {
        'faces': ('ok', ''),
        'face_embed': ('ok', ''),
    }
    return Engine(frame_engine.EngineAnswer(wire.STATUS_OK, 'gpu', branches, outputs), W, H)


def test_the_face_result_gives_each_kept_face_its_sharpness() -> None:
    result = face_result(_faces_engine([True, True, True]), embedded=True)
    assert result['face_sharpness'] == [49.0, 0.0, 9.0]  # the empty row (the 1 px box) reads 0.0


def test_a_face_the_engine_did_not_embed_is_dropped_with_its_sharpness() -> None:
    result = face_result(_faces_engine([True, False, True]), embedded=True)
    assert result['num_faces'] == 2
    assert result['face_sharpness'] == [49.0, 9.0]


def _plan(**kw: Any) -> wire.EnginePlan:
    return ingest_gpu_decode.ingest_engine_plan(_service(), library=True, **kw)


def test_the_library_plan_asks_for_the_signals_branch_and_tolerates_its_failure() -> None:
    assert _plan().runs('signals')
    assert 'signals' in LIBRARY_BRANCHES


def test_a_workspace_plan_does_not_ask_for_the_signals_branch() -> None:
    assert not ingest_gpu_decode.ingest_engine_plan(_service(), library=False).runs('signals')


def test_the_answer_holds_the_values_of_the_quality_sums() -> None:
    answer = library_answer(_answer(_plan()), W, H, faces_on=True)
    assert answer.signals is not None
    assert (answer.signals.sharpness, answer.signals.exposure) == (25.0, 0.375)


def test_the_answer_holds_the_colours_of_the_colour_counts() -> None:
    answer = library_answer(_answer(_plan()), W, H, faces_on=True)
    assert answer.signals is not None
    assert answer.signals.colours is not None
    # blue is 55 in 100 pixels of the picture and 70 of its centre box, red 30 and 20: the rest is
    # under the bar (black 0.075 of 0.35, pink 0.05 of 0.08)
    assert [hit.index for hit in answer.signals.colours] == [
        colour_domain.index_of('blue'),
        colour_domain.index_of('red'),
    ]
    assert [hit.strength for hit in answer.signals.colours] == pytest.approx(
        [0.625, 0.25], rel=1e-5
    )


def test_an_answer_without_colour_counts_has_the_sums_and_no_colours() -> None:
    plan = _plan()
    full = _answer(plan)
    outputs = {k: v for k, v in full.outputs.items() if k != engine_out.COLOUR_COUNTS}
    answer = library_answer(
        frame_engine.EngineAnswer(full.status, full.decode_route, full.branches, outputs),
        W,
        H,
        faces_on=True,
    )
    assert answer.signals is not None
    assert answer.signals.colours is None


def test_a_plan_without_the_branch_has_no_signals() -> None:
    plan = dataclasses.replace(
        _plan(), branches=tuple(b for b in _plan().branches if b != 'signals')
    )
    assert library_answer(_answer(plan), W, H, faces_on=True).signals is None


def test_a_failed_signals_branch_keeps_the_faces_and_the_text() -> None:
    answer = library_answer(_answer(_plan(), failed='signals'), W, H, faces_on=True)
    assert answer.signals is None
    assert answer.faces_status == 'done'
    assert answer.text is not None


# -- the analyser -------------------------------------------------------------------------------


def test_the_signals_analyser_is_the_engine_protocol_with_r5s_constants() -> None:
    analysers._ANALYSER_IDS.clear()
    session = FakeSession(FakeResult(), FakeResult([9]))  # the select misses, the insert returns 9
    assert asyncio.run(analysers.signals_analyser(fake_session(session)))
    values = session.calls[1][0].compile().params
    assert (values['kind'], values['name']) == ('signals', 'frame_engine_signals')
    assert values['version'] == str(PROTOCOL_VERSION)
    assert values['config_sha256'] == analysers.config_sha256(
        {'long_edge': 1024, 'grey_low': 5, 'grey_high': 250, 'colours': colour_domain.identity()}
    )
    assert (LONG_EDGE, EXPOSURE_LOW, EXPOSURE_HIGH) == (
        r5.LONG_EDGE,
        r5.EXPOSURE_LOW,
        r5.EXPOSURE_HIGH,
    )


# -- the commit ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_library_photo_stores_its_signals_and_face_sharpness_in_its_transaction(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    photo = _photo('sig', _library_answer())
    await commit_group(_service(), [photo])
    key = record_rows.photo_keys[photo.ctx.image_id]
    analyser = record_rows.analysers[('signals', 'frame_engine_signals', str(PROTOCOL_VERSION))]
    assert writes.signals == [
        {
            'photo_key': key,
            'analyser_id': analyser,
            'sharpness': 25.0,
            'exposure': 0.375,
            'colours_read': True,
        }
    ]
    assert list(writes.colours) == [key]
    assert [i for i, _ in writes.colours[key]] == [
        colour_domain.index_of('blue'),
        colour_domain.index_of('red'),
    ]
    assert [s for _, s in writes.colours[key]] == pytest.approx([0.625, 0.25], rel=1e-5)
    assert [f['sharpness'] for f in writes.faces] == [0.0, 0.0]  # the fake engine's empty sums
    names = [name for name, _ in record_rows.calls]
    # the pending face rows go in right after the insert (the M7 ruling); the signals row is stored
    # before the group's own ledger, the last record_ledger call
    group_ledger_at = len(names) - 1 - names[::-1].index('record_ledger')
    assert names.index('insert_photos') < names.index('upsert_signals') < group_ledger_at
    assert names.index('upsert_signals') < names.index('replace_colours') < group_ledger_at


@pytest.mark.asyncio
async def test_a_plan_without_the_branch_stores_no_signals_row(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    plan = dataclasses.replace(
        _plan(), branches=tuple(b for b in _plan().branches if b != 'signals')
    )
    answer = library_answer(_answer(plan), W, H, faces_on=True)
    await commit_group(_service(), [_photo('nosig', answer)])
    assert writes.signals == []
    assert not [k for k in record_rows.analysers if k[0] == 'signals']
    assert len(writes.faces) == 2


@pytest.mark.asyncio
async def test_a_failed_signals_branch_stores_the_rest(
    record_rows: Any, writes: LibraryWrites, bound_library
) -> None:
    photo = _photo('failsig', _library_answer(failed='signals'))
    await commit_group(_service(), [photo])
    # a NULL row, so the partial index of the photos still without colours counts the photo
    assert [(r['sharpness'], r['exposure'], r['colours_read']) for r in writes.signals] == [
        (None, None, False)
    ]
    assert list(writes.colours.values()) == [[]], 'no color rows for a photo that has none read'
    assert len(writes.faces) == 2
    assert sorted(writes.text) != []
