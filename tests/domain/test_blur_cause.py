"""Why a photo is blurry, from its focus grid (plan 17 section 6): each cause on a synthetic grid, and the cases that have none.

The grid is 10 x 10 cells, one byte each; a box is in fractions of the photo, so a box of ``(0.0, 0.0, 0.5, 0.5)`` holds
the 25 cells whose centre is in the top left quarter. ``blur_max`` 60 is the library default, whose byte is
``quantise(60)`` = 126; ``SOFT_Q`` is 90.
"""

from __future__ import annotations

from src.domain.blur_cause import (
    ALL_SOFT_WORDS,
    FACES_SOFT_WORDS,
    MIN_CELLS,
    SOFT_Q,
    SUBJECT_SOFT_WORDS,
    Box,
    blur_cause,
)
from src.domain.focus_grid import FocusGrid, quantise


BLUR_MAX = 60.0
SHARP = 200
SOFT = 30
FACE: Box = (0.0, 0.0, 0.5, 0.5)


def _grid(base: int, inside: Box | None = None, value: int = 0, size: int = 10) -> FocusGrid:
    """A grid of ``base`` with the cells whose centre is in ``inside`` set to ``value``."""
    cells = bytearray([base]) * (size * size)
    if inside is not None:
        x1, y1, x2, y2 = inside
        for r in range(size):
            for c in range(size):
                if x1 <= (c + 0.5) / size <= x2 and y1 <= (r + 0.5) / size <= y2:
                    cells[r * size + c] = value
    return FocusGrid(size, size, bytes(cells))


def test_the_constants_sit_around_the_default_limit() -> None:
    assert SOFT_Q < quantise(BLUR_MAX) < SHARP
    assert SOFT < SOFT_Q


def test_soft_faces_on_a_sharp_background_are_faces_soft() -> None:
    cause = blur_cause(_grid(SHARP, FACE, SOFT), [FACE], None, BLUR_MAX)
    assert cause is not None
    assert (cause.code, cause.sentence) == ('faces_soft', FACES_SOFT_WORDS)


def test_a_sharp_face_on_a_soft_background_has_no_cause() -> None:
    """Shallow depth of field is no defect."""
    assert blur_cause(_grid(SOFT, FACE, SHARP), [FACE], None, BLUR_MAX) is None


def test_a_small_sharp_face_on_a_soft_background_has_no_cause_either() -> None:
    """The face covers 4 of 100 cells, under a tenth, so the 90th percentile of all cells is soft: not "soft everywhere"."""
    small: Box = (0.0, 0.0, 0.2, 0.2)
    assert blur_cause(_grid(SOFT, small, SHARP), [small], None, BLUR_MAX) is None


def test_the_subject_is_judged_when_there_is_no_face() -> None:
    cause = blur_cause(_grid(SHARP, FACE, SOFT), [], FACE, BLUR_MAX)
    assert cause is not None
    assert (cause.code, cause.sentence) == ('subject_soft', SUBJECT_SOFT_WORDS)


def test_a_sharp_subject_on_a_soft_background_has_no_cause() -> None:
    assert blur_cause(_grid(SOFT, FACE, SHARP), [], FACE, BLUR_MAX) is None


def test_soft_everywhere_is_all_soft() -> None:
    cause = blur_cause(_grid(SOFT), [FACE], FACE, BLUR_MAX)
    assert cause is not None
    assert (cause.code, cause.sentence) == ('all_soft', ALL_SOFT_WORDS)
    again = blur_cause(_grid(SOFT), [], None, BLUR_MAX)
    assert again is not None
    assert again.code == 'all_soft'


def test_a_sharp_picture_has_no_cause() -> None:
    assert blur_cause(_grid(SHARP), [FACE], FACE, BLUR_MAX) is None


def test_a_face_that_covers_fewer_than_two_cells_is_not_judged() -> None:
    tiny: Box = (0.0, 0.0, 0.1, 0.1)  # one cell
    assert MIN_CELLS == 2
    grid = _grid(SHARP, tiny, SOFT)
    assert blur_cause(grid, [tiny], None, BLUR_MAX) is None


def test_the_unjudged_face_falls_back_to_the_subject() -> None:
    tiny: Box = (0.0, 0.0, 0.1, 0.1)
    cause = blur_cause(_grid(SHARP, FACE, SOFT), [tiny], FACE, BLUR_MAX)
    assert cause is not None
    assert cause.code == 'subject_soft'


def test_the_cells_of_two_faces_are_judged_together() -> None:
    other: Box = (0.5, 0.5, 1.0, 1.0)
    grid = _grid(SHARP, FACE, SOFT)
    cells = bytearray(grid.cells)
    for r in range(5, 10):
        for c in range(5, 10):
            cells[r * 10 + c] = SOFT
    cause = blur_cause(FocusGrid(10, 10, bytes(cells)), [FACE, other], None, BLUR_MAX)
    assert cause is not None
    assert cause.code == 'faces_soft'


def test_a_blur_limit_of_zero_gives_no_cause() -> None:
    assert blur_cause(_grid(SOFT), [FACE], None, 0.0) is None


def test_a_background_below_the_limit_is_not_a_missed_focus() -> None:
    """Soft faces on a background that is itself soft is "soft everywhere", not "the focus missed the faces"."""
    cause = blur_cause(_grid(SOFT, FACE, SOFT - 10), [FACE], None, BLUR_MAX)
    assert cause is not None
    assert cause.code == 'all_soft'


def test_an_empty_grid_has_no_cause() -> None:
    assert blur_cause(FocusGrid(0, 0, b''), [FACE], None, BLUR_MAX) is None


def test_the_judged_boxes_are_the_wide_faces_else_the_subject() -> None:
    from src.domain.blur_cause import judged_boxes

    grid = _grid(SHARP)
    tiny: Box = (0.0, 0.0, 0.05, 0.05)
    subject: Box = (0.5, 0.5, 1.0, 1.0)
    assert judged_boxes(grid, [FACE, tiny], subject) == ('faces_soft', [FACE])
    assert judged_boxes(grid, [tiny], subject) == ('subject_soft', [subject])
    assert judged_boxes(grid, [tiny], tiny) is None
    assert judged_boxes(grid, [], None) is None
