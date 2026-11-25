"""The library's operation kinds, caps and served sentences."""

from __future__ import annotations

import pytest

from src.db.repos.records import LABEL_OPERATION_KINDS
from src.domain.library_operations import (
    LIBRARY_BULK_OPS_KEEP,
    LIBRARY_OPERATION_KINDS,
    LIBRARY_SINGLE_OPS_KEEP,
    OPERATION_SENTENCES,
    photo_count,
)


def test_every_library_kind_is_a_label_operation_kind() -> None:
    assert len(LIBRARY_OPERATION_KINDS) == 23
    assert len(set(LIBRARY_OPERATION_KINDS)) == 23
    assert set(LIBRARY_OPERATION_KINDS) <= set(LABEL_OPERATION_KINDS)


def test_a_memory_edit_is_named_by_what_the_person_did() -> None:
    line = OPERATION_SENTENCES['memory_edit']
    assert line({'memory': 'm', 'state': 'saved'}) == 'Saved a memory'
    assert line({'memory': 'm', 'state': 'dismissed'}) == 'Dismissed a memory'
    assert line({'memory': 'm', 'title': 'Summer', 'state': 'saved'}) == 'Edited a memory'
    assert line({'memory': 'm', 'subtitle': 'x'}) == 'Edited a memory'
    assert OPERATION_SENTENCES['memory_photos_remove']({'n_photos': 3}) == (
        'Removed 3 photos from a memory'
    )


def test_a_timeline_edit_is_a_library_operation_with_its_own_sentence() -> None:
    assert 'memory_timeline_edit' in LIBRARY_OPERATION_KINDS
    assert OPERATION_SENTENCES['memory_timeline_edit']({'count': 1}) == (
        "Edited a memory's slideshow"
    )


def test_every_kind_has_a_sentence_and_nothing_else_does() -> None:
    assert set(OPERATION_SENTENCES) == set(LIBRARY_OPERATION_KINDS)
    for kind in LIBRARY_OPERATION_KINDS:
        assert OPERATION_SENTENCES[kind]({'n_photos': 3}).strip(), kind


def test_the_caps_keep_a_longer_history_of_one_photo_acts() -> None:
    assert (LIBRARY_SINGLE_OPS_KEEP, LIBRARY_BULK_OPS_KEEP) == (5_000, 1_000)


@pytest.mark.parametrize(
    ('kind', 'params', 'line'),
    [
        ('annotate', {'n_photos': 40, 'set': {'favourite': True}}, 'Added 40 photos to Favourites'),
        ('annotate', {'n_photos': 1, 'set': {'pick': 'reject'}}, 'Marked 1 photo as rejects'),
        (
            'annotate',
            {'n_photos': 1200, 'set': {'archived': False}},
            'Moved 1,200 photos out of the archive',
        ),
        (
            'annotate',
            {'n_photos': 7, 'set': {'favourite': True, 'hidden': True}},
            'Changed the marks of 7 photos',
        ),
        ('annotate', {'n_photos': 7}, 'Changed the marks of 7 photos'),
        ('trash', {'n_photos': 40}, 'Moved 40 photos to the trash'),
        ('restore', {'n_photos': 2}, 'Restored 2 photos from the trash'),
        ('stack_edit', {'step': 'top', 'n_photos': 1}, 'Set the best pick of a stack'),
        ('stack_edit', {'step': 'make', 'n_photos': 3}, 'Made a stack of 3 photos'),
        ('stack_edit', {'step': 'unstack', 'n_photos': 1}, 'Broke a stack of 1 photo'),
        ('stack_edit', {'n_photos': 2}, 'Edited a stack'),
    ],
)
def test_the_sentence_of_an_operation(kind: str, params: dict, line: str) -> None:
    assert OPERATION_SENTENCES[kind](params) == line


def test_photo_count_reads_n_photos_then_count_and_never_a_bool() -> None:
    assert photo_count({'n_photos': 5, 'count': 9}) == 5
    assert photo_count({'count': 9}) == 9
    assert photo_count({'n_photos': True}) == 0
    assert photo_count({}) == 0
