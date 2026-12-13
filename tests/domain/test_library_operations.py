"""The library's operation kinds, caps and served sentences."""

from __future__ import annotations

import pytest

from src.db.repos.records import LABEL_OPERATION_KINDS
from src.domain.library_operations import (
    LIBRARY_BULK_OPS_KEEP,
    LIBRARY_OPERATION_KINDS,
    LIBRARY_SINGLE_OPS_KEEP,
    LISTED_OPERATION_KINDS,
    LOCKED_MOVE,
    OPERATION_SENTENCES,
    PERSON_OPERATION_KINDS,
    photo_count,
)


def test_every_library_kind_is_a_label_operation_kind() -> None:
    assert len(LIBRARY_OPERATION_KINDS) == 36
    assert len(set(LIBRARY_OPERATION_KINDS)) == 36
    assert set(LIBRARY_OPERATION_KINDS) <= set(LABEL_OPERATION_KINDS)


def test_a_memory_edit_is_named_by_what_the_person_did() -> None:
    line = OPERATION_SENTENCES['memory_edit']
    assert line({'memory': 'm', 'state': 'saved'}) == 'Saved a memory'
    assert line({'memory': 'm', 'state': 'dismissed'}) == 'Dismissed a memory'
    assert line({'memory': 'm', 'title': 'Summer', 'state': 'saved'}) == 'Edited a memory'
    assert line({'memory': 'm', 'subtitle': 'x'}) == 'Edited a memory'
    assert line({'memory': 'm', 'stage': 'ready'}) == 'Finished a memory'
    assert OPERATION_SENTENCES['memory_photos_remove']({'n_photos': 3}) == (
        'Removed 3 photos from a memory'
    )
    assert OPERATION_SENTENCES['memory_photos_add']({'n_photos': 1}) == 'Added 1 photo to a memory'


def test_a_timeline_edit_is_a_library_operation_with_its_own_sentence() -> None:
    assert 'memory_timeline_edit' in LIBRARY_OPERATION_KINDS
    assert OPERATION_SENTENCES['memory_timeline_edit']({'count': 1}) == (
        "Edited a memory's slideshow"
    )


def test_an_exclusion_decision_is_named_by_what_the_person_decided() -> None:
    line = OPERATION_SENTENCES['exclusion_decide']
    assert line({'decision': 'forced', 'n_photos': 1}) == 'Kept 1 photo under an exclusion rule'
    assert line({'decision': 'released', 'n_photos': 4}) == (
        'Released 4 photos from an exclusion rule'
    )


def test_an_exclusion_decision_writes_people_so_it_holds_the_people_lock() -> None:
    assert 'exclusion_decide' in PERSON_OPERATION_KINDS
    assert set(PERSON_OPERATION_KINDS) <= set(LIBRARY_OPERATION_KINDS)


def test_every_kind_has_a_sentence_and_nothing_else_does() -> None:
    """Every kind the Activity list serves; ``locked_move`` is never listed, so it has none."""
    assert set(OPERATION_SENTENCES) == set(LISTED_OPERATION_KINDS)
    for kind in LISTED_OPERATION_KINDS:
        assert OPERATION_SENTENCES[kind]({'n_photos': 3}).strip(), kind


def test_a_move_to_the_locked_folder_is_recorded_but_never_listed() -> None:
    """Chapter 13 INTERFACE section 10: the Activity list must not say that the folder holds photos."""
    assert LOCKED_MOVE in LIBRARY_OPERATION_KINDS
    assert LOCKED_MOVE not in LISTED_OPERATION_KINDS
    assert LOCKED_MOVE not in OPERATION_SENTENCES


def test_the_caps_keep_a_longer_history_of_one_photo_acts() -> None:
    assert (LIBRARY_SINGLE_OPS_KEEP, LIBRARY_BULK_OPS_KEEP) == (5_000, 1_000)


@pytest.mark.parametrize(
    ('kind', 'params', 'line'),
    [
        ('annotate', {'n_photos': 40, 'set': {'favourite': True}}, 'Added 40 photos to Favorites'),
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
        (
            'annotate',
            {'n_photos': 12, 'set': {'pick': 'reject'}, 'reasons': ['Blurry']},
            'Rejected 12 photos suggested as blurry',
        ),
        (
            'annotate',
            {
                'n_photos': 1,
                'set': {'pick': 'reject'},
                'reasons': ['A near-copy of the best photo of its stack', 'Blurry'],
            },
            'Rejected 1 photo suggested as blurry or a near-copy of a better photo',
        ),
        (
            'annotate',
            {
                'n_photos': 3,
                'set': {'pick': 'pick'},
                'reasons': ['The best photo of its stack of near-copies'],
            },
            'Picked 3 photos suggested as the best photo of a stack',
        ),
        (
            'annotate',
            {'n_photos': 5, 'set': {'pick': 'mixed'}, 'reasons': ['Blurry']},
            'Applied the culling suggestions to 5 photos suggested as blurry',
        ),
        (
            'annotate',
            {
                'n_photos': 5,
                'set': {'pick': 'reject'},
                'reasons': ['Many clipped dark or bright pixels'],
            },
            'Marked 5 photos as rejects',
        ),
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


def test_a_quarantine_restore_is_named_by_the_files_put_back() -> None:
    line = OPERATION_SENTENCES['quarantine_restore']
    assert line({'n_photos': 3}) == 'Put 3 photos back from quarantine'
    assert line({'n_photos': 1}) == 'Put 1 photo back from quarantine'


def test_every_listed_kind_has_its_filter_words() -> None:
    from src.domain.library_operations import KIND_LABELS

    assert set(KIND_LABELS) == set(LISTED_OPERATION_KINDS)
    assert all(label.strip() and label.isascii() for label in KIND_LABELS.values())
    assert len(set(KIND_LABELS.values())) == len(KIND_LABELS)
