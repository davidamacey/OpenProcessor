"""The words of the plate switch and its turn-off say what the switch does, and only that (plan 15 section 4.2, plan 15b).

Plates off means plates are not read in new photos and videos and the plate feature is off; copy text, the whole-photo
text, is never touched by a plate setting. A sentence that said otherwise would promise a person something the app does
not do, so the words are pinned here.
"""

from __future__ import annotations

from src.domain import privacy_words as words


def test_the_off_mode_says_what_stays_searchable() -> None:
    assert words.MODE_WORDS['off'].help == (
        'Plates are not read in new photos and videos, and the Vehicles screen and plate search are off. '
        'Text read from the whole photo stays searchable.'
    )


def test_the_switch_says_plates_are_read_by_default_and_can_be_turned_off_for_new_imports() -> None:
    switch = words.CONTROL_WORDS['switch'].help
    assert 'read by default' in switch
    assert 'new photos and videos' in switch


def test_turning_off_says_new_reading_stops_and_stored_plate_text_goes() -> None:
    turn_off = words.CONTROL_WORDS['turn_off'].help
    assert 'no longer read in new photos and videos' in turn_off
    assert 'removed' in turn_off
    assert 'whole photo' in turn_off


def test_removing_all_plate_text_covers_videos_and_leaves_the_media() -> None:
    remove = words.CONTROL_WORDS['remove_all'].help
    assert 'photos and videos' in remove
    assert 'Plate text must be off first' in remove


def test_every_word_has_a_sentence_case_label_and_a_full_sentence() -> None:
    for word in (*words.MODE_WORDS.values(), *words.CONTROL_WORDS.values()):
        assert word.label[0].isupper()
        assert not word.label.endswith('.')
        assert word.help.endswith('.')
