"""The words of plate text are served, one answer, and hold every id of the wire's literals."""

from __future__ import annotations

from typing import Any, get_args

import pytest

from curation.crops_route_fakes import crops_client
from src.domain import text_consensus as tc
from src.domain.region_text import TEXT_TIERS, TextMatch
from src.schemas.curation.library_create import PlateTextUnavailableReason
from src.schemas.curation.library_plate_text import PlateTextMode, PlateTextWords
from src.schemas.curation.library_vehicles import Clearness
from src.services.curation.plate_text_words import plate_text_words


BASE = '/curation/projects/default/plate_text'


def test_the_answer_holds_every_id_of_the_wires_literals() -> None:
    words = plate_text_words()

    assert set(words.modes) == set(get_args(PlateTextMode))
    assert set(words.matches) == set(get_args(TextMatch))
    assert set(words.tiers) == set(TEXT_TIERS)
    assert set(words.agreements) == {
        tc.AGREEMENT_AGREE,
        tc.AGREEMENT_DISAGREE,
        tc.AGREEMENT_SINGLE,
        tc.AGREEMENT_SINGLE_LINE_READER,
    }
    assert set(words.clearnesses) == set(get_args(Clearness))
    assert set(words.states) == {'pending', 'none_found'}
    assert set(words.unavailable) == set(get_args(PlateTextUnavailableReason))
    assert set(words.controls) == {
        'switch',
        'corrected',
        'use_reading',
        'not_a_plate',
        'add_plate',
        'to_check',
        'turn_off',
        'remove_all',
    }


def test_every_id_has_a_sentence_case_label_without_a_full_stop_and_a_help_line() -> None:
    words = plate_text_words()

    for group in (
        words.modes,
        words.matches,
        words.tiers,
        words.agreements,
        words.clearnesses,
        words.states,
        words.unavailable,
        words.controls,
    ):
        for word in group.values():
            assert word.label
            assert word.label[0].isupper()
            assert not word.label.endswith('.')
            assert word.help.endswith('.')


def test_the_agreement_of_two_readers_is_said_in_the_owners_words() -> None:
    agreements = plate_text_words().agreements

    assert agreements['agree'].label == 'Both readers agree'
    assert agreements['disagree'].label == 'The readers disagree: check it'
    assert agreements['single'].label == 'Read by PP-OCR alone'
    assert agreements['single_line_reader'].label == 'Read by the line reader alone'
    assert './openprocessor models install --only plate_reader' in agreements['single'].help


def test_how_sure_a_vehicles_best_reading_is_is_said_in_the_servers_words() -> None:
    clearnesses = plate_text_words().clearnesses

    assert clearnesses['typed'].label == 'Corrected by you'
    assert clearnesses['both_readers'].label == 'Both readers agree'
    assert clearnesses['confident'].label == 'Confident'
    assert clearnesses['partial'].label == 'Partial'


def test_the_two_sentences_of_an_empty_screen_are_served() -> None:
    words = plate_text_words()

    assert words.off_sentence == 'Plate text is not stored'
    assert words.no_photos_sentence == 'No photo has this text.'


@pytest.fixture
def client() -> Any:
    return crops_client()


def test_the_state_sentences_name_the_item_by_a_kind_placeholder_not_by_photo() -> None:
    for word in plate_text_words().states.values():
        assert '{kind}' in word.label
        assert 'photo' not in word.label
        assert 'video' not in word.label


def test_the_route_serves_the_answer_with_no_session(client: Any) -> None:
    res = client.get(f'{BASE}/words')

    assert res.status_code == 200
    assert PlateTextWords.model_validate(res.json()) == plate_text_words()
