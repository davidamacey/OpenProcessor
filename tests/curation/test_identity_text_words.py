"""The words of text on an object are served, one answer, and hold every id of the wire's literals."""

from __future__ import annotations

import json
from typing import Any, get_args

import pytest

from curation.crops_route_fakes import crops_client
from src.domain import text_consensus as tc
from src.domain.region_text import TEXT_TIERS, TextMatch
from src.schemas.curation.library_create import IdentityTextUnavailableReason
from src.schemas.curation.library_identity_text import IdentityTextMode, IdentityTextWords
from src.services.curation.identity_text_words import identity_text_words


BASE = '/curation/projects/default/identity_text'


def test_the_answer_holds_every_id_of_the_wires_literals() -> None:
    words = identity_text_words()

    assert set(words.modes) == set(get_args(IdentityTextMode))
    assert set(words.matches) == set(get_args(TextMatch))
    assert set(words.tiers) == set(TEXT_TIERS)
    assert set(words.agreements) == {
        tc.AGREEMENT_AGREE,
        tc.AGREEMENT_DISAGREE,
        tc.AGREEMENT_SINGLE,
        tc.AGREEMENT_SINGLE_LINE_READER,
    }
    assert set(words.states) == {'pending', 'none_found'}
    assert set(words.unavailable) == set(get_args(IdentityTextUnavailableReason))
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
    words = identity_text_words()

    for group in (
        words.modes,
        words.matches,
        words.tiers,
        words.agreements,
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
    agreements = identity_text_words().agreements

    assert agreements['agree'].label == 'Both readers agree'
    assert agreements['disagree'].label == 'The readers disagree: check it'
    assert agreements['single'].label == 'Read by PP-OCR alone'
    assert agreements['single_line_reader'].label == 'Read by the line reader alone'
    assert './openprocessor models install --only plate_reader' in agreements['single'].help


def test_the_two_sentences_of_an_empty_screen_are_served() -> None:
    words = identity_text_words()

    assert words.off_sentence == 'Text on objects is not stored'
    assert words.no_photos_sentence == 'No photo has this text.'


def test_the_words_of_text_on_any_object_do_not_say_plate() -> None:
    """The modes, matches, tiers, agreements and screen sentences serve a workspace too, so they name no
    domain. The states, reasons and controls are the library's plate screens (a first-class library
    feature) and say plate."""
    words = identity_text_words().model_dump()
    neutral = {k: words[k] for k in ('modes', 'matches', 'tiers', 'agreements')}
    neutral['sentences'] = [words['off_sentence'], words['no_photos_sentence']]
    # the install group of the reader is the one place the command names it
    assert 'plate' not in json.dumps(neutral).lower().replace('--only plate_reader', '')


@pytest.fixture
def client() -> Any:
    return crops_client()


def test_the_state_sentences_name_the_item_by_a_kind_placeholder_not_by_photo() -> None:
    for word in identity_text_words().states.values():
        assert '{kind}' in word.label
        assert 'photo' not in word.label
        assert 'video' not in word.label


def test_the_route_serves_the_answer_with_no_session(client: Any) -> None:
    res = client.get(f'{BASE}/words')

    assert res.status_code == 200
    assert IdentityTextWords.model_validate(res.json()) == identity_text_words()
