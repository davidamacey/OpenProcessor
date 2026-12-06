"""A question's own words (src/domain/query_question.py): favourites, a quoted phrase, videos, a colour of the
photo and street addresses, read by the English question words file; the rest goes to the sentence parser."""

from __future__ import annotations

import pytest

from src.domain import query_question as qq, query_sentence as qs


QW = qq.load_question_words('en')
OR = qs.load_words('en').any_words


def read(text: str) -> qq.Question:
    assert QW is not None
    return qq.read_question(text, QW, OR)


def kinds(question: qq.Question) -> list[tuple[str, str]]:
    return [(c.kind, c.value) for c in question.chips]


def test_a_language_with_no_question_words_file_has_none() -> None:
    assert qq.load_question_words('xx') is None
    assert QW is not None


def test_favourite_words_are_one_chip_and_leave_the_rest_spaced() -> None:
    q = read(
        'show me my favourite cat pictures, the ones I starred'
    )  # uk-ok: the UK word is read too
    assert kinds(q) == [('favourite', 'true')]
    assert q.chips[0].terms == {'favourite': True}
    assert q.chips[0].typed == 'favourite starred'  # uk-ok: the words as typed
    assert q.rest == 'show me my cat pictures, the ones I'


@pytest.mark.parametrize(
    ('text', 'phrase', 'rest'),
    [
        (
            'find the picture with the text "open late" written on it near the garden',
            'open late',
            'find the picture near the garden',
        ),
        ('photos from Zurich with “ENTRY” written in them', 'ENTRY', 'photos from Zurich'),
        ('Mum photos with the text "happy" on them', 'happy', 'Mum photos'),
    ],
)
def test_a_quoted_phrase_is_a_text_chip_with_its_cue_words(
    text: str, phrase: str, rest: str
) -> None:
    q = read(text)
    [chip] = q.chips
    assert (chip.kind, chip.typed) == ('text', phrase)
    assert chip.terms == {'text': f'"{phrase}"'}
    assert q.rest == rest


def test_videos_alone_are_a_media_chip() -> None:
    q = read('show only videos from Spain')
    assert kinds(q) == [('media', 'video')]
    assert q.chips[0].terms == {'media_kind': 'video'}
    assert q.rest == 'show only from Spain'


@pytest.mark.parametrize(
    'text',
    [
        'show only videos or only screenshots from Athens',
        'show screenshots or videos from Athens',
    ],
)
def test_videos_or_something_else_is_no_chip_and_the_words_stay(text: str) -> None:
    # an any-of of a kind of file and anything else is no filter: its words stay words, as the parser does
    q = read(text)
    assert q.chips == ()
    assert sorted(w.casefold() for w in q.kept) == ['screenshots', 'videos']
    assert q.rest == 'show from Athens'


def test_a_colour_of_the_photo_is_a_chip_and_a_colour_of_a_thing_is_not() -> None:
    q = read('show blue photos and gray pictures with a red umbrella')
    assert kinds(q) == [('colour', 'blue'), ('colour', 'grey')]
    assert q.chips[1].terms == {'colour': ['grey']}
    assert 'red umbrella' in q.rest
    assert kinds(read('EOS R5 pictures with a yellow tint')) == [('colour', 'yellow')]


def test_a_street_address_stays_words_and_a_lower_case_street_is_a_word_of_the_sentence() -> None:
    q = read('show photos from Spain of a quiet street on Lark Hill Road')
    assert q.chips == ()
    assert q.kept == ('Lark', 'Hill', 'Road')
    assert q.rest == 'show photos from Spain of a quiet street on'
    # the first word of a question is no address
    assert read('Street photos').kept == ()


def test_the_same_colour_twice_is_one_chip() -> None:
    assert kinds(read('blue photos and more blue pictures')) == [('colour', 'blue')]


def test_without_ask_words_keeps_what_the_question_is_about() -> None:
    assert QW is not None
    words = ['can', 'you', 'show', 'me', 'the', 'Pictures', 'where', 'I', 'am', 'eating', 'pizza']
    little = qs.load_words('en').little
    assert qq.without_ask_words(words, QW, little) == ['eating', 'pizza']
