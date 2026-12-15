"""The sentence parser (src/domain/query_sentence.py): every expected value is worked out beside it.

The library day is 2026-07-15, a Wednesday, in the northern hemisphere. The cases are those of run
RQ1's note (docs/research/sentence_parser_eval.md) on a small library. The tests that need
``dateparser`` skip when it is not installed (the API image pins it); the rest never call it.
"""

from __future__ import annotations

import datetime as dt
import random
from typing import Any

import pytest

from src.domain import query_sentence as qs


TODAY = dt.date(2026, 7, 15)
WORDS = qs.load_words('en')
CTX = qs.Context(TODAY, WORDS, southern=False, first_year=1998)


@pytest.fixture(autouse=True)
def _own_rules_only(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """The date phrases beyond our own rules come from ``dateparser``; a test that needs them asks
    for ``real_dates`` and runs the real one (skipped where the package is not installed)."""
    if 'real_dates' in request.fixturenames:
        pytest.importorskip('dateparser')
    else:
        monkeypatch.setattr(qs, 'dateparser_dates', lambda _text, _ctx: [])


@pytest.fixture
def real_dates() -> None:
    """Marks a test that runs ``dateparser`` itself."""


def read(kind: str, value: str, label: str, photos: int = 0, **terms: Any) -> qs.Reading:
    return qs.Reading(kind, value, label, photos, terms)


def names(kind: str, *readings: tuple[str, qs.Reading]) -> dict[str, list[qs.Reading]]:
    out: dict[str, list[qs.Reading]] = {}
    for folded, reading in readings:
        out.setdefault(folded, []).append(reading)
    return out


def meaning(text: str) -> qs.Reading | None:
    table = {
        'beach day': ('beach_day', 'Beach day'),
        'a sunny day at the seaside': ('beach_day', 'Beach day'),
        'snow': ('snow', 'Snow'),
    }
    hit = table.get(text)
    return None if hit is None else qs.Reading('meaning', hit[0], hit[1])


def vocabulary(**over: Any) -> qs.Vocabulary:
    base: dict[str, Any] = {
        'names': {
            'person': names(
                'person',
                ('anna', read('person', 'p-anna', 'Anna', 100, person=['p-anna'])),
                ('ben', read('person', 'p-ben', 'Ben', 50, person=['p-ben'])),
                ('paris', read('person', 'p-paris', 'Paris', 500, person=['p-paris'])),
                ('tina fey', read('person', 'p-tina', 'Tina Fey', 20, person=['p-tina'])),
            ),
            'place': names(
                'place',
                ('italy', read('place', 'country:IT', 'Italy', 900, place=['country:IT'])),
                ('france', read('place', 'country:FR', 'France', 800, place=['country:FR'])),
                ('paris', read('place', 'locality:1', 'Paris', 10, place=['locality:1'])),
                ('zurich', read('place', 'locality:2', 'Zürich', 10, place=['locality:2'])),
            ),
            'album': names(
                'album',
                ('summer in rome', read('album', 'a-rome', 'Summer in Rome', album='a-rome')),
                ('best of 2019', read('album', 'a-best', 'Best of 2019', album='a-best')),
            ),
            'keyword': names(
                'keyword',
                ('pizza', read('keyword', 'pizza', 'pizza', 5, keyword=['pizza'])),
                ('garden', read('keyword', 'garden', 'garden', 5, keyword=['garden'])),
            ),
            'class': names(
                'class',
                ('cat', read('class', 'cat', 'cat', class_name=['cat'])),
                ('dog', read('class', 'dog', 'dog', class_name=['dog'])),
                ('person', read('class', 'person', 'person', class_name=['person'])),
                ('pizza', read('class', 'pizza', 'pizza', class_name=['pizza'])),
            ),
        },
        'cameras': [
            ('FUJIFILM', 'X-T3'),
            ('Apple', 'iPhone 14 Pro'),
            ('Apple', 'iPhone 12'),
            ('Canon', 'Canon EOS R5'),
            ('motorola', 'motorola one macro'),
        ],
        'meaning_named': meaning,
    }
    return qs.Vocabulary(**(base | over))


def album_vocabulary() -> qs.Vocabulary:
    wedding = read('album', 'a-wed', 'Wedding', 4, album='a-wed')
    return vocabulary(
        names={**vocabulary().names, 'album': names('album', ('wedding', wedding))},
    )


def parsed(text: str, vocab: qs.Vocabulary | None = None, ctx: qs.Context = CTX, **kw: Any):
    return qs.parse(text, vocab or vocabulary(), ctx, **kw)


def shape(result: qs.Parsed) -> list[tuple[str, str]]:
    return [(c.kind, c.chip_id) for c in result.chips]


# ------------------------------------------------------------------ words and runs


def test_words_fold_case_accents_and_possessive_and_keep_what_was_typed():
    tokens = qs.split("Zürich's Café-Bar, 5 June")
    assert [t.word for t in tokens] == ['zurich', 'cafe', 'bar', '5', 'june']
    assert [t.typed for t in tokens][:2] == ["Zürich's", 'Café']


def test_letters_of_other_scripts_are_words():
    assert [t.word for t in qs.split('Søren 京都 café')] == ['søren', '京', '都', 'cafe']


def test_candidates_longest_first_and_capped_at_sixty_words():
    runs = qs.candidates(['a', 'b', 'c', 'd', 'e'])
    assert runs[0] == (0, 4)
    assert runs[1] == (1, 5)
    assert runs[-1] == (4, 5)
    assert len(runs) == 2 + 3 + 4 + 5
    assert len(qs.candidates(['w'] * 200)) == 4 * 60 - (3 + 2 + 1)


def test_candidate_names_hold_every_run_and_its_singular_once():
    got = qs.candidate_names('dogs in Italy', WORDS)
    assert 'dogs in italy' in got
    assert {'dogs', 'dog', 'italy'} <= set(got)
    assert len(got) == len(set(got))


# ------------------------------------------------------------------ the card's rows


def test_pizza_in_italy_2019():
    r = parsed('pizza in Italy 2019')
    assert shape(r) == [
        ('keyword', 'keyword:pizza'),  # keyword outranks class when two kinds share the run
        ('place', 'place:country:IT'),
        ('date', 'date:2019-01-01..2019-12-31'),
    ]
    assert r.words == ()
    assert [c.typed for c in r.chips] == ['pizza', 'in Italy', '2019']


def test_anna_at_the_beach_last_summer_in_the_north():
    r = parsed('Anna at the beach last summer')
    assert shape(r) == [('person', 'person:p-anna'), ('date', 'date:2025-06-01..2025-08-31')]
    assert r.words == ('beach',)  # beach alone is no meaning: a word


def test_last_summer_in_the_south_is_december_to_february():
    south = qs.Context(TODAY, WORDS, southern=True, first_year=1998)
    r = parsed('Anna at the beach last summer', ctx=south)
    assert ('date', 'date:2025-12-01..2026-02-28') in shape(r)


def test_paris_person_and_town_are_one_chip_with_the_other_reading_beside_it():
    chip = parsed('Paris').chips[0]
    assert chip.chip_id == 'person:p-paris'  # kind order: person before place
    assert [a.chip_id for a in chip.alternatives] == ['place:locality:1']


def test_picking_the_alternative_swaps_the_reading():
    r = parsed('Paris', pick=['place:locality:1'])
    chip = r.chips[0]
    assert chip.chip_id == 'place:locality:1'
    assert [a.chip_id for a in chip.alternatives] == ['person:p-paris']


def test_a_word_in_no_vocabulary_is_in_the_words():
    r = parsed('Anna eating gnocchi on the quay')
    assert shape(r) == [('person', 'person:p-anna')]
    assert r.words == ('eating', 'gnocchi', 'quay')


def test_every_word_is_in_a_chip_or_in_the_words():
    r = parsed('photos of Anna and zebra stripes in Italy last year with my Fuji')
    assert [c.kind for c in r.chips] == ['person', 'place', 'date', 'camera']
    assert r.words == ('zebra', 'stripes')


def test_dropping_a_chip_returns_its_words_and_nothing_else_takes_the_span():
    r = parsed('pizza in Italy 2019', drop=['place:country:IT'])
    assert r.words == ('Italy',)
    assert [c.kind for c in r.chips] == ['keyword', 'date']
    r = parsed('Paris', drop=['person:p-paris'])
    assert r.chips == ()  # the town reading is not promoted
    assert r.words == ('Paris',)


def test_the_chip_ids_are_stable_for_the_same_sentence():
    assert [c.chip_id for c in parsed('Anna in Italy 2019').chips] == [
        c.chip_id for c in parsed('Anna in Italy 2019').chips
    ]


# ------------------------------------------------------------------ cameras


def test_fuji_is_a_make_chip_with_the_models_of_the_make():
    c = parsed('my Fuji').chips[0]
    assert (c.kind, c.chip_id) == ('camera', 'camera-make:fujifilm')
    assert c.terms == {'camera_model': ['X-T3']}
    assert c.readings[0].label == 'FUJIFILM'


def test_canon_is_a_make_and_iphone_a_model_prefix_of_the_library():
    assert parsed('Canon').chips[0].terms == {'camera_model': ['Canon EOS R5']}
    c = parsed('my iPhone').chips[0]
    assert c.chip_id == 'camera:iphone'
    assert c.terms == {'camera_model': ['iPhone 12', 'iPhone 14 Pro']}
    assert parsed('iPhone 14').chips[0].terms == {'camera_model': ['iPhone 14 Pro']}


def test_a_model_is_matched_without_its_make_word_and_shown_as_the_library_writes_it():
    c = parsed('EOS R5').chips[0]
    assert c.chip_id == 'camera:eos r5'
    assert c.terms == {'camera_model': ['Canon EOS R5']}
    assert c.readings[0].label == 'EOS R5'
    assert parsed('iphone 14').chips[0].readings[0].label == 'iPhone 14'


def test_loose_camera_words_are_not_cameras():
    r = parsed('one pro mark')
    assert r.chips == ()
    assert r.words == ('one', 'pro', 'mark')


def test_a_make_with_a_longer_name_is_known_by_its_first_word():
    vocab = vocabulary(cameras=[('NIKON CORPORATION', 'NIKON D750')])
    assert parsed('Nikon', vocab).chips[0].chip_id == 'camera-make:nikon corporation'


def test_a_make_two_makes_answer_to_is_the_one_with_more_photos_in_view():
    # w9 H034/H075/H090/H098: the library holds "Nikon" (3 photos) and "NIKON CORPORATION" (77); the
    # tie inside one kind is more photos, never the alphabet
    cams = [('Nikon', 'COOLPIX L18'), ('NIKON CORPORATION', 'NIKON D750')]
    photos = {('Nikon', 'COOLPIX L18'): 3, ('NIKON CORPORATION', 'NIKON D750'): 77}
    chip = parsed('Nikon', vocabulary(cameras=cams, camera_photos=photos)).chips[0]
    assert chip.chip_id == 'camera-make:nikon corporation'
    assert [a.chip_id for a in chip.alternatives] == ['camera-make:nikon']
    flipped = {('Nikon', 'COOLPIX L18'): 90, ('NIKON CORPORATION', 'NIKON D750'): 2}
    chip = parsed('Nikon', vocabulary(cameras=cams, camera_photos=flipped)).chips[0]
    assert chip.chip_id == 'camera-make:nikon'


def test_a_camera_with_no_photo_in_view_is_left_out_by_the_caller():
    vocab = vocabulary()
    asked = qs.matched_cameras('my Fuji and an iPhone 14', vocab, CTX)
    # every run is asked for, the single word "iphone" too: the superset the caller checks
    assert asked == [('Apple', 'iPhone 12'), ('Apple', 'iPhone 14 Pro'), ('FUJIFILM', 'X-T3')]
    seen = [p for p in vocab.cameras if p != ('FUJIFILM', 'X-T3')]
    r = parsed('my Fuji', qs.Vocabulary(vocab.names, seen, meaning))
    assert r.chips == ()
    assert r.words == ('Fuji',)


def _everyday_cameras() -> qs.Vocabulary:
    base = vocabulary()
    cams = [*base.cameras, ('Google', 'Pixel 7'), ('samsung', 'Galaxy S21')]
    classes = {
        **base.names['class'],
        'apple': [read('class', 'apple', 'apple', class_name=['apple'])],
    }
    return vocabulary(cameras=cams, names={**base.names, 'class': classes})


def test_an_everyday_word_that_is_also_a_camera_is_the_object_unless_a_camera_cue_stands_by_it():
    vocab = _everyday_cameras()
    r = parsed('apple picking last autumn', vocab)
    assert [c.kind for c in r.chips] == ['class', 'date']
    assert r.chips[0].chip_id == 'class:apple'
    assert [a.chip_id for a in r.chips[0].alternatives] == [
        'camera-make:apple'
    ]  # beside, not first
    assert parsed('galaxy photos', vocab).chips == ()
    r = parsed('pixel art', vocab)
    assert r.chips == ()
    assert r.words == ('pixel', 'art')


def test_a_cue_or_a_model_word_makes_an_everyday_camera_word_a_camera():
    vocab = _everyday_cameras()
    assert parsed('my pixel', vocab).chips[0].chip_id == 'camera:pixel'
    assert parsed('shot on apple', vocab).chips[0].chip_id == 'camera-make:apple'
    assert parsed('pixel 7', vocab).chips[0].chip_id == 'camera:pixel 7'
    assert parsed('galaxy s21', vocab).chips[0].chip_id == 'camera:galaxy s21'
    picked = parsed('apple', vocab, pick=['camera-make:apple'])
    assert picked.chips[0].chip_id == 'camera-make:apple'  # the person chose it


def test_photos_after_an_everyday_word_make_is_a_camera_cue():
    # w9 H003 "apple photos taken in Venice": the sets read "<make> photos" as the camera
    vocab = _everyday_cameras()
    r = parsed('apple photos taken in Paris', vocab, pick=['place:locality:1'])
    assert r.chips[0].chip_id == 'camera-make:apple'
    assert [a.chip_id for a in r.chips[0].alternatives] == ['class:apple']
    assert parsed('apple pictures', vocab).chips[0].chip_id == 'camera-make:apple'
    # a model word that is an everyday word stays a word ("galaxy photos" are of the sky)
    assert parsed('galaxy photos', vocab).chips == ()
    assert parsed('apple picking last autumn', vocab).chips[0].chip_id == 'class:apple'


def test_a_model_reads_the_sentence_as_typed_without_the_names_the_parser_resolved():
    # the translator of a search in another language: a resolved person, place or date never reaches it,
    # while the little words and the words of a class or meaning stay, so it translates a sentence (w9 R4)
    text = 'Anna with a cat at the beach in Italy last summer'
    assert qs.words_for_model(text, parsed(text)) == 'with a cat at the beach'
    dropped = parsed(text, drop=['person:p-anna'])
    assert qs.words_for_model(text, dropped) == 'Anna with a cat at the beach'
    assert qs.words_for_model('Anna in Italy', parsed('Anna in Italy')) is None
    either = 'Anna or Ben at the beach'
    assert qs.words_for_model(either, parsed(either)) == 'at the beach'


def test_a_model_reads_the_sentence_with_its_punctuation_cut_only_where_a_chip_was():
    # run RQ4 measured whole captions with their punctuation; a clause mark is the only break in Chinese
    zh = qs.load_words('zh')
    zh_ctx = qs.Context(TODAY, zh, southern=False, first_year=1998)
    zh_vocab = vocabulary(
        names={
            'keyword': names(
                'keyword', ('海滩', read('keyword', '海滩', '海滩', 5, keyword=['海滩']))
            ),
            'place': names(
                'place', ('巴黎', read('place', 'locality:1', '巴黎', 9, place=['locality:1']))
            ),
        }
    )
    text = '海滩上有一个人站着，天空很蓝。'
    assert qs.words_for_model(text, parsed(text, zh_vocab, zh_ctx)) == '上有一个人站着，天空很蓝。'
    # a clause mark left dangling where a name was cut goes with it
    text = '巴黎，有很多人'
    assert qs.words_for_model(text, parsed(text, zh_vocab, zh_ctx)) == '有很多人'

    ana = vocabulary(
        names={
            'person': names('person', ('ana', read('person', 'p-ana', 'Ana', 3, person=['p-ana'])))
        }
    )
    es = qs.Context(TODAY, qs.load_words('es'), southern=False, first_year=1998)
    text = 'Ana cenando en el jardín, con una taza.'
    assert qs.words_for_model(text, parsed(text, ana, es)) == 'cenando en el jardín, con una taza.'

    # punctuation between words that stay stays; what dangles after a cut at either end goes
    text = 'Anna, a cat at the beach, in Italy'
    assert qs.words_for_model(text, parsed(text)) == 'a cat at the beach'


def test_a_name_cut_from_the_middle_leaves_the_words_around_it_apart():
    text = 'a cat with Anna at the beach'
    assert qs.words_for_model(text, parsed(text)) == 'a cat at the beach'
    zh = qs.load_words('zh')
    zh_ctx = qs.Context(TODAY, zh, southern=False, first_year=1998)
    zh_vocab = vocabulary(
        names={
            'place': names(
                'place', ('巴黎', read('place', 'locality:1', '巴黎', 9, place=['locality:1']))
            )
        }
    )
    # no space is put between two ideographs
    assert qs.words_for_model('有巴黎人', parsed('有巴黎人', zh_vocab, zh_ctx)) == '有人'


def test_a_sentence_with_no_name_chip_goes_to_a_model_unchanged_but_for_trimming():
    text = '  A cat,  on the beach. "Fun".  '
    assert qs.words_for_model(text, parsed(text)) == 'A cat, on the beach. "Fun".'


# ------------------------------------------------------------------ or, not, without


def test_or_between_places_makes_two_chips_and_takes_the_or():
    r = parsed('Italy or France')
    assert shape(r) == [('place', 'place:country:IT'), ('place', 'place:country:FR')]
    assert r.words == ()


def test_or_between_people_is_one_person_any_chip():
    r = parsed('Anna or Ben')
    chip = r.chips[0]
    assert (chip.kind, chip.chip_id) == ('person', 'person:p-anna,p-ben')
    assert chip.terms == {'person_any': ['p-anna', 'p-ben']}
    assert r.words == ()


def test_or_between_classes_is_one_rule_chip_with_one_merged_condition():
    r = parsed('cats or dogs')
    chip = r.chips[0]
    assert chip.kind == 'rule'
    assert chip.rule == {
        'match': 'any',
        'rules': [{'field': 'class_name', 'op': 'contains_any', 'value': ['cat', 'dog']}],
    }
    assert chip.chip_id.startswith('rule:')
    assert len(chip.chip_id) == len('rule:') + 12
    assert chip.typed == 'cats or dogs'
    assert r.words == ()


def test_the_rule_chip_filter_is_the_canonical_json_of_the_rule():
    chip = parsed('cats or dogs').chips[0]
    assert chip.terms == {
        'rule': '{"match":"any","rules":[{"field":"class_name","op":"contains_any","value":["cat","dog"]}]}'
    }


def test_not_and_without_make_a_none_rule():
    r = parsed('Italy without Anna')
    assert [c.kind for c in r.chips] == ['place', 'rule']
    assert r.chips[1].rule == {
        'match': 'none',
        'rules': [{'field': 'person', 'op': 'contains_any', 'value': ['p-anna']}],
    }
    assert r.chips[1].typed == 'without Anna'
    assert r.words == ()
    assert parsed('not dogs').chips[0].rule['match'] == 'none'
    assert parsed('without crowds').words == ('without', 'crowds')


def test_or_over_a_meaning_is_not_built_and_the_words_stay():
    # a meaning is refused in a rule (a smart album's rules hold none)
    r = parsed('dogs or beach day')
    assert r.chips == ()
    assert r.words == ('dogs', 'or', 'beach', 'day')
    r = parsed('not at the beach day')
    assert r.chips == ()
    assert r.words == ('not', 'beach', 'day')


def test_or_between_a_keyword_and_an_album_is_one_any_rule_over_both_fields():
    # H026 of the sentence kit: "market or garden on 5 June 2018", a keyword and an album
    garden = read('album', 'a-garden', 'Garden', 9, album='a-garden')
    market = read('keyword', 'market', 'market', 12, keyword=['market'])
    vocab = vocabulary(
        names={
            **vocabulary().names,
            'album': names('album', ('garden', garden)),
            'keyword': names('keyword', ('market', market)),
        }
    )
    r = parsed('market or garden on 5 June 2018', vocab)
    assert sorted(c.kind for c in r.chips) == ['date', 'rule']
    rule = next(c for c in r.chips if c.kind == 'rule')
    assert rule.rule == {
        'match': 'any',
        'rules': [
            {'field': 'keyword', 'op': 'contains_any', 'value': ['market']},
            {'field': 'album', 'op': 'in', 'value': ['a-garden']},
        ],
    }
    assert rule.typed == 'market or garden'
    assert r.words == ()


def test_not_before_an_album_is_a_none_rule_and_never_a_positive_chip():
    r = parsed('Anna not in the Wedding album', album_vocabulary())
    assert [c.kind for c in r.chips] == ['person', 'rule']
    assert r.chips[1].rule == {
        'match': 'none',
        'rules': [{'field': 'album', 'op': 'in', 'value': ['a-wed']}],
    }
    assert 'album:a-wed' not in [c.chip_id for c in r.chips]
    r = parsed('wedding or pizza', album_vocabulary())  # an album or a keyword
    assert [c.kind for c in r.chips] == ['rule']
    assert r.words == ()


def test_a_part_a_not_precedes_is_never_a_flat_chip():
    cases = {
        'Anna not in the Wedding album': 'album:a-wed',
        'not pizza': 'keyword:pizza',
        'not Italy': 'place:country:IT',
        'Italy without Anna': 'person:p-anna',
        'Anna without my Fuji': 'camera-make:fujifilm',
    }
    for text, negated in cases.items():
        flat = [c.chip_id for c in parsed(text, album_vocabulary()).chips if c.kind != 'rule']
        assert negated not in flat, text


def test_every_rule_this_builds_is_one_the_rule_validator_takes():
    from src.db.queries.library_filter import rule_fields
    from src.domain.library_rules import validate_rule

    cases = ('cats or dogs', 'dogs or Italy', 'not Italy', 'without 2019', 'cats or my Fuji')
    checked = 0
    for text in (*cases, 'wedding or pizza', 'Anna not in the Wedding album'):
        for chip in parsed(text, album_vocabulary()).chips:
            if chip.rule is not None:
                validate_rule(chip.rule, rule_fields(), kind='smart_album')
                checked += 1
    assert checked


def test_a_removed_rule_chip_puts_all_its_words_back():
    chip_id = parsed('cats or dogs').chips[0].chip_id
    r = parsed('cats or dogs', drop=[chip_id])
    assert r.chips == ()
    assert r.words == ('cats', 'or', 'dogs')  # the connector is a word too, never lost


def test_a_removed_not_or_or_chip_keeps_its_connecting_word():
    rule = parsed('not pizza').chips[0].chip_id
    assert parsed('not pizza', drop=[rule]).words == ('not', 'pizza')
    anyone = parsed('Anna or Ben').chips[0].chip_id
    assert parsed('Anna or Ben', drop=[anyone]).words == ('Anna', 'or', 'Ben')
    r = parsed('Italy or France', drop=['place:country:IT'])
    assert shape(r) == [('place', 'place:country:FR')]
    assert r.chips[0].typed == 'or France'
    assert r.words == ('Italy',)


# ------------------------------------------------------------------ albums, dates twice, plurals


def test_the_album_beats_the_season_and_the_year_inside_it_and_a_second_album_is_beside_it():
    r = parsed('Best of 2019 and summer in rome')
    assert shape(r) == [('album', 'album:a-best')]
    assert [a.chip_id for a in r.chips[0].alternatives] == ['album:a-rome']
    assert r.words == ()


def test_a_second_date_is_an_alternative_and_its_or_is_taken():
    r = parsed('2019 or 2020')
    assert shape(r) == [('date', 'date:2019-01-01..2019-12-31')]
    assert [a.chip_id for a in r.chips[0].alternatives] == ['date:2020-01-01..2020-12-31']
    assert r.words == ()


def test_plural_class_and_a_meaning_whose_words_stay_in_the_words():
    assert shape(parsed('dogs')) == [('class', 'class:dog')]
    r = parsed('beach day')
    assert shape(r) == [('meaning', 'meaning:beach_day')]
    assert r.chips[0].terms == {}
    assert r.words == ('beach', 'day')


def test_a_word_in_two_runs_is_taken_once_longest_first():
    r = parsed('Tina Fey and Paris')
    assert [c.chip_id for c in r.chips] == ['person:p-tina', 'person:p-paris']
    assert parsed('summer in rome').chips[0].chip_id == 'album:a-rome'


# ------------------------------------------------------------------ dates


@pytest.mark.parametrize(
    ('text', 'want'),
    [
        ('2019', '2019-01-01..2019-12-31'),
        ('June 2018', '2018-06-01..2018-06-30'),
        ('December 2019', '2019-12-01..2019-12-31'),
        ('in March', '2026-03-01..2026-03-31'),
        ('in August', '2025-08-01..2025-08-31'),  # the latest August that has started
        ('in July', '2026-07-01..2026-07-31'),
        ('5 June 2018', '2018-06-05..2018-06-05'),
        ('june 5th 2018', '2018-06-05..2018-06-05'),
        ('summer 2019', '2019-06-01..2019-08-31'),
        ('winter 2021', '2021-12-01..2022-02-28'),
        ('last winter', '2025-12-01..2026-02-28'),
        ('this summer', '2026-06-01..2026-08-31'),
        ('yesterday', '2026-07-14..2026-07-14'),
        ('2 days ago', '2026-07-13..2026-07-13'),
        ('last week', '2026-07-06..2026-07-12'),
        ('3 weeks ago', '2026-06-22..2026-06-28'),
        ('last weekend', '2026-07-11..2026-07-12'),
        ('last month', '2026-06-01..2026-06-30'),
        ('2 months ago', '2026-05-01..2026-05-31'),
        ('last year', '2025-01-01..2025-12-31'),
        ('2 years ago', '2024-01-01..2024-12-31'),
    ],
)
def test_date_phrases(text, want):
    assert shape(parsed(text)) == [('date', f'date:{want}')]


def test_last_weekend_on_a_monday_is_the_weekend_just_gone():
    monday = qs.Context(dt.date(2026, 7, 13), WORDS, first_year=1998)
    assert shape(parsed('last weekend', ctx=monday)) == [('date', 'date:2026-07-11..2026-07-12')]


def test_a_date_chip_holds_its_span_as_filter_terms():
    chip = parsed('June 2018').chips[0]
    assert chip.terms == {'taken_from': '2018-06-01', 'taken_to': '2018-06-30'}


def test_may_the_verb_is_not_a_month():
    assert parsed('photos I may take').chips == ()
    assert shape(parsed('in May')) == [('date', 'date:2026-05-01..2026-05-31')]


@pytest.mark.parametrize('text', ['1984', '2030', '2,000 photos', '1800', '12345'])
def test_a_number_that_is_not_a_plausible_year_is_a_word(text):
    r = parsed(text)
    assert r.chips == ()
    assert r.words


def test_the_relative_base_is_the_library_day():
    later = qs.Context(dt.date(2027, 1, 4), WORDS, first_year=1998)  # a Monday
    assert shape(parsed('last week', ctx=later)) == [('date', 'date:2026-12-28..2027-01-03')]
    assert shape(parsed('last year', ctx=later)) == [('date', 'date:2026-01-01..2026-12-31')]


# ------------------------------------------------------------------ dateparser: the rest


@pytest.mark.parametrize(
    ('phrase', 'ok'),
    [
        ('may', False),
        ('now', False),
        ('2 weeks', True),
        ('next tuesday', True),
        ('sat', False),
        ('march 3', True),
        ('at 5pm', False),
        ('this morning', False),
        ('night in 2021', False),
    ],
)
def test_dateparser_confidence_filter(phrase, ok):
    assert qs.accept_phrase(phrase, WORDS) is ok


def test_dateparser_finds_a_phrase_our_rules_do_not_have(real_dates):
    assert parsed('Anna tuesday').chips[0].kind == 'person'  # a bare weekday is not enough
    r = parsed('Anna last tuesday')
    assert shape(r)[0] == ('person', 'person:p-anna')
    assert shape(r)[1][0] == 'date'


def test_dateparser_phrase_is_trimmed_of_little_words_and_takes_the_period_of_it(real_dates):
    r = parsed('Anna dec 25 with the Fuji')
    assert shape(r) == [
        ('person', 'person:p-anna'),
        ('date', 'date:2025-12-25..2025-12-25'),
        ('camera', 'camera-make:fujifilm'),
    ]
    assert r.words == ()
    assert qs.dateparser_dates('two weeks ago', CTX) == [
        ('two weeks ago', dt.date(2026, 6, 29), dt.date(2026, 7, 5))
    ]


def test_dateparser_time_of_day_and_the_future_are_refused(real_dates):
    assert parsed('dinner at 5pm').chips == ()
    assert [c.kind for c in parsed('Anna next tuesday').chips] == [
        'person'
    ]  # after the library day


# ------------------------------------------------------------------ the property


def _accounted(text: str, r: qs.Parsed) -> None:
    """Every word of ``text`` but the little ones is in a chip's typed words or in the leftover words,
    ``or``, ``not`` and ``without`` included."""
    bag = [t.word for chip in r.chips for t in qs.split(chip.typed)]
    bag += [t.word for t in qs.split(' '.join(r.words))]
    for token in qs.split(text):
        if token.word in WORDS.little:
            continue
        assert token.word in bag, (text, token.word, r)
        bag.remove(token.word)


def test_every_word_of_200_generated_sentences_is_in_a_chip_or_in_the_words():
    pool = [
        *WORDS.little,
        *('or', 'not', 'without', 'anna', 'ben', 'paris', 'italy', 'france', 'cats', 'dogs'),
        *('pizza', 'garden', 'fuji', 'iphone', 'canon', 'last', 'summer', 'year', 'week', 'ago'),
        *('2019', '2020', 'june', 'yesterday', 'beach', 'day', 'zebra', 'quay', 'may', '3'),
        *('summer', 'in', 'rome', 'best', 'of', 'snow', 'tina', 'fey', 'eos', 'r5', 'x', 't3'),
    ]
    rng = random.Random(10)
    for _ in range(200):
        words = [rng.choice(pool) for _ in range(rng.randint(1, 14))]
        text = ' '.join(words)
        r = parsed(text)
        _accounted(text, r)
        for chip in r.chips:
            _accounted(text, parsed(text, drop=[chip.chip_id]))


# ------------------------------------------------------------------ the live c10 library's findings


def _with_names(**kinds: dict[str, list[qs.Reading]]) -> qs.Vocabulary:
    base = vocabulary()
    return vocabulary(names={**base.names, **kinds})


def _keyword(name: str, photos: int) -> tuple[str, qs.Reading]:
    return name.lower(), read('keyword', name, name, photos, keyword=[name])


def test_a_function_word_is_never_a_chip_even_when_a_keyword_has_its_name():
    # the live library holds the file keyword "or" on 22 photos: "market or garden" made it a chip
    vocab = _with_names(
        keyword=names('keyword', _keyword('or', 22), _keyword('night', 28), _keyword('friends', 12))
    )
    r = parsed('night or friends photos', vocab)
    assert [c.shape for c in r.chips] == ['rule_any']
    assert r.words == ()
    assert 'keyword:or' not in [c.chip_id for c in parsed('market or garden', vocab).chips]


def test_every_little_word_of_the_language_file_is_a_function_word():
    vocab = _with_names(keyword=names('keyword', *(_keyword(w, 9) for w in ('at', 'on', 'the'))))
    assert parsed('at on the', vocab).chips == ()


def test_a_keyword_on_a_few_photos_is_a_word_not_a_chip():
    # the live library holds 566 file keywords, about 50 of them ordinary words on 1 to 3 photos
    # ("blue", "park", "bench"); the text search reads keywords too, so the word loses nothing
    vocab = _with_names(
        keyword=names('keyword', _keyword('blue', 1), _keyword('park', 3), _keyword('garden', 5))
    )
    r = parsed('blue park garden', vocab)
    assert shape(r) == [('keyword', 'keyword:garden')]
    assert r.words == ('blue', 'park')


def test_a_thin_keyword_leaves_the_span_to_the_class_of_the_same_name():
    vocab = _with_names(
        keyword=names('keyword', _keyword('bench', 2)),
        **{
            'class': names(
                'class', ('bench', read('class', 'bench', 'bench', class_name=['bench']))
            )
        },
    )
    chip = parsed('bench on Brandtow Strasse', vocab).chips[0]
    assert (chip.chip_id, chip.alternatives) == ('class:bench', ())


def test_a_keyword_on_enough_photos_still_outranks_the_class_of_the_same_name():
    vocab = _with_names(
        keyword=names('keyword', _keyword('Cat', 26)),
        **{'class': names('class', ('cat', read('class', 'cat', 'cat', class_name=['cat'])))},
    )
    assert parsed('cat', vocab).chips[0].chip_id == 'keyword:Cat'


def test_a_thin_exact_keyword_does_not_hide_the_singular_one_with_the_photos():
    # "cats" is a keyword on 1 photo, "Cat" on 26
    vocab = _with_names(keyword=names('keyword', _keyword('cats', 1), _keyword('cat', 26)))
    assert parsed('cats taken last winter', vocab).chips[0].chip_id == 'keyword:cat'


def _galaxy() -> qs.Vocabulary:
    return vocabulary(cameras=[('SAMSUNG', 'Galaxy S21'), ('Apple', 'iPhone 12')])


def test_a_camera_that_is_an_everyday_word_reads_after_on_a_or_with_a():
    # "Prague with a Galaxy", "donut on a Galaxy": the cue words of the live sets
    for text in (
        'Anna with a Galaxy',
        'Anna on a Galaxy',
        'Anna using a Galaxy',
        'Anna using Galaxy',
    ):
        assert 'camera:galaxy' in [c.chip_id for c in parsed(text, _galaxy()).chips], text


def test_the_everyday_word_without_a_camera_cue_stays_a_word():
    for text in ('galaxy photos', 'Anna and a galaxy', 'the Milky Way galaxy'):
        assert 'camera:galaxy' not in [c.chip_id for c in parsed(text, _galaxy()).chips], text


# ------------------------------------------------------------------ names do not vote for a language


def test_a_held_proper_name_is_taken_out_of_the_text_whose_language_is_asked():
    # "Xiaomi shots of Ben" was read as German: the two names voted
    vocab = vocabulary(cameras=[('Xiaomi', 'Mi 11')])
    assert qs.without_names('Xiaomi shots of Ben', vocab, CTX) == 'shots of'
    assert qs.without_names('Anna en la playa en Italy', vocab, CTX) == 'en la playa en'


def test_a_word_typed_without_a_capital_is_no_proper_name():
    vocab = vocabulary()
    assert qs.without_names('ben at the beach', vocab, CTX) == 'ben at the beach'
    assert qs.without_names('Ben Anna', vocab, CTX) == ''
    assert qs.without_names('Ben at the beach', vocab, CTX) == 'at the beach'


def test_an_everyday_word_camera_and_a_keyword_are_no_proper_name():
    vocab = vocabulary(cameras=[('SAMSUNG', 'Galaxy S21')])
    assert qs.without_names('Galaxy Pizza Garden', vocab, CTX) == 'Galaxy Pizza Garden'


# ------------------------------------------------------------------ offered chips and the search text


def test_a_class_chip_is_offered_not_applied_and_its_words_stay_in_the_search_text():
    # w9 replay of the COCO captions: a class chip excluded the photo the caption names in 30 of 124
    # cases, so the person turns it on; until then it is a suggestion and the ranking carries "cats"
    text = 'cats on the beach'
    r = parsed(text)
    assert shape(r) == [('class', 'class:cat')]
    assert [c.applied for c in r.chips] == [False]
    assert qs.merge_terms(r.chips) == {}
    assert qs.search_text(text, r) == text


def test_a_keyword_is_offered_while_the_place_and_the_date_are_applied():
    text = 'pizza in Italy 2019'
    r = parsed(text)
    assert [(c.kind, c.applied) for c in r.chips] == [
        ('keyword', False),
        ('place', True),
        ('date', True),
    ]
    assert qs.merge_terms(r.chips) == {
        'place': ['country:IT'],
        'taken_from': '2019-01-01',
        'taken_to': '2019-12-31',
    }
    assert qs.search_text(text, r) == 'pizza'


def test_the_search_text_loses_the_typed_words_of_applied_chips_only():
    text = 'Anna with a cat at the beach in Italy last summer'
    r = parsed(text)
    assert [(c.kind, c.applied) for c in r.chips] == [
        ('person', True),
        ('class', False),
        ('place', True),
        ('date', True),
    ]
    assert qs.search_text(text, r) == 'with a cat at the beach'
    assert qs.search_text('Anna in Italy', parsed('Anna in Italy')) is None
    assert qs.search_text('Anna or Ben at the beach', parsed('Anna or Ben at the beach')) == (
        'at the beach'
    )


def test_a_dropped_chip_gives_its_words_back_to_the_search_text():
    text = 'Anna in Italy'
    assert qs.search_text(text, parsed(text, drop=['place:country:IT'])) == 'in Italy'


def test_nothing_applied_searches_the_sentence_as_typed():
    text = '  a "red door" in the dusk '
    assert qs.search_text(text, parsed(text)) == 'a "red door" in the dusk'


def test_applying_an_offered_chip_filters_by_it_and_takes_its_words_out_of_the_search_text():
    text = 'cats on the beach'
    r = parsed(text, apply=['class:cat'])
    assert [c.applied for c in r.chips] == [True]
    assert qs.merge_terms(r.chips) == {'class_name': ['cat']}
    assert qs.search_text(text, r) == 'on the beach'
    kept = parsed('pizza in Italy', apply=['keyword:pizza'])
    assert qs.merge_terms(kept.chips) == {'keyword': ['pizza'], 'place': ['country:IT']}


def test_an_apply_of_a_chip_this_sentence_does_not_offer_is_ignored():
    text = 'cats in Italy'
    # an unknown id and a chip that is already applied change nothing
    assert parsed(text, apply=['class:unicorn', 'place:country:IT']) == parsed(text)
    dropped = parsed(text, drop=['class:cat'])
    assert parsed(text, drop=['class:cat'], apply=['class:cat']) == dropped


def test_a_rule_of_classes_is_offered_and_a_rule_with_a_person_is_applied():
    text = 'cats or dogs'
    r = parsed(text)
    (chip,) = r.chips
    assert (chip.kind, chip.applied) == ('rule', False)
    assert 'rule' in chip.terms  # the chip still holds its rule
    assert qs.merge_terms(r.chips) == {}
    assert qs.search_text(text, r) == text
    turned = parsed(text, apply=[chip.chip_id])
    assert qs.merge_terms(turned.chips) == {'rule': chip.terms['rule']}
    assert qs.search_text(text, turned) is None
    mixed = parsed('Anna or dogs')
    assert [(c.kind, c.applied) for c in mixed.chips] == [('rule', True)]


def test_a_meaning_chip_is_never_applied_and_keeps_its_words():
    text = 'a beach day'
    r = parsed(text)
    assert [(c.kind, c.applied) for c in r.chips] == [('meaning', False)]
    chip_id = r.chips[0].chip_id
    again = parsed(text, apply=[chip_id])
    assert [c.applied for c in again.chips] == [False]
    assert qs.merge_terms(again.chips) == {}
    assert qs.search_text(text, again) == text


def test_a_negation_stays_applied_because_a_text_embedding_cannot_exclude():
    # a CLIP query "without dogs" ranks dogs higher, so what the person excluded must filter
    text = 'beach without dogs'
    r = parsed(text)
    (chip,) = r.chips
    assert (chip.shape, chip.applied) == ('rule_none', True)
    assert qs.merge_terms(r.chips) == {'rule': chip.terms['rule']}
    assert qs.search_text(text, r) == 'beach'
    # the any-of of positive classes stays offered, its negation is applied
    assert [(c.shape, c.applied) for c in parsed('cats or dogs').chips] == [('rule_any', False)]
    assert [(c.shape, c.applied) for c in parsed('not cats or dogs').chips] == [('rule_none', True)]
