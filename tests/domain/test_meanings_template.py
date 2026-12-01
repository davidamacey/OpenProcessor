"""The shipped set of meanings (``examples/meanings/default.json``).

Source of the numbers of the event kinds and of mountains: run R8's per-word thresholds for PE
(``artifacts_local/research/R8/arm_a_pe_core_l14_336.json``, key ``thresholds``) and, for MobileCLIP2-S2 version 2,
the lane P5 measurement M1 through the product API ``/embed/*`` of a stack with ``OP_CORE_ENCODER=mobileclip``
(``artifacts_local/research/P5/arm_b_mobileclip2_s2_bench.json``, 26 Nov 2026; version 1's R8 numbers are retired),
both over R8's vocabulary (``scripts/research/title_model/scene_vocabulary.json``, ``words[].phrases``).
The pairs below are copied from those files; the build never reads them. Run R9 was not run: a meaning
whose name is not a word of that vocabulary has no number of its own and is judged by the encoder's phrase
floor. A group-mode meaning's group number is the word's number as well: it was not measured for groups.

The numbers of snow, sunset, forest, water and pets are not R8's: they were measured on the meaning's
whole phrase set as the product applies it (``scripts/bench/library_eval_meaning_threshold.py``, reports in
``artifacts_local/research/meanings_2026-11-26/``). A one-phrase word number lets false matches in for a meaning
that applies the best of several phrases. Snow and pets carry a number for each encoder (measured 2026-11-27 on the
``/embed`` vectors of each install, held-out precision at least 0.95 on both halves); sunset, forest and water
carry a PE number only until the same tool has measured them on a MobileCLIP library: they use its phrase floor.

Fireworks carries RQ7's fitted cut for each encoder (``artifacts_local/research/ch10_RQ7/report.json``, key
``fitted_threshold`` of the fireworks rows; ``docs/research/event_meanings_thresholds.md``, Part E, rounds them
to 0.1740 and 0.2045). The other event meanings keep the phrase floor.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.domain.meanings import Limits
from src.domain.search_floor import phrase_floor
from src.schemas.curation.meaning_set import MAX_PHRASE_CHARS, MeaningEntry
from src.services.library.meanings import document, template


PE, MOBILE = 'pe_core_l14_336@1', 'mobileclip2_s2@2'

NAMES = {
    'event_kind': [
        'hiking', 'beach_day', 'winter_sport', 'dinner', 'concert', 'birthday', 'wedding',
        'graduation', 'christmas', 'fireworks', 'festival', 'picnic', 'camping', 'cycling',
        'swimming', 'party', 'sports_match', 'sightseeing',
    ],
    'theme': ['snow', 'sunset', 'food', 'mountains', 'forest', 'water'],
    'utility': ['screenshot', 'receipt', 'document', 'whiteboard', 'slide'],
    'setting': ['city', 'nature', 'indoor', 'pets'],
}  # fmt: skip

# name -> (R8 word, R8 phrase, PE number, MobileCLIP v2 number); a MobileCLIP number of None: not shipped
MEASURED = {
    'snow': ('snow', 'a photo of a snowy landscape', 0.175, 0.22),
    'pets': ('pet', 'a photo of a pet dog or cat at home', 0.121, 0.1452),
    'sunset': ('sunset', 'a photo of a sunset over the horizon', 0.20, None),
    'forest': ('forest', 'a photo of a forest with tall trees', 0.20, None),
    'mountains': ('mountain', 'a photo of mountains', 0.1797822117805481, 0.24775052070617676),
    'hiking': (
        'hiking', 'a photo of people hiking on a trail', 0.20213092863559723, 0.2416216880083084,
    ),
    'camping': ('camping', 'a photo of a camping tent', 0.14475689828395844, 0.23012369871139526),
    'cycling': ('cycling', 'a photo of people cycling', 0.1698397994041443, 0.21423077583312988),
    'concert': (
        'concert', 'a photo of a live concert on a stage', 0.16023114323616028,
        0.23546911776065826,
    ),
    'wedding': ('wedding', 'a photo of a wedding', 0.20116311311721802, 0.2612541913986206),
    'birthday': (
        'birthday', 'a photo of a birthday cake with candles', 0.1954215168952942,
        0.26871615648269653,
    ),
}  # fmt: skip

# RQ7 Part E: name -> (PE cut, MobileCLIP cut), one number for the photo and the group
RQ7_EVENT = {'fireworks': (0.1740427166223526, 0.20453666150569916)}
# RQ7 measured these seven and kept the phrase floor; four more were not measurable on public data
RQ7_FLOOR_KEPT = (
    'beach_day', 'christmas', 'dinner', 'festival', 'graduation', 'party', 'swimming',
    'picnic', 'sightseeing', 'sports_match', 'winter_sport',
)  # fmt: skip
BASE = '3bb156783'  # int/ch9 as last merged into int/ch10 (the chapter 8 utility keep-out refit included); move it when a merge from int/ch9 changes the file
DEFAULT_JSON = 'examples/meanings/default.json'

# measured on the whole phrase set as the product applies it, PE only (MobileCLIP uses the phrase floor)
PE_ONLY_MEASURED = {'water': 0.20}

SCREENSHOT_MOBILE_PHOTO = (
    0.25  # precision 0.95 on both halves of the labelled photos, 25/26 held out
)
SCREENSHOT_MOBILE_KEEP_OUT = 0.178  # recall 0.98 of the screenshots of the tuning half
# name -> (photo, keep_out) measured on the labelled utility photos, MobileCLIP2-S2 version 2
UTILITY_MOBILE = {
    'receipt': (0.2447, 0.229),  # photo: the phrase floor, no cosine reached precision 0.95
    'document': (0.29, 0.167),
    'whiteboard': (
        0.33,
        None,
    ),  # keep-out at recall 0.98 (0.0623) would keep out 71 % of other photos
}
SCREENSHOT_CONTRAST = [
    'a photo of a desk with a computer',
    'a photo of a room with a TV',
    'a hand holding a phone',
]

SNOW_PHRASES = [
    'a photo of a snowy landscape',
    'snow covering trees and the ground in winter',
    'people skiing or snowboarding on a snowy slope',
]


@pytest.fixture(scope='module')
def body():
    return template.shipped()


def _by_name(body):
    return {m.name: m for m in body.meanings}


def test_the_file_fits_the_body_model_and_holds_the_33_names_of_the_table(body) -> None:
    held = {(m.kind, m.name) for m in body.meanings}
    wanted = {(kind, name) for kind, names in NAMES.items() for name in names}
    assert len(body.meanings) == 33
    assert held == wanted


def test_every_kind_has_a_heading_and_every_meaning_an_english_label(body) -> None:
    assert set(body.group_labels) == set(NAMES)
    assert all(m.labels['en'] for m in body.meanings)


def test_no_phrase_is_longer_than_the_limit_and_each_meaning_has_two_to_five(body) -> None:
    for m in body.meanings:
        assert 2 <= len(m.phrases) <= 5, m.name
        assert all(len(p) <= MAX_PHRASE_CHARS for p in m.phrases), m.name


@pytest.mark.parametrize('name', sorted(MEASURED))
def test_a_meaning_named_like_an_r8_word_has_r8s_number_for_each_encoder(body, name: str) -> None:
    _word, phrase, pe, mobile = MEASURED[name]
    entry = _by_name(body)[name]
    assert set(entry.thresholds) == ({PE, MOBILE} if mobile is not None else {PE})
    for key, number in ((PE, pe), (MOBILE, mobile)):
        if number is None:
            continue
        got = entry.thresholds[key]
        assert got.photo == number
        # not measured for groups: the group number of a group-mode meaning is the photo number
        assert got.group == (number if entry.mode == 'group' else None)
    assert entry.phrases[0] == phrase


def test_snow_has_no_phrase_that_scores_streets_and_roads(body) -> None:
    assert _by_name(body)['snow'].phrases == SNOW_PHRASES


@pytest.mark.parametrize('name', sorted(PE_ONLY_MEASURED))
def test_water_carries_a_pe_number_measured_on_its_phrase_set(body, name: str) -> None:
    entry = _by_name(body)[name]
    assert set(entry.thresholds) == {PE}
    assert entry.thresholds[PE].photo == PE_ONLY_MEASURED[name]
    assert entry.thresholds[PE].group is None


UTILITY_PE_THRESHOLD = (
    0.1665  # utility-eval/1 on COCO val2017 + utility photos, held-out half, precision >= 0.90
)


def test_the_utility_meanings_carry_the_measured_pe_threshold_and_all_but_slides_a_mobileclip_one(
    body,
) -> None:
    for name in NAMES['utility']:
        entry = _by_name(body)[name]
        assert set(entry.thresholds) == ({PE} if name == 'slide' else {PE, MOBILE}), name
        assert entry.thresholds[PE].photo == UTILITY_PE_THRESHOLD
        assert entry.thresholds[PE].group is None


@pytest.mark.parametrize(
    ('name', 'photo', 'keep_out'), [(n, *v) for n, v in sorted(UTILITY_MOBILE.items())]
)
def test_receipts_documents_and_whiteboards_carry_their_measured_mobileclip_numbers(
    body, name: str, photo: float, keep_out: float | None
) -> None:
    got = _by_name(body)[name].thresholds[MOBILE]
    assert (got.photo, got.keep_out) == (photo, keep_out)
    # a whiteboard has no keep-out: no cosine holds its photos without keeping out most others
    assert keep_out is None or keep_out <= photo


# name -> (keep_out, text gate) on PE: the refit of 2026-12-01 (per-meaning limits fitted at recall 0.98 on the
# tuning half of the chapter 7 truth, a band only for photos with at least 1 % of their frame in text);
# a meaning with None has no band (it stays caught by its own photo threshold and the other bands)
UTILITY_PE_KEEP_OUT = {
    'screenshot': (0.1205, 0.01),
    'slide': (0.13, 0.01),
    'receipt': (0.165, 0.01),
    'document': (None, None),
    'whiteboard': (None, None),
}


@pytest.mark.parametrize(('name', 'limits'), sorted(UTILITY_PE_KEEP_OUT.items()))
def test_the_pe_keep_out_limits_are_per_meaning_and_gated_by_text(
    body, name: str, limits: tuple[float | None, float | None]
) -> None:
    got = _by_name(body)[name].thresholds[PE]
    assert (got.keep_out, got.keep_out_text_min) == limits
    resolved = document.limits_for(body, PE)[name]
    assert resolved is not None
    assert (resolved.keep_out, resolved.keep_out_text_min) == limits
    assert limits[0] is None or limits[0] <= got.photo


def test_mobileclip_keeps_its_keep_out_limits_and_has_no_text_gate(body) -> None:
    expected = {
        **{n: v[1] for n, v in UTILITY_MOBILE.items()},
        'screenshot': SCREENSHOT_MOBILE_KEEP_OUT,
    }
    for name in NAMES['utility']:
        got = _by_name(body)[name].thresholds.get(MOBILE)
        if name == 'slide':
            assert got is None
        else:
            assert got is not None
            assert (got.keep_out, got.keep_out_text_min) == (expected[name], None), name


def test_screenshots_on_mobileclip_list_above_a_measured_cosine_and_keep_out_below_it(body) -> None:
    entry = _by_name(body)['screenshot']
    mobile = entry.thresholds[MOBILE]
    assert (mobile.photo, mobile.keep_out) == (SCREENSHOT_MOBILE_PHOTO, SCREENSHOT_MOBILE_KEEP_OUT)
    assert mobile.keep_out < mobile.photo
    assert entry.contrast_phrases == SCREENSHOT_CONTRAST
    # a photo of a desk, a room or a hand with a phone is no screenshot: contrast phrases, no monitor phrase
    assert 'a photo of a computer monitor showing software' not in entry.phrases
    assert document.limits_for(body, MOBILE)['screenshot'] == Limits(
        SCREENSHOT_MOBILE_PHOTO, None, 'measured', SCREENSHOT_MOBILE_KEEP_OUT
    )


def test_every_other_meaning_has_no_threshold_of_its_own(body) -> None:
    others = [
        m
        for m in body.meanings
        if m.name not in MEASURED
        and m.name not in PE_ONLY_MEASURED
        and m.name not in RQ7_EVENT
        and m.kind != 'utility'
    ]
    assert len(others) == 15
    assert all(m.thresholds == {} for m in others)
    assert {'city', 'party'} <= {m.name for m in others}


def test_a_class_share_needs_a_required_class(body) -> None:
    city = _by_name(body)['city'].model_dump()
    with pytest.raises(ValidationError, match='needs require_classes'):
        MeaningEntry(**{**city, 'require_class_min_share': 0.05})
    pets = _by_name(body)['pets'].model_dump()
    assert MeaningEntry(**{**pets, 'require_class_min_share': 0.05}).require_class_min_share == 0.05


def test_only_pets_has_a_guard_and_it_names_the_four_classes(body) -> None:
    guarded = [m for m in body.meanings if m.require_classes or m.forbid_classes]
    assert [m.name for m in guarded] == ['pets']
    assert guarded[0].require_classes == ['cat', 'dog', 'bird', 'horse']
    assert guarded[0].require_class_min_share == 0.05  # a box of about a fifth of each side
    assert all(not m.data_guards and m.text_area_min is None for m in body.meanings)


def test_event_kinds_judge_groups_and_everything_else_judges_photos(body) -> None:
    for m in body.meanings:
        assert (m.mode == 'group') == (m.kind == 'event_kind'), m.name
        assert (m.min_share == 0.5) == (m.mode == 'group'), m.name


def test_a_meaning_without_a_number_is_judged_by_the_phrase_floor_and_listed_not_measured(
    body,
) -> None:
    for model in (PE, MOBILE):
        limits = document.limits_for(body, model)
        city, mountains, snow = limits['city'], limits['mountains'], limits['snow']
        assert city is not None
        assert mountains is not None
        assert snow is not None
        assert city.source == 'phrase_floor'
        assert city.photo == phrase_floor(model)
        assert mountains.source == 'measured'
        assert snow.source == 'measured'
        assert document.n_not_measured(body, model) == (15 if model == PE else 19)


def test_the_template_is_scorable_only_for_a_model_with_a_number_or_a_floor() -> None:
    assert template.scorable_for(PE)
    assert template.scorable_for(MOBILE)
    assert not template.scorable_for('unknown_encoder@1')
    assert not template.scorable_for(None)


@pytest.mark.parametrize('name', sorted(RQ7_EVENT))
def test_an_event_meaning_with_an_rq7_cut_has_it_for_both_encoders_as_photo_and_group(
    body, name: str
) -> None:
    entry = _by_name(body)[name]
    assert set(entry.thresholds) == {PE, MOBILE}
    for key, number in zip((PE, MOBILE), RQ7_EVENT[name], strict=True):
        got = entry.thresholds[key]
        assert got.photo == got.group == number
        assert got.keep_out is None
        assert document.limits_for(body, key)[name] == Limits(number, number, 'measured', None)


def test_the_floor_kept_and_the_parked_event_meanings_have_no_number_of_their_own(body) -> None:
    assert len(RQ7_FLOOR_KEPT) == 11
    for name in RQ7_FLOOR_KEPT:
        assert _by_name(body)[name].thresholds == {}, name


def _file_at(commit: str) -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        shown = subprocess.run(
            ['git', 'show', f'{commit}:{DEFAULT_JSON}'],
            cwd=root, check=True, capture_output=True, timeout=30,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        pytest.skip(f'{commit} is not in this checkout (an archive, or a shallow clone)')
    return json.loads(shown.stdout)


def test_no_entry_of_the_file_changed_but_the_rq7_rows() -> None:
    before = {m['name']: m for m in _file_at(BASE)['meanings']}
    after = {
        m['name']: m
        for m in json.loads((Path(__file__).resolve().parents[2] / DEFAULT_JSON).read_text())[
            'meanings'
        ]
    }
    assert set(before) == set(after)  # no meaning added or renamed
    for name, entry in after.items():
        if name in RQ7_EVENT:
            assert {k: v for k, v in entry.items() if k != 'thresholds'} == {
                k: v for k, v in before[name].items() if k != 'thresholds'
            }
        else:
            assert entry == before[name], name
