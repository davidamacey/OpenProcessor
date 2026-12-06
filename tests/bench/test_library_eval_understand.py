"""library_eval_understand: the comparison of parses, the rows on fake API answers, the recording endpoint's scan."""

from __future__ import annotations

import base64
import datetime as dt
import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_fake_endpoint as fake,
    _eval_understand_data as data,
    _eval_understand_day as day_mod,
    identity_references as refs,
    library_eval_understand as lu,
)


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

VOCAB: dict[str, Any] = {
    'library_day': '2026-07-15',
    'little_words': ['in', 'of', 'the', 'photos'],
    'people': [
        {'id': 'P1', 'name': 'Anna', 'fixture': True},
        {'id': 'P2', 'name': 'Tina Fey'},
    ],
    'places': [
        {'key': 'country:IT', 'kind': 'country', 'name': 'Italy'},
        {'key': 'locality:3', 'kind': 'locality', 'name': 'Venice'},
    ],
    'cameras': [
        {'make': 'Apple', 'model': 'iPhone 14 Pro'},
        {'make': 'FUJIFILM', 'model': 'X-T3'},
    ],
    'albums': [{'id': 'A1', 'title': 'Alps hike'}],
    'keywords': [{'name': 'pizza'}],
    'classes': ['cat', 'dog'],
    'meanings': [{'name': 'beach_day', 'label': 'Beach day', 'phrases': []}],
}


def chip(
    kind: str,
    label: str,
    typed: str,
    filt: dict[str, Any],
    chip_id: str = '',
    alternatives: Any = (),
    *,
    applied: bool = True,
) -> dict[str, Any]:
    return {
        'chip_id': chip_id or f'{kind}:{label}',
        'kind': kind,
        'label': label,
        'typed': typed,
        'filter': filt,
        'source': 'parser',
        'applied': applied,
        'alternatives': list(alternatives),
    }


def answer(
    chips: list[dict[str, Any]],
    words: str | None = None,
    filt: dict[str, Any] | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    return {
        'sentence': '',
        'chips': chips,
        'words': words,
        'query': query,
        'filter': filt or {},
        'unsure': not chips,
        'note': None,
    }


def names() -> lu.Matcher:
    return lu.Matcher(
        person={'u1': 'Anna', 'u2': 'Tina Fey'},
        make_of={'iphone 14 pro': 'apple', 'x t3': 'fujifilm'},
    )


ITALY = chip('place', 'Italy', 'in Italy', {'place': ['country:IT']}, 'place:country:IT')
ANNA = chip('person', 'Anna', 'Anna', {'person': ['u1']}, 'person:u1')
JUNE = chip(
    'date',
    'June 2019',
    'june 2019',
    {'taken_from': '2019-06-01', 'taken_to': '2019-06-30'},
    'date:2019-06-01..2019-06-30',
)
EXPECTED = {
    'id': 'S1',
    'text': 'Anna in Italy june 2019 pizza',
    'chips': [
        {'kind': 'person', 'value': 'P1'},
        {'kind': 'place', 'value': 'country:IT'},
        {'kind': 'date', 'value': '2019-06-01..2019-06-30'},
    ],
    'words': ['pizza'],
}


def same(expected: dict[str, Any], served: dict[str, Any]) -> bool:
    return lu.same_parse(expected, served, VOCAB, names())


# ------------------------------------------------------------------ comparing parses


def test_chips_compare_in_any_order() -> None:
    assert same(EXPECTED, answer([JUNE, ANNA, ITALY], 'pizza'))


def test_a_question_truth_lists_chips_only_and_reads_favourite_and_text_chips() -> None:
    # RQ2's questions hold no `words`: the chips are compared, the leftover words of a question are not
    expected = {
        'id': 'Q1',
        'chips': [
            {'kind': 'favourite', 'value': True},
            {'kind': 'text', 'value': 'open late'},
            {'kind': 'place', 'value': 'country:IT'},
        ],
    }
    favourite = chip('favourite', 'Favorites', 'favourite', {'favourite': True}, 'favourite:true')
    text = chip('text', 'Text "open late"', 'open late', {'text': '"open late"'}, 'text:open late')
    assert same(expected, answer([favourite, text, ITALY], 'show me'))
    assert not same(expected, answer([text, ITALY]))
    other = chip('text', 'Text "open"', 'open', {'text': '"open"'}, 'text:open')
    assert not same(expected, answer([favourite, other, ITALY]))


def test_a_chip_of_another_kind_or_value_is_wrong() -> None:
    other_kind = chip('keyword', 'Italy', 'in Italy', {'keyword': ['Italy']})
    assert not same(EXPECTED, answer([ANNA, other_kind, JUNE], 'pizza'))
    other_value = chip('place', 'Venice', 'Venice', {'place': ['locality:3']})
    assert not same(EXPECTED, answer([ANNA, other_value, JUNE], 'pizza'))
    assert not same(EXPECTED, answer([ANNA, ITALY], 'pizza'))


def test_an_offered_chip_still_matches_the_expected_parse() -> None:
    # the sentences row compares the chips (kind and the chip's own terms) and the leftover `words`; the
    # merged filter and `query` are not compared, so a keyword the person has not applied is the same chip
    pizza = chip('keyword', 'pizza', 'pizza', {'keyword': ['pizza']}, applied=False)
    expected = {
        'id': 'S2',
        'chips': [{'kind': 'keyword', 'value': 'pizza'}, {'kind': 'place', 'value': 'country:IT'}],
        'words': [],
    }
    served = answer([pizza, ITALY], None, {'place': ['country:IT']}, 'pizza')
    assert same(expected, served)
    assert not same(expected, answer([ITALY], None, {'place': ['country:IT']}, 'pizza'))


def test_the_leftover_words_must_equal_the_expected_ones_in_any_order() -> None:
    two = {**EXPECTED, 'words': ['pizza', 'night']}
    assert same(two, answer([ANNA, ITALY, JUNE], 'night, Pizza'))
    assert not same(two, answer([ANNA, ITALY, JUNE], 'pizza'))
    assert not same(EXPECTED, answer([ANNA, ITALY, JUNE], 'pizza night'))


def test_a_rule_chip_is_one_unit() -> None:
    rule = json.dumps(
        {
            'match': 'any',
            'rules': [{'field': 'class_name', 'op': 'contains_any', 'value': ['cat', 'dog']}],
        }
    )
    served = chip('rule', 'Advanced rule', 'cats or dogs', {'rule': rule}, 'rule:abc')
    want = {
        'id': 'R',
        'chips': [
            {
                'kind': 'rule',
                'value': {'match': 'any', 'parts': [['class', 'cat'], ['class', 'dog']]},
            }
        ],
        'words': [],
    }
    assert same(want, answer([served]))
    two_chips = [
        chip('class', 'cat', 'cats', {'class_name': ['cat']}),
        chip('class', 'dog', 'dogs', {'class_name': ['dog']}),
    ]
    assert not same(want, answer(two_chips))
    none_rule = chip('rule', 'x', 'x', {'rule': rule.replace('"any"', '"none"')}, 'rule:def')
    assert not same(want, answer([none_rule]))


def test_two_person_chips_with_person_any_are_one_any_of_key() -> None:
    p2 = chip('person', 'Tina Fey', 'Tina Fey', {'person_any': ['u2']}, 'person:u2')
    p1 = chip('person', 'Anna', 'Anna', {'person_any': ['u1']}, 'person:u1')
    want = {'id': 'A', 'chips': [{'kind': 'person_any', 'value': ['P1', 'P2']}], 'words': []}
    assert same(want, answer([p1, p2]))
    assert not same(
        want, answer([ANNA, chip('person', 'Tina Fey', 'Tina Fey', {'person': ['u2']})])
    )


def test_one_person_any_chip_naming_both_people_is_the_any_of_key() -> None:
    # the product serves "Anna or Tina Fey" as one chip whose filter holds both ids (w9 H032, H033)
    both = chip(
        'person',
        'Anna or Tina Fey',
        'Anna or Tina Fey',
        {'person_any': ['u1', 'u2']},
        'person:u1,u2',
    )
    want = {'id': 'A', 'chips': [{'kind': 'person_any', 'value': ['P1', 'P2']}], 'words': []}
    assert same(want, answer([both]))
    one = chip('person', 'Anna', 'Anna', {'person_any': ['u1']}, 'person:u1')
    assert not same(want, answer([one]))


def test_camera_chips_follow_the_briefs_prefix_rule() -> None:
    make = chip('camera', 'Fuji', 'Fuji', {'camera_model': ['X-T3']}, 'camera-make:FUJIFILM')
    model = chip(
        'camera',
        'iPhone 14',
        'iPhone 14',
        {'camera_model': ['iPhone 14 Pro']},
        'camera:iPhone 14 Pro',
    )
    want = {
        'id': 'C',
        'chips': [
            {'kind': 'camera_make', 'value': 'fujifilm'},
            {'kind': 'camera_model', 'value': 'iphone 14'},
        ],
        'words': [],
    }
    assert same(want, answer([make, model]))
    wrong = chip('camera', 'iPad', 'iPad', {'camera_model': ['iPad Air']}, 'camera:iPad Air')
    assert not same(want, answer([make, wrong]))


def test_silent_drop_is_counted_and_little_words_are_not() -> None:
    little = set(VOCAB['little_words'])
    expected = {'chips': [{'kind': 'place', 'value': 'country:IT'}], 'words': []}
    got = answer([ITALY], None)
    assert not lu.silent_drop('photos in Italy', expected, got, little)
    assert lu.silent_drop('red photos in Italy', expected, got, little)
    assert not lu.silent_drop('red photos in Italy', expected, answer([ITALY], 'red'), little)


def test_or_and_not_are_not_silent_drops_only_when_a_chip_consumes_them() -> None:
    little = set(VOCAB['little_words'])
    any_rule = {'chips': [{'kind': 'rule', 'value': {'match': 'any', 'parts': []}}], 'words': []}
    plain = {'chips': [{'kind': 'place', 'value': 'country:IT'}], 'words': []}
    got = answer([ITALY])
    assert not lu.silent_drop('Italy or', any_rule, got, little)
    assert lu.silent_drop('Italy or', plain, got, little)


# ------------------------------------------------------------------ a fake product


class FakeApi:
    """GET routes answered by functions of the query; PATCH and POST recorded."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append((path, params))
        route = self.routes[path]
        return route(**params) if callable(route) else route

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append((path, body))
        route = self.routes[path]
        return route(body) if callable(route) else route

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append((path, body))
        return {}


def test_a_dropped_chip_must_give_its_words_back() -> None:
    little = set(VOCAB['little_words'])

    for back, expect in (('in Italy', []), ('in', ['place:country:IT'])):

        def understand(
            q: str, drop: list[str] | None = None, words: str = back, **_: Any
        ) -> dict[str, Any]:
            return answer([], words) if drop == ['place:country:IT'] else answer([ITALY])

        api = FakeApi({lu.UNDERSTAND: understand})
        assert lu.drop_failures(api, 'Italy', answer([ITALY]), little) == expect


def test_sentences_row_counts_right_silent_and_drop_failures() -> None:
    sets = data.Sets(VOCAB, [EXPECTED, {**EXPECTED, 'id': 'S2', 'text': 'rainy Anna'}], [], [])
    served = {
        EXPECTED['text']: answer([ANNA, ITALY, JUNE], 'pizza'),
        'rainy Anna': answer([ANNA], None),  # 'rainy' is in no chip and not in the words
    }

    def understand(q: str, drop: list[str] | None = None, **_: Any) -> dict[str, Any]:
        base = served[q]
        if not drop:
            return base
        gone = [c for c in base['chips'] if c['chip_id'] in drop]
        return answer([c for c in base['chips'] if c not in gone], ' '.join(fold_typed(gone)))

    api = FakeApi({lu.UNDERSTAND: understand})
    ctx = lu.Ctx(api, 'p', None, sets, {}, names=names())  # type: ignore[arg-type]
    rows = {r['bar']: r for r in lu.row_sentences(ctx, lu.bars_by_name('sentences'))}
    # 2 sentences is below the 100 of the bar: not measurable, the rate of the servable ones is information
    assert rows['sentences_fully_right']['verdict'] == 'not_measured'
    assert rows['sentences_fully_right']['reason'] == 'not measurable: 2 of 100 servable'
    assert rows['sentences_fully_right']['servable_subset_rate'] == 0.5
    assert rows['sentences_silent_drops']['silent_drops'] == 1


def fold_typed(chips: list[dict[str, Any]]) -> list[str]:
    return [c['typed'] for c in chips]


def timeline_api(
    per_bucket: dict[str, list[str]], search_ids: list[str], undated: list[str] | None = None
) -> FakeApi:
    """A timeline of buckets (each served one page at a time with a cursor) and a search page."""

    def buckets(**_: Any) -> dict[str, Any]:
        # the route serves the undated bucket itself, last, whenever it holds a photo
        keys = [*per_bucket, *(['undated'] if undated else [])]
        return {'buckets': [{'key': k} for k in keys], 'undated_count': len(undated or [])}

    def photos(
        bucket: str, limit: int = 100, cursor: str | None = None, **_: Any
    ) -> dict[str, Any]:
        ids = (undated or []) if bucket == 'undated' else per_bucket[bucket]
        start = int(cursor or 0)
        page = ids[start : start + 1]
        nxt = str(start + 1) if start + 1 < len(ids) else None
        return {'photos': [{'image_id': i} for i in page], 'next_cursor': nxt}

    return FakeApi(
        {
            lu.UNDERSTAND: lambda q, **_: answer([ITALY], None, {'place': ['country:IT']}),
            lu.wire.BUCKETS: buckets,
            lu.wire.TIMELINE_PHOTOS: photos,
            lu.wire.SEARCH: lambda **_: {
                'photos': [{'image_id': i} for i in search_ids],
                'next_cursor': None,
            },
        }
    )


def grounding(api: FakeApi) -> dict[str, Any]:
    sets = data.Sets(VOCAB, [EXPECTED], [], [])
    ctx = lu.Ctx(api, 'p', None, sets, {}, names=names())  # type: ignore[arg-type]
    return lu.row_grounding(ctx, lu.bars_by_name('grounding'))[0]


def test_grounding_walks_every_bucket_page_and_the_undated_bucket() -> None:
    # 'u9' is only in the undated bucket and 'b3' is on the second page of a bucket: both must be found
    api = timeline_api(
        {'2019-05': ['a1'], '2019-06': ['b2', 'b3']}, ['a1', 'b3', 'u9'], undated=['u9']
    )
    assert grounding(api)['k'] == 0
    pages = [c for c in api.calls if c[0] == lu.wire.TIMELINE_PHOTOS]
    assert {c[1]['bucket'] for c in pages} == {'2019-05', '2019-06', 'undated'}
    assert len(pages) == 4  # 1 + 2 (one photo a page) + 1


def test_filtered_ids_lists_each_undated_photo_once() -> None:
    api = timeline_api({'2019-05': ['a1']}, [], undated=['u1', 'u2'])
    assert lu.wire.list_ids(api, {}) == ['a1', 'u1', 'u2']


def test_grounding_counts_a_search_photo_outside_the_filter() -> None:
    api = timeline_api({'2019-06': ['b2']}, ['b2', 'zz'])
    assert grounding(api)['k'] == 1


# ------------------------------------------------------------------ recall: searching like the frontend


def recall_api(served: dict[str, Any], hit: str) -> FakeApi:
    return FakeApi(
        {
            lu.UNDERSTAND: lambda **_: served,
            lu.wire.SEARCH: lambda **_: {'photos': [{'image_id': hit}], 'next_cursor': None},
        }
    )


def search_params(api: FakeApi) -> dict[str, Any]:
    (params,) = [p for path, p in api.calls if path == lu.wire.SEARCH]
    return params


def test_recall_searches_with_the_served_query_and_filter_not_the_leftover_words() -> None:
    pizza = chip('keyword', 'pizza', 'pizza', {'keyword': ['pizza']}, applied=False)
    served = answer([pizza, ITALY], None, {'place': ['country:IT']}, 'pizza')
    api = recall_api(served, 'photo-1')
    assert lu.recall_top(api, 'pizza in Italy', True) == ['photo-1']
    params = search_params(api)
    assert (params['q'], params['place']) == ('pizza', ['country:IT'])
    assert 'keyword' not in params


def test_recall_of_a_sentence_with_only_offered_chips_searches_the_whole_sentence() -> None:
    cat = chip('class', 'cat', 'cats', {'class_name': ['cat']}, applied=False)
    api = recall_api(answer([cat], 'beach', {}, 'cats on the beach'), 'other')
    assert lu.recall_top(api, 'cats on the beach', True) == ['other']
    assert search_params(api)['q'] == 'cats on the beach'
    assert 'class_name' not in search_params(api)


def test_the_recall_row_writes_the_top_ids_of_every_query_to_a_file(tmp_path: Path) -> None:
    captions = tmp_path / 'captions.jsonl'
    captions.write_text(
        '\n'.join(
            json.dumps({'file': f, 'query': q}) for f, q in (('a.jpg', 'cats'), ('b.jpg', 'dogs'))
        )
    )
    manifest = {
        'photos': [
            {'source_path': 'a.jpg', 'image_id': 'photo-a'},
            {'source_path': 'b.jpg', 'image_id': 'photo-b'},
        ]
    }
    api = recall_api(answer([ITALY], None, {'place': ['country:IT']}, 'x'), 'photo-a')
    ctx = lu.Ctx(api, 'p', tmp_path, data.Sets(VOCAB, [], [], []), manifest, captions=captions)
    (row,) = lu.row_recall(ctx, {})
    lines = data.read_jsonl(tmp_path / lu.RECALL_HITS_FILE)
    assert row['hits_file'] == str(tmp_path / lu.RECALL_HITS_FILE)
    assert sorted((r['query'], r['mode'], r['top'], r['hit']) for r in lines) == [
        ('a.jpg', 'plain', ['photo-a'], True),
        ('a.jpg', 'understood', ['photo-a'], True),
        ('b.jpg', 'plain', ['photo-a'], False),
        ('b.jpg', 'understood', ['photo-a'], False),
    ]


def test_recall_of_a_sentence_the_chips_took_whole_sends_no_words() -> None:
    api = recall_api(answer([ITALY], None, {'place': ['country:IT']}, None), 'photo-1')
    lu.recall_top(api, 'in Italy', True)
    assert 'q' not in search_params(api)


# ------------------------------------------------------------------ the recording endpoint


def jpeg_body(text: str = 'what is this?') -> dict[str, Any]:
    url = 'data:image/jpeg;base64,' + base64.b64encode(fake.JPEG_MAGIC + b'\x00' * 20).decode()
    return {
        'messages': [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': text},
                    {'type': 'image_url', 'image_url': {'url': url}},
                ],
            }
        ]
    }


def test_the_scan_finds_a_planted_name_as_a_whole_word_and_a_planted_jpeg() -> None:
    needles = {'person': ['Tina Fey', 'Sam'], 'place': ['Zürich']}
    assert fake.find_needles(
        {'messages': [{'content': 'photos of tina  FEY at zurich'}]}, needles
    ) == {'person': ['Tina Fey'], 'place': ['Zürich']}
    assert fake.find_needles({'messages': [{'content': 'a sample of samba'}]}, needles) == {}
    body = jpeg_body()
    assert fake.has_jpeg(body)
    assert len(fake.image_urls(body)) == 1
    assert not fake.has_jpeg({'messages': [{'content': 'no picture'}]})


def test_picture_bytes_are_never_scanned_as_text() -> None:
    body = jpeg_body()
    assert 'ffd8' not in fake.body_text(body)
    assert fake.find_needles(body, {'person': ['image']}) == {
        'person': ['image']
    }  # the key is text, the bytes are not


def test_the_recording_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(fake.RecordingError):
        fake.read_recording(tmp_path / 'absent.jsonl')
    path = tmp_path / 'r.jsonl'
    path.write_text('not json\n')
    with pytest.raises(fake.RecordingError):
        fake.read_recording(path)
    path.write_text(
        json.dumps({'seq': 1, 'path': '/v1/chat/completions', 'body': {'unparsed': True}}) + '\n'
    )
    with pytest.raises(fake.RecordingError):
        fake.read_recording(path)
    fake.Recorder(tmp_path / 'ok.jsonl').append('/v1/chat/completions', {'a': 1})
    assert [r.body for r in fake.read_recording(tmp_path / 'ok.jsonl')] == [{'a': 1}]


def test_privacy_row_is_not_measured_without_a_trusted_recording(tmp_path: Path) -> None:
    sets = data.Sets(VOCAB, [], [], [])
    ctx = lu.Ctx(
        FakeApi({}), 'p', tmp_path, sets, {'held': {'places': []}, 'albums': []}, recording=None
    )
    rows = lu.row_privacy(ctx, lu.bars_by_name('privacy'))
    assert rows[0]['verdict'] == 'not_measured'


def recorded(n: int, body: dict[str, Any]) -> list[fake.Recorded]:
    return [fake.Recorded(i, '/v1/chat/completions', body) for i in range(n)]


FULL_NEEDLES = {
    'person': ['Tina Fey'],
    'place': ['Zurich'],
    'album': ['Holiday'],
    'note': ['canary1'],
    'calendar': ['Dentist'],
}


def slices_of(questions: int, lookups: int) -> dict[str, list[fake.Recorded]]:
    return {
        'control': recorded(1, {'messages': [{'content': 'hello'}]}),
        'questions': recorded(questions, {'messages': [{'content': 'what did we eat'}]}),
        'lookups': recorded(lookups, jpeg_body()),
    }


def privacy_verdicts(needles: dict[str, list[str]], slices: Any) -> dict[str, str]:
    rows = lu.score_privacy(lu.bars_by_name('privacy'), needles, slices)
    return {r['bar']: r['verdict'] for r in rows}


def test_privacy_passes_only_with_every_needle_kind_and_the_full_number_of_requests() -> None:
    full = slices_of(lu.PRIVACY_QUESTIONS, lu.PRIVACY_LOOKUPS)
    assert set(privacy_verdicts(FULL_NEEDLES, full).values()) == {'pass'}


def test_privacy_is_not_measured_when_a_needle_list_is_empty() -> None:
    full = slices_of(lu.PRIVACY_QUESTIONS, lu.PRIVACY_LOOKUPS)
    for kind in FULL_NEEDLES:
        verdicts = privacy_verdicts({**FULL_NEEDLES, kind: []}, full)
        assert verdicts['privacy_private_text_in_requests'] == 'not_measured', kind


def test_privacy_is_not_measured_after_only_one_request_of_each_kind() -> None:
    assert (
        privacy_verdicts(FULL_NEEDLES, slices_of(1, 1))['privacy_private_text_in_requests']
        == 'not_measured'
    )
    short_questions = slices_of(lu.PRIVACY_QUESTIONS - 1, lu.PRIVACY_LOOKUPS)
    assert (
        privacy_verdicts(FULL_NEEDLES, short_questions)['privacy_private_text_in_requests']
        == 'not_measured'
    )
    short_lookups = slices_of(lu.PRIVACY_QUESTIONS, lu.PRIVACY_LOOKUPS - 1)
    assert (
        privacy_verdicts(FULL_NEEDLES, short_lookups)['privacy_private_text_in_requests']
        == 'not_measured'
    )


def test_a_name_is_exempt_only_for_words_of_the_fixed_prompt_not_the_typed_control_question() -> (
    None
):
    # "Plugh" is a word of the typed control question, so it says nothing about the fixed prompt: a
    # person of that name must still be flagged when it reaches a look-up.
    typed = {'messages': [{'content': f'answer from the library: {lu.CONTROL_QUESTION}'}]}
    needles = {**FULL_NEEDLES, 'person': ['Plugh']}
    slices = slices_of(lu.PRIVACY_QUESTIONS, lu.PRIVACY_LOOKUPS)
    slices['control'] = recorded(1, typed)
    slices['lookups'] = recorded(lu.PRIVACY_LOOKUPS, jpeg_body('is this Plugh?'))
    rows = lu.score_privacy(lu.bars_by_name('privacy'), needles, slices)
    assert rows[0]['verdict'] == 'fail'


def test_the_names_exempted_for_the_fixed_prompt_are_listed_in_the_row() -> None:
    fixed = {'messages': [{'content': f'answer from the library, Will: {lu.CONTROL_QUESTION}'}]}
    needles = {**FULL_NEEDLES, 'person': ['Will', 'Tina Fey']}
    slices = slices_of(lu.PRIVACY_QUESTIONS, lu.PRIVACY_LOOKUPS)
    slices['control'] = recorded(1, fixed)
    row = lu.score_privacy(lu.bars_by_name('privacy'), needles, slices)[0]
    assert row['verdict'] == 'pass'
    assert row['innocent_needles'] == {
        'person': ['Will'],
        'place': [],
        'album': [],
        'note': [],
        'calendar': [],
    }


def score_rows(slices: Any, answers: Any) -> dict[str, dict[str, Any]]:
    rows = lu.score_privacy(lu.bars_by_name('privacy'), FULL_NEEDLES, slices, answers)
    return {r['bar']: r for r in rows}


def test_questions_no_model_read_send_nothing_and_pass_over_every_question_asked() -> None:
    done = [{'state': 'done', 'model_label': None}] * lu.PRIVACY_QUESTIONS
    rows = score_rows(slices_of(0, lu.PRIVACY_LOOKUPS), done)
    assert {r['verdict'] for r in rows.values()} == {'pass'}
    assert rows['privacy_question_requests_with_a_picture']['n'] == lu.PRIVACY_QUESTIONS
    assert rows['privacy_question_requests_with_a_picture']['model_read'] == 0


def test_questions_are_not_measured_when_one_did_not_finish_or_a_model_read_one_unrecorded() -> (
    None
):
    done = [{'state': 'done', 'model_label': None}] * (lu.PRIVACY_QUESTIONS - 1)
    unfinished = [{'state': 'failed', 'model_label': None}, *done]
    rows = score_rows(slices_of(0, lu.PRIVACY_LOOKUPS), unfinished)
    assert rows['privacy_private_text_in_requests']['verdict'] == 'not_measured'
    assert 'did not finish' in rows['privacy_private_text_in_requests']['reason']
    read = [{'state': 'done', 'model_label': 'Qwen/Test'}, *done]
    rows = score_rows(slices_of(0, lu.PRIVACY_LOOKUPS), read)
    assert rows['privacy_private_text_in_requests']['verdict'] == 'not_measured'
    assert 'recorded 0 of 1 question' in rows['privacy_private_text_in_requests']['reason']


def answer_404(*_: Any) -> Any:
    request = httpx.Request('POST', 'http://api/library/search/ask')
    raise httpx.HTTPStatusError(
        'not found', request=request, response=httpx.Response(404, request=request)
    )


def test_the_questions_are_built_unless_the_ask_route_answers_404() -> None:
    assert lu.questions_built(FakeApi({lu.ASK: {'state': 'off'}}))
    assert not lu.questions_built(FakeApi({lu.ASK: answer_404}))

    def server_error(*_: Any) -> Any:
        request = httpx.Request('POST', 'http://api/library/search/ask')
        raise httpx.HTTPStatusError(
            'boom', request=request, response=httpx.Response(500, request=request)
        )

    with pytest.raises(httpx.HTTPStatusError):
        lu.questions_built(FakeApi({lu.ASK: server_error}))


def recording_api(tmp_path: Path, ask_route: Any) -> tuple[FakeApi, lu.Ctx]:
    """A fake API whose look-ups and questions each append one request to the recording."""
    recorder = fake.Recorder(tmp_path / 'rec.jsonl')

    def lookup_post(_: dict[str, Any]) -> dict[str, Any]:
        recorder.append('/v1/chat/completions', jpeg_body())
        return {'id': 'j1'}

    def ask_post(body: dict[str, Any]) -> dict[str, Any]:
        recorder.append(
            '/v1/chat/completions', {'messages': [{'role': 'user', 'content': body['question']}]}
        )
        return {'state': 'done'}

    routes: dict[str, Any] = {
        lu.SETTINGS: {'questions': 'off', 'revision': 1},
        lu.LOOKUP.format(image_id='i1'): lookup_post,
        lu.LOOKUP.format(image_id='i1') + '/j1': {'state': 'done'},
    }
    routes[lu.ASK] = ask_post if ask_route is None else ask_route
    api = FakeApi(routes)
    photos = [{'kind': 'fill', 'image_id': 'i1'}] * (lu.PRIVACY_LOOKUPS + 2)
    sets = data.Sets(VOCAB, [], [{'id': f'Q{i}', 'text': f'q {i}'} for i in range(40)], [])
    ctx = lu.Ctx(
        api,
        'p',
        tmp_path,
        sets,
        {'held': {'places': []}, 'albums': [], 'photos': photos},
        recording=tmp_path / 'rec.jsonl',
    )
    return api, ctx


def test_privacy_records_only_the_lookups_and_leaves_the_questions_setting_while_the_ask_route_is_404(
    tmp_path: Path,
) -> None:
    api, ctx = recording_api(tmp_path, answer_404)
    (tmp_path / 'rec.jsonl').touch()
    slices, answers = lu._privacy_actions(ctx)
    assert answers is None
    assert list(slices) == ['lookups']
    assert len(slices['lookups']) == lu.PRIVACY_LOOKUPS
    assert all(path != lu.SETTINGS for path, _ in api.calls)


def test_privacy_asks_the_control_and_the_questions_when_the_ask_route_exists(
    tmp_path: Path,
) -> None:
    _api, ctx = recording_api(tmp_path, None)
    (tmp_path / 'rec.jsonl').touch()
    slices, answers = lu._privacy_actions(ctx)
    assert answers is not None
    assert len(answers) == lu.PRIVACY_QUESTIONS
    assert list(slices) == ['control', 'questions', 'lookups']
    assert len(slices['questions']) == lu.PRIVACY_QUESTIONS
    assert len(slices['lookups']) == lu.PRIVACY_LOOKUPS


def test_privacy_without_the_questions_scores_the_lookups_and_reads_the_question_bar_not_built() -> (
    None
):
    lookups_only = {'lookups': recorded(lu.PRIVACY_LOOKUPS, jpeg_body())}
    rows = {
        r['bar']: r
        for r in lu.score_privacy(lu.bars_by_name('privacy'), FULL_NEEDLES, lookups_only)
    }
    assert rows['privacy_private_text_in_requests']['verdict'] == 'pass'
    assert rows['privacy_lookup_requests_without_exactly_one_picture']['verdict'] == 'pass'
    assert rows['privacy_question_requests_with_a_picture']['verdict'] == 'not_measured'
    assert rows['privacy_question_requests_with_a_picture']['reason'].startswith('not built: L-Q2')


def test_privacy_without_the_questions_still_fails_a_name_in_a_lookup_and_needs_every_lookup() -> (
    None
):
    leaking = {'lookups': recorded(lu.PRIVACY_LOOKUPS, jpeg_body('is this Tina Fey?'))}
    rows = {
        r['bar']: r for r in lu.score_privacy(lu.bars_by_name('privacy'), FULL_NEEDLES, leaking)
    }
    assert rows['privacy_private_text_in_requests']['verdict'] == 'fail'
    short = {'lookups': recorded(lu.PRIVACY_LOOKUPS - 1, jpeg_body())}
    verdicts = privacy_verdicts(FULL_NEEDLES, short)
    assert verdicts['privacy_private_text_in_requests'] == 'not_measured'


# ------------------------------------------------------------------ the vocabulary and the library


def held_of_snapshot(snapshot: Mapping[str, Any]) -> data.Held:
    """A library that holds exactly the snapshot (the reference the check is written against)."""
    return data.Held(
        people={p['name'] for p in snapshot['people']},
        places={(p['kind'], p['name']) for p in snapshot['places']},
        cameras={(c['make'], c['model']) for c in snapshot['cameras']},
        albums={a['title'] for a in snapshot['albums']},
        keywords={k['name'] for k in snapshot['keywords']},
        meanings={m['name'] for m in snapshot['meanings']},
    )


def real_sets() -> data.Sets:
    return data.load_sets()


def test_a_library_that_holds_the_snapshot_matches_and_the_sets_need_only_a_part() -> None:
    sets = real_sets()
    held = held_of_snapshot(sets.vocabulary)
    check = data.compare_vocabulary(sets.vocabulary, held, sets)
    assert check['ok'], check


def test_a_missing_name_the_sets_use_is_a_mismatch_and_an_unused_one_is_not() -> None:
    sets = real_sets()
    held = held_of_snapshot(sets.vocabulary)
    used = next(p['name'] for p in sets.vocabulary['people'] if p.get('fixture'))
    held.people.discard(used)
    check = data.compare_vocabulary(sets.vocabulary, held, sets)
    assert not check['ok']
    assert used in check['missing_required']['people']
    spare = data.required_entries(sets.vocabulary, sets)['people']
    unused = next(p['name'] for p in sets.vocabulary['people'] if p['name'] not in spare)
    held = held_of_snapshot(sets.vocabulary)
    held.people.discard(unused)
    assert data.compare_vocabulary(sets.vocabulary, held, sets)['ok']


def test_a_keyword_the_library_spells_with_other_case_is_the_same_entry() -> None:
    # the product keeps a file's own spelling ('Cat'); the snapshot's name is 'cat'; the chip compares folded
    sets = real_sets()
    held = held_of_snapshot(sets.vocabulary)
    held.keywords = {k.capitalize() for k in held.keywords}
    held.albums = {a.upper() for a in held.albums}
    check = data.compare_vocabulary(sets.vocabulary, held, sets)
    assert check['ok'], check
    assert not data.rows_not_in_library(sets.vocabulary, held, sets.sentences)


def test_an_extra_place_whose_name_is_a_word_of_a_text_is_a_mismatch() -> None:
    sets = data.Sets(VOCAB, [{**EXPECTED, 'text': 'photos of Paris', 'chips': []}], [], [])
    held = held_of_snapshot(VOCAB)
    held.places.add(('locality', 'Paris'))
    check = data.compare_vocabulary(VOCAB, held, sets)
    assert not check['ok']
    assert check['extra_in_text'] == {'places': ['Paris']}


def test_every_place_of_the_snapshot_has_a_site() -> None:
    assert data.sites_missing_for(real_sets().vocabulary) == []
    bad = {'places': [{'key': 'locality:9', 'kind': 'locality', 'name': 'Atlantis'}]}
    assert data.sites_missing_for(bad) == ['locality:9']


def test_fixture_names_replace_spare_identities_only() -> None:
    identities = [f'Person {i}' for i in range(10)]
    everyone = set(identities)
    named = data.plan_person_names(
        identities, {'Person 0', 'Person 1'}, ['Anna', 'Ben'], hosts=everyone, seed=0
    )
    assert sorted(v for v in named.values() if v in ('Anna', 'Ben')) == ['Anna', 'Ben']
    assert named['Person 0'] == 'Person 0'
    assert named['Person 1'] == 'Person 1'
    assert (
        data.plan_person_names(identities, set(identities[:9]), ['Anna'], hosts=everyone, seed=0)[
            'Person 9'
        ]
        == 'Anna'
    )
    with pytest.raises(data.VocabularyError):
        data.plan_person_names(identities, set(identities), ['Anna'], hosts=everyone, seed=0)


def test_a_fixture_name_goes_only_to_an_identity_the_references_can_group() -> None:
    # w2: Sam, Mia and Leo landed on identities with no reference face (refused) or one in two photos, so
    # the product made no person for them and 5 sentences could not be served
    identities = [f'Person {i}' for i in range(10)]
    hosts = {'Person 3', 'Person 7'}
    for seed in range(20):
        named = data.plan_person_names(identities, set(), ['Anna', 'Ben'], hosts=hosts, seed=seed)
        assert {i for i, n in named.items() if n in ('Anna', 'Ben')} == hosts
    with pytest.raises(data.VocabularyError):
        data.plan_person_names(identities, set(), ['Anna', 'Ben', 'Cy'], hosts=hosts, seed=0)


def test_the_hosts_of_the_fixture_names_hold_the_faces_a_person_needs() -> None:
    boxed = {'Few': 2, 'Enough': 9, 'Refused': 0}
    photos = [
        {'kind': 'face', 'identity': i, 'main_box': [0, 0, 1, 1] if k < n else None}
        for i, n in boxed.items()
        for k in range(10)
    ]
    assert data.fixture_hosts(photos) == {'Enough'}


def test_geotagged_selection_covers_the_wanted_cameras_first_and_is_deterministic() -> None:
    rows = [{'file': f'{i:03d}.jpg', 'make': 'A', 'model': 'm'} for i in range(20)]
    rows += [
        {'file': 'z1.jpg', 'make': 'B', 'model': 'rare'},
        {'file': 'z2.jpg', 'make': 'C', 'model': 'rare2'},
    ]
    got = data.select_geotagged(rows, {('B', 'rare'), ('C', 'rare2'), ('D', 'absent')}, 5, seed=1)
    assert {r['file'] for r in got} >= {'z1.jpg', 'z2.jpg'}
    assert len(got) == 5
    assert got == data.select_geotagged(
        rows, {('B', 'rare'), ('C', 'rare2'), ('D', 'absent')}, 5, seed=1
    )


def test_a_library_lacking_what_the_sets_need_lists_the_sentences_and_is_not_refused() -> None:
    sets = real_sets()
    api = live_api({}, set())
    api.routes[lu.UNDERSTAND] = lambda q, **_: answer(
        [chip('date', 'x', 'yesterday', {'taken_from': '2026-12-02', 'taken_to': '2026-12-02'})]
    )
    ctx = lu.Ctx(api, 'p', None, sets, {})  # type: ignore[arg-type]
    lu.check_preconditions(ctx)
    assert ctx.not_in_library
    assert set(ctx.not_in_library) <= {r['id'] for r in sets.sentences}


# ------------------------------------------------------------------ the sheet and the bars


def test_the_walk_sheet_has_twenty_lines(tmp_path: Path) -> None:
    out = tmp_path / 'walk.csv'
    assert lu.main(['--walk-sheet', '--out', str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[0].split(',') == list(lu.WALK_COLUMNS)
    assert len(lines) == 1 + 20


def test_every_row_that_scores_has_a_registered_bar_and_the_stubs_are_not_built() -> None:
    for row in ('sentences', 'grounding', 'questions', 'privacy'):
        assert lu.bars_by_name(row)
    assert lu.ROW_BARS['sentences'][0].point == 0.90
    assert lu.ROW_BARS['questions'][0].point == 0.85
    for row in lu.STUB_ROWS:
        out = lu.row_not_built(row)
        assert out[0]['verdict'] == 'not_measured'
        assert out[0]['reason'].startswith('not built')


# ------------------------------------------------------------------ the project of a build and of a row


def test_build_binds_the_one_project_not_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'understand_manifest.json').write_text(
        json.dumps({'photos': [], 'references': {'refused': {}}})
    )
    bound: list[Any] = []

    class Recorder:
        def __init__(self, base_url: str, project: Any, **_: Any) -> None:
            bound.append(project)
            raise SystemExit(99)

    monkeypatch.setattr(lu, 'HttpApi', Recorder)
    with pytest.raises(SystemExit):
        lu.main(['--build', '--project', 'slug', '--work', str(tmp_path)])
    assert bound == ['slug']


def test_build_refuses_more_than_one_project(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        lu.main(['--build', '--project', 'a', '--project', 'b', '--work', str(tmp_path)])
    assert exc.value.code == 2


def test_the_languages_row_reads_no_understanding_manifest_and_runs_no_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_: lu.Ctx) -> None:
        raise AssertionError('the understanding library check ran')

    monkeypatch.setattr(lu, 'check_preconditions', refuse)
    api = FakeApi({})
    code = lu.main(
        ['--project', 'xm', '--work', str(tmp_path), '--row', 'languages'],
        api,
    )
    assert code == 8  # truth missing (no languages manifest yet), not a precondition error (3)


# ------------------------------------------------------------------ places and cameras as the product serves them


def live_api(
    places: dict[str, list[str]], models: set[str], understands: dict[str, str] | None = None
) -> FakeApi:
    """A library serving ``places`` by level (the names of ``GET {L}/places?level=``), camera models, and the place
    key ``understand`` reads a name as (``understands``)."""
    understands = understands or {}

    def served_places(level: str, **_: Any) -> Any:
        rows = [{'key': f'{level}:{n}', 'name': n, 'photo_count': 3} for n in places.get(level, [])]
        return {'level': level, 'places': rows, 'next_cursor': None}

    def facets(fields: list[str], camera_model: list[str] | None = None, **_: Any) -> Any:
        shown = [m for m in sorted(models) if camera_model is None or m in camera_model]
        return {
            'fields': {'camera_model': [{'value': m, 'label': m, 'count': 1} for m in shown]},
            'values_total': {'camera_model': len(shown)},
        }

    return FakeApi(
        {
            '/library/people': {'people': [], 'next_cursor': None},
            '/library/albums': {'albums': [], 'next_cursor': None},
            '/library/keywords': {'keywords': [], 'next_cursor': None},
            '/library/meanings': {'items': [], 'next_cursor': None},
            '/library/places': served_places,
            '/library/facets': facets,
            '/library/search/understand': lambda q, **_: {
                'chips': [{'kind': 'place', 'filter': {'place': [understands[q]]}}]
                if q in understands
                else []
            },
        }
    )


def test_a_region_the_product_understands_as_a_served_place_is_held_by_its_key() -> None:
    """'Algarve' is served as 'Faro' (admin1:PT.09): held once the product reads the name as that key, not before."""
    snapshot = {
        **VOCAB,
        'places': [{'key': 'admin1:PT.09', 'kind': 'admin1', 'name': 'Algarve'}],
        'cameras': [],
    }
    served = {'admin1': ['Faro']}
    assert data.live_held(live_api(served, set()), snapshot).places == set()
    api = live_api(served, set(), understands={'Algarve': 'admin1:Faro'})
    assert data.live_held(api, snapshot).places == {('admin1', 'Algarve')}


def test_a_place_is_held_when_the_places_route_serves_its_name_at_any_level() -> None:
    snapshot = {
        **VOCAB,
        'places': [
            {'key': 'admin1:US.CA', 'kind': 'admin1', 'name': 'California'},
            {'key': 'admin1:FR.11', 'kind': 'admin1', 'name': 'Ile-de-France'},
            {'key': 'locality:7', 'kind': 'locality', 'name': 'Paris'},
            {'key': 'admin1:PT.09', 'kind': 'admin1', 'name': 'Algarve'},
            {'key': 'locality:9', 'kind': 'locality', 'name': 'Tokyo'},
        ],
        'cameras': [],
    }
    # the product serves the accented name; a city is served as its districts (Paris 03 Temple), never 'Paris';
    # 'Algarve' is served at no level (its region is 'Faro'); a name at another level than the snapshot's counts
    api = live_api(
        {
            'admin1': ['California', 'Île-de-France', 'Faro', 'Tokyo'],
            'locality': ['Paris 03 Temple', 'Sakuragaokachō'],
        },
        set(),
    )
    held = data.live_held(api, snapshot)
    assert held.places == {
        ('admin1', 'California'),
        ('admin1', 'Ile-de-France'),
        ('locality', 'Tokyo'),
    }


def test_a_meaning_is_held_only_when_the_library_serves_it() -> None:
    # w9: the sentences row ran before the library's first meanings build, so every sentence with a meaning
    # chip was scored wrong instead of not servable
    snapshot = {**VOCAB, 'places': [], 'cameras': []}
    api = live_api({}, set())
    assert data.live_held(api, snapshot).meanings == set()
    api.routes['/library/meanings'] = {
        'items': [{'name': 'beach_day', 'label': 'Beach day'}],
        'next_cursor': None,
    }
    assert data.live_held(api, snapshot).meanings == {'beach_day'}


def test_an_event_meaning_is_held_when_the_list_serves_it_by_kind() -> None:
    # w12: GET /library/meanings serves theme, setting and utility unless `kind` is asked, while the
    # understander makes a chip for every event_kind meaning too: 12 sentences were left out as not servable
    snapshot = {**VOCAB, 'places': [], 'cameras': []}
    api = live_api({}, set())
    by_kind = {
        'theme': [{'name': 'sunset', 'label': 'Sunsets'}],
        'event_kind': [{'name': 'beach_day', 'label': 'Beach day'}],
    }

    def meanings(kind: list[str] | None = None, **_: Any) -> dict[str, Any]:
        asked = kind or ['theme', 'setting', 'utility']
        return {'items': [i for k in asked for i in by_kind.get(k, [])], 'next_cursor': None}

    api.routes['/library/meanings'] = meanings
    assert data.live_held(api, snapshot).meanings == {'sunset', 'beach_day'}


def test_the_build_waits_for_the_meanings_build(tmp_path: Path, monkeypatch: Any) -> None:
    manifest: dict[str, Any] = {'photos': []}
    (tmp_path / 'understand_manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(lu.refs, 'require_stamp', lambda _m: None)
    monkeypatch.setattr(lu, 'ingest', lambda *_a: [])
    monkeypatch.setattr(lu, 'group_people', lambda *_a: None)
    monkeypatch.setattr(lu.data, 'name_persons', lambda *_a: {})
    monkeypatch.setattr(lu.data, 'make_albums', lambda *_a: 0)
    monkeypatch.setattr(lu.data, 'make_keywords', lambda *_a: 0)
    waited: list[str] = []

    def wait_job(_api: Any, job: str, _timeout: float) -> str:
        waited.append(job)
        return 'succeeded'

    monkeypatch.setattr(lu, 'post_when_free', lambda _api, path, _b, _t: {'id': path})
    monkeypatch.setattr(lu, 'wait_job', wait_job)
    args = lu.build_parser().parse_args(['--project', 'p', '--work', str(tmp_path), '--build'])
    assert lu.build_library(args, FakeApi({})) == 0
    assert waited == [lu.MEANINGS_BUILD]


def test_the_build_writes_the_utility_truth_the_keep_out_row_reads(
    tmp_path: Path, monkeypatch: Any
) -> None:
    manifest = {
        'photos': [
            {'file': 'u00000.jpg', 'kind': 'utility', 'source_path': 'a/1.jpg'},
            {'file': '000001.jpg', 'kind': 'face', 'source_path': None},
        ]
    }
    (tmp_path / 'understand_manifest.json').write_text(json.dumps(manifest))
    utility = tmp_path / 'utility_photos'
    utility.mkdir()
    (utility / 'labels.csv').write_text(
        'path,source,class,confidence,licence\na/1.jpg,x,Receipt,1,l\n'
    )

    def stamp_ids(_api: Any, photos: list[dict[str, Any]], *_a: Any) -> list[Any]:
        for n, photo in enumerate(photos):
            photo['image_id'] = f'id{n}'
        return []

    monkeypatch.setattr(lu.refs, 'require_stamp', lambda _m: None)
    monkeypatch.setattr(lu, 'ingest', stamp_ids)
    monkeypatch.setattr(lu, 'group_people', lambda *_a: None)
    monkeypatch.setattr(lu.data, 'name_persons', lambda *_a: {})
    monkeypatch.setattr(lu.data, 'make_albums', lambda *_a: 0)
    monkeypatch.setattr(lu.data, 'make_keywords', lambda *_a: 0)
    monkeypatch.setattr(lu, 'post_when_free', lambda _api, path, _b, _t: {'id': path})
    monkeypatch.setattr(lu, 'wait_job', lambda *_a: 'succeeded')
    args = lu.build_parser().parse_args(
        ['--project', 'p', '--work', str(tmp_path), '--utility', str(utility), '--build']
    )
    assert lu.build_library(args, FakeApi({})) == 0
    truth = json.loads((tmp_path / lu.keep_out.TRUTH_FILE).read_text())
    assert truth['photos'] == [
        {'image_id': 'id0', 'file': 'a/1.jpg', 'set': 'utility', 'classes': ['receipt']},
        {'image_id': 'id1', 'file': '000001.jpg', 'set': 'face', 'classes': []},
    ]


def test_a_camera_is_held_when_the_model_facet_serves_the_model() -> None:
    snapshot = {**VOCAB, 'places': []}
    api = live_api({}, {'iPhone 14 Pro', 'X-T3 II'})
    held = data.live_held(api, snapshot)
    assert held.cameras == {('Apple', 'iPhone 14 Pro')}


def test_a_served_region_chip_compares_by_its_key() -> None:
    region = chip(
        'place',
        'California, United States',
        'California',
        {'place': ['admin1:US.CA']},
        'place:admin1:US.CA',
    )
    assert lu.served_keys(answer([region]), names()) == [('place', 'admin1:US.CA')]


def test_a_place_the_product_resolves_through_an_alias_is_the_expected_chip() -> None:
    # "Algarve" is typed; the product resolves it to Faro (admin1:PT.09) and serves the label of that key
    vocab = {
        **VOCAB,
        'places': [*VOCAB['places'], {'key': 'admin1:PT.09', 'kind': 'admin1', 'name': 'Algarve'}],
    }
    faro = chip(
        'place', 'Faro, Portugal', 'Algarve', {'place': ['admin1:PT.09']}, 'place:admin1:PT.09'
    )
    expected = {'id': 'H', 'chips': [{'kind': 'place', 'value': 'admin1:PT.09'}], 'words': []}
    assert lu.same_parse(expected, answer([faro]), vocab, names())
    other = chip('place', 'Lisboa, Portugal', 'Algarve', {'place': ['admin1:PT.14']})
    assert not lu.same_parse(expected, answer([other]), vocab, names())


def test_a_place_inside_a_rule_compares_by_its_key_on_both_sides() -> None:
    vocab = {
        **VOCAB,
        'places': [*VOCAB['places'], {'key': 'admin1:PT.09', 'kind': 'admin1', 'name': 'Algarve'}],
    }
    rule = json.dumps(
        {
            'match': 'any',
            'rules': [{'field': 'place', 'op': 'contains_any', 'value': ['admin1:PT.09']}],
        }
    )
    served = chip('rule', 'Advanced rule', 'Algarve or x', {'rule': rule}, 'rule:abc')
    want = {
        'id': 'R',
        'chips': [
            {
                'kind': 'rule',
                'value': {'match': 'any', 'parts': [['place', 'admin1:PT.09']]},
            }
        ],
        'words': [],
    }
    assert lu.same_parse(want, answer([served]), vocab, names())


# ------------------------------------------------------------------ the stack's day


def date_row(text: str, span: str) -> dict[str, Any]:
    return {'id': 'D', 'text': text, 'chips': [{'kind': 'date', 'value': span}], 'words': []}


def test_a_relative_date_span_is_read_at_the_stacks_day() -> None:
    vocab = real_sets().vocabulary  # library day 2026-07-15
    rows = [
        date_row('photos from yesterday', '2026-07-14..2026-07-14'),
        date_row('photos from 2 days ago', '2026-07-13..2026-07-13'),
        date_row('cats taken last winter', '2025-12-01..2026-02-28'),
        date_row('photos from June 2018', '2018-06-01..2018-06-30'),
    ]
    got, report = day_mod.rebase_rows(rows, vocab, dt.date(2026, 12, 3))
    assert [r['chips'][0]['value'] for r in got] == [
        '2026-12-02..2026-12-02',
        '2026-12-01..2026-12-01',
        '2025-12-01..2026-02-28',
        '2018-06-01..2018-06-30',
    ]
    assert report == {'date_spans_moved': 4, 'date_spans_kept_as_written': 0}


def test_a_span_the_date_rules_do_not_produce_is_kept_and_counted() -> None:
    vocab = real_sets().vocabulary
    got, report = day_mod.rebase_rows(
        [date_row('photos from yesterday', '1999-01-01..1999-01-01')], vocab, dt.date(2026, 12, 3)
    )
    assert got[0]['chips'][0]['value'] == '1999-01-01..1999-01-01'
    assert report == {'date_spans_moved': 0, 'date_spans_kept_as_written': 1}


def test_the_stacks_day_is_the_day_after_its_yesterday() -> None:
    yesterday = chip(
        'date', '2 Dec 2026', 'yesterday', {'taken_from': '2026-12-02', 'taken_to': '2026-12-02'}
    )
    assert day_mod.stack_day([yesterday]) == dt.date(2026, 12, 3)
    assert day_mod.stack_day([]) is None


def test_the_precondition_moves_the_sets_to_the_stacks_day_instead_of_refusing() -> None:
    api = live_api({}, set())
    api.routes[lu.UNDERSTAND] = lambda q, **_: answer(
        [chip('date', 'x', 'yesterday', {'taken_from': '2026-12-02', 'taken_to': '2026-12-02'})]
    )
    sets = data.Sets(
        real_sets().vocabulary, [date_row('yesterday', '2026-07-14..2026-07-14')], [], []
    )
    ctx = lu.Ctx(api, 'p', None, sets, {})  # type: ignore[arg-type]
    lu.check_preconditions(ctx)
    assert ctx.sets.sentences[0]['chips'][0]['value'] == '2026-12-02..2026-12-02'
    assert ctx.day == {
        'library_day': '2026-07-15',
        'stack_day': '2026-12-03',
        'date_spans_moved': 1,
        'date_spans_kept_as_written': 0,
    }


def test_pinning_the_day_leaves_questions_without_expected_chips_alone() -> None:
    api = FakeApi(
        {
            lu.UNDERSTAND: lambda q, **_: answer(
                [
                    chip(
                        'date',
                        'x',
                        'yesterday',
                        {'taken_from': '2026-12-02', 'taken_to': '2026-12-02'},
                    )
                ]
            )
        }
    )
    sets = real_sets()
    ctx = lu.Ctx(api, 'p', None, sets, {})  # type: ignore[arg-type]
    lu.pin_day(ctx)
    assert ctx.sets.questions == sets.questions
    assert ctx.day['stack_day'] == '2026-12-03'


def test_the_question_truth_reads_its_date_spans_at_the_day_the_stack_serves(
    tmp_path: Path,
) -> None:
    sets = real_sets()
    truth = tmp_path / 'questions_expected.jsonl'
    truth.write_text(
        json.dumps(
            {
                'id': 'QH006',
                'chips': [
                    {'kind': 'keyword', 'value': 'pizza'},
                    {'kind': 'date', 'value': '2026-06-01..2026-06-30'},
                ],
            }
        )
        + '\n'
    )
    ctx = lu.Ctx(FakeApi({}), 'p', None, sets, {}, questions_expected=truth)  # type: ignore[arg-type]
    ctx.day = {'stack_day': '2026-12-06'}
    chips = lu.question_truth_at_the_stack_day(ctx, truth)['QH006']['chips']
    assert {'kind': 'date', 'value': '2026-11-01..2026-11-30'} in chips
    assert {'kind': 'keyword', 'value': 'pizza'} in chips


# ------------------------------------------------------------------ what the library cannot serve


def test_a_sentence_needing_an_entry_the_library_lacks_is_listed_not_refused() -> None:
    sets = real_sets()
    held = held_of_snapshot(sets.vocabulary)
    gone = next(
        p['name']
        for p in sets.vocabulary['people']
        if any(
            c['kind'] == 'person'
            and {p['id']: p['name'] for p in sets.vocabulary['people']}[c['value']] == p['name']
            for r in sets.sentences
            for c in r['chips']
        )
    )
    held.people.discard(gone)
    listed = data.rows_not_in_library(sets.vocabulary, held, sets.sentences)
    assert listed
    assert all(gone in missing['people'] for missing in listed.values())
    assert (
        data.rows_not_in_library(sets.vocabulary, held_of_snapshot(sets.vocabulary), sets.sentences)
        == {}
    )


def sentences_ctx(work: Path, servable: int, not_in_library: int) -> lu.Ctx:
    rows = [{**EXPECTED, 'id': f'S{n}'} for n in range(servable + not_in_library)]
    api = FakeApi({lu.UNDERSTAND: lambda q, **_: answer([ANNA, ITALY, JUNE], 'pizza')})
    ctx = lu.Ctx(api, 'p', work, data.Sets(VOCAB, rows, [], []), {}, names=names())
    ctx.not_in_library = {
        f'S{servable + n}': {'people': ['Tina Fey']} for n in range(not_in_library)
    }
    return ctx


def test_fewer_servable_sentences_than_the_floor_are_not_measurable(tmp_path: Path) -> None:
    out = lu.row_sentences(
        sentences_ctx(tmp_path, servable=99, not_in_library=1), lu.bars_by_name('sentences')
    )
    first, silent, back = out
    assert lu.SENTENCES_FLOOR == 100
    assert first['verdict'] == 'not_measured'
    assert first['reason'] == 'not measurable: 99 of 100 servable'
    assert first['servable_subset_rate'] == 1.0
    assert first['fully_right_if_those_count_as_wrong'] == 0.99
    assert first['not_in_library'] == {'S99': {'people': ['Tina Fey']}}
    assert silent['verdict'] == 'not_measured'
    assert back['verdict'] != 'not_measured'  # the chips tested are enough on their own bar


def test_the_floor_of_servable_sentences_is_scored_against_the_unchanged_bar(
    tmp_path: Path,
) -> None:
    first = lu.row_sentences(
        sentences_ctx(tmp_path, servable=100, not_in_library=0), lu.bars_by_name('sentences')
    )[0]
    assert first['verdict'] == 'pass'
    assert first['n'] == 100
    assert first['servable'] == 100


def test_the_sentence_bars_keep_the_sample_floor_of_the_card() -> None:
    assert {b.min_photos for b in lu.ROW_BARS['sentences'][:2]} == {100}


def test_the_printed_not_measurable_row_still_names_the_rates_and_the_sentences_left_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lu.print_row(
        {
            'bar': 'sentences_fully_right', 'verdict': 'not_measured',
            'reason': 'not measurable: 67 of 100 servable', 'sentences_in_the_sets': 100,
            'servable': 67, 'servable_subset_rate': 0.64, 'fully_right_if_those_count_as_wrong': 0.43,
            'not_in_library': {'S2': {'people': ['Tina Fey']}},
            'library_names_that_are_words_of_the_texts': {}, 'right_after_one_pick': 0, 'wrong': [],
        }
    )  # fmt: skip
    out = capsys.readouterr().out
    assert 'not measurable: 67 of 100 servable' in out
    assert '"servable_subset_rate": 0.64' in out
    assert '"S2": {"people": ["Tina Fey"]}' in out


def test_a_printed_scored_row_names_the_per_query_hits_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lu.print_row(
        {
            'bar': 'languages_r10_pe_es', 'verdict': 'pass', 'k': 9, 'n': 10, 'rate': 0.9,
            'lower95': 0.6, 'upper95': 0.98, 'hits_file': '/w/languages_hits.jsonl',
        }
    )  # fmt: skip
    assert 'hits /w/languages_hits.jsonl' in capsys.readouterr().out


# ------------------------------------------------------------------ naming people from curated references


def reference_manifest(refused: dict[str, str]) -> dict[str, Any]:
    box = [0.1, 0.1, 0.3, 0.3]
    photos = [
        {'file': f'{who}{n}.jpg', 'identity': who, 'image_id': f'{who}{n}', 'main_box': box}
        for who in ('Anna', 'Bob')
        for n in range(3)
    ]
    return {
        'person_names': {'Anna': 'Anna', 'Bob': 'Bob'},
        'photos': photos,
        'references': {'file': 'refs.json', 'sha256': 'x', 'refused': refused},
    }


def photo_routes() -> dict[str, Any]:
    routes: dict[str, Any] = {
        f'/library/photos/{who}{n}': {
            'faces': [{'box': [0.1, 0.1, 0.3, 0.3], 'person_id': f'p{who}'}]
        }
        for who in ('Anna', 'Bob')
        for n in range(3)
    }
    routes |= {
        f'/library/people/p{who}': {'name': 'unnamed', 'revision': 1} for who in ('Anna', 'Bob')
    }
    return routes


def test_naming_refuses_a_manifest_not_made_from_curated_references() -> None:
    manifest = reference_manifest({})
    del manifest['references']
    with pytest.raises(refs.ReferencesError):
        data.name_persons(FakeApi(photo_routes()), manifest)


def test_an_identity_the_references_refused_is_listed_and_never_named() -> None:
    api = FakeApi(photo_routes())
    report = data.name_persons(api, reference_manifest({'Bob': 'no verified reference for Bob'}))
    assert report['not_in_library'] == {'Bob': 'no verified reference for Bob'}
    assert report['named'] == 1
    assert [path for path, _ in api.calls if path == '/library/people/pAnna'] != []
    assert not any('pBob' in path or 'Bob' in path for path, _ in api.calls)


def test_an_identity_shown_in_too_few_photos_is_not_counted_as_a_grouping_failure() -> None:
    manifest = reference_manifest({})
    bob = [p for p in manifest['photos'] if p['identity'] == 'Bob']
    bob[0]['main_box'] = None
    routes = photo_routes() | {
        f'/library/photos/Anna{n}': {'faces': [{'box': [0.1, 0.1, 0.3, 0.3], 'person_id': None}]}
        for n in range(3)
    }
    report = data.name_persons(FakeApi(routes), manifest)
    assert report['too_few_faces'] == {'Bob': 2}
    assert report['not_grouped'] == ['Anna']
    assert report['named'] == 0


def test_prepare_needs_the_curated_references() -> None:
    with pytest.raises(SystemExit) as exc:
        lu.main(
            ['--prepare', '--work', 'w', '--commons', 'c', '--utility', 'u', '--fill', 'f',
             '--fill-annotations', 'a', '--geotagged', 'g']
        )  # fmt: skip
    assert exc.value.code == 2


def test_build_refuses_a_manifest_without_the_references_stamp_before_any_ingest(
    tmp_path: Path,
) -> None:
    (tmp_path / 'understand_manifest.json').write_text(json.dumps({'photos': []}))
    api = FakeApi({})
    assert lu.main(['--build', '--project', 'p', '--work', str(tmp_path)], api) == 8
    assert api.calls == []
