"""Question model of run RQ2 (scripts/research/question_model): every expected value is worked out beside it."""

from __future__ import annotations

import datetime as dt
import json
import sys
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.question_model import ask, ground as g, score as sc
from scripts.research.sentence_parser import parse as sp


if TYPE_CHECKING:
    from pathlib import Path


def ctx(question: str, **over: Any) -> g.Context:
    base: dict[str, Any] = {
        'question': question,
        'placeholders': {
            '[person 1]': ('person', 'P152'),
            '[place 1]': ('place', 'locality:2989799'),
            '[keyword 1]': ('keyword', 'garden'),
        },
        'classes': frozenset({'cat', 'dog', 'car'}),
        'keywords': frozenset({'garden', 'beach'}),
        'date_ranges': (('2025-06-01', '2025-08-31'),),
    }
    base.update(over)
    return g.Context(**base)


def cond(field: str, op: str, value: Any) -> dict[str, Any]:
    return {'field': field, 'op': op, 'value': value}


def rule(*conds: dict[str, Any], match: str = 'all') -> dict[str, Any]:
    return {'match': match, 'rules': list(conds)}


# ---------------------------------------------------------------- grounding


def test_year_the_question_does_not_hold_is_refused() -> None:
    bad = g.ground(rule(cond('year', 'in', ['2018'])), ctx('photos of Ben from 2019'))
    assert bad is not None
    assert bad.path == 'rules[0].value'
    assert g.ground(rule(cond('year', 'in', ['2019'])), ctx('photos of Ben from 2019')) is None


def test_year_inside_a_date_the_rules_derive_is_grounded() -> None:
    # "last summer" is June to August 2025 in the library of the tests
    assert g.ground(rule(cond('year', 'in', ['2025'])), ctx('pictures from last summer')) is None
    assert (
        g.ground(rule(cond('year', 'in', ['2024'])), ctx('pictures from last summer')) is not None
    )


def test_taken_at_must_be_a_derived_range_or_a_whole_typed_year() -> None:
    q = ctx('pictures from last summer')
    assert g.ground(rule(cond('taken_at', 'between', ['2025-06-01', '2025-08-31'])), q) is None
    assert g.ground(rule(cond('taken_at', 'between', ['2025-06-01', '2025-09-30'])), q) is not None
    typed = ctx('pictures from 2019', date_ranges=())
    assert g.ground(rule(cond('taken_at', 'between', ['2019-01-01', '2019-12-31'])), typed) is None
    assert (
        g.ground(rule(cond('taken_at', 'between', ['2018-01-01', '2018-12-31'])), typed) is not None
    )


def test_a_placeholder_for_its_own_field_is_accepted() -> None:
    q = ctx('photos of [person 1] in [place 1]')
    assert g.ground(rule(cond('person', 'contains_all', ['[person 1]'])), q) is None
    assert g.ground(rule(cond('place', 'contains_any', ['[place 1]'])), q) is None
    assert g.ground(rule(cond('keyword', 'contains_all', ['[keyword 1]'])), q) is None


def test_a_placeholder_for_another_field_is_refused() -> None:
    q = ctx('photos of [person 1] in [place 1]')
    assert g.ground(rule(cond('place', 'contains_any', ['[person 1]'])), q) is not None
    assert g.ground(rule(cond('person', 'contains_all', ['[person 9]'])), q) is not None


def test_an_id_or_key_typed_by_the_model_is_refused() -> None:
    q = ctx('photos of [person 1] in [place 1]')
    assert g.ground(rule(cond('person', 'contains_all', ['P152'])), q) is not None
    assert g.ground(rule(cond('person', 'contains_all', ['Ben'])), q) is not None
    assert g.ground(rule(cond('place', 'contains_any', ['locality:2989799'])), q) is not None
    assert g.ground(rule(cond('place', 'contains_any', ['country:IT'])), q) is not None


def test_class_and_keyword_values_must_be_held_by_the_library() -> None:
    q = ctx('cats at the beach')
    assert g.ground(rule(cond('class_name', 'contains_all', ['cat'])), q) is None
    assert g.ground(rule(cond('class_name', 'contains_all', ['unicorn'])), q) is not None
    assert g.ground(rule(cond('keyword', 'contains_all', ['beach'])), q) is None
    assert g.ground(rule(cond('keyword', 'contains_all', ['sunset'])), q) is not None


def test_text_value_must_be_a_substring_of_the_folded_question() -> None:
    q = ctx('pictures with “Café OPEN” written on them')
    assert g.ground(rule(cond('text', 'matches', 'cafe open')), q) is None
    assert g.ground(rule(cond('text', 'matches', 'open late')), q) is not None
    assert g.ground(rule(cond('text', 'matches', 'closed')), q) is not None


def test_favourite_needs_a_favourite_word() -> None:
    fav = rule(cond('favourite', 'is', True))
    assert g.ground(fav, ctx('show my favourite pictures')) is None
    assert g.ground(fav, ctx('the ones I starred')) is None
    assert g.ground(fav, ctx('pictures of cats')) is not None
    assert g.ground(rule(cond('favourite', 'is', False)), ctx('my favourite pictures')) is not None


def test_one_ungrounded_value_in_a_nested_group_refuses_the_whole_reply() -> None:
    nested = rule(
        cond('class_name', 'contains_all', ['cat']),
        {'group': rule(cond('year', 'in', ['2018']), match='any')},
    )
    bad = g.ground(nested, ctx('cats'))
    assert bad is not None
    assert bad.path == 'rules[1].group.rules[0].value'


def test_a_field_the_question_path_does_not_serve_is_refused() -> None:
    assert g.ground(rule(cond('archived', 'is', True)), ctx('archived pictures')) is not None


# ---------------------------------------------------------------- building the requests


@pytest.fixture(scope='module')
def vocab() -> dict[str, Any]:
    return json.loads((ask.SETS / 'vocabulary.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def ix(vocab: dict[str, Any]) -> sp.Index:
    return sp.build_index(vocab)


def record(text: str, vocab: dict[str, Any], ix: sp.Index, form: str = 'json_object') -> dict:
    return ask.build_record({'id': 'T1', 'text': text}, vocab, ix, form=form, use_dateparser=False)


def test_names_and_places_become_placeholders_and_dates_stay(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('Show me my favourite pictures of Rome with Ben this summer.', vocab, ix)
    assert (
        rec['masked'] == 'Show me my favourite pictures of [place 1] with [person 1] this summer.'
    )
    assert rec['placeholders'] == {
        '[place 1]': {'field': 'place', 'value': 'locality:2989799'},
        '[person 1]': {'field': 'person', 'value': 'P152'},
    }
    assert rec['date_ranges'] == [['2026-06-01', '2026-08-31']]
    user = rec['messages'][1]
    assert user == {'role': 'user', 'content': rec['masked']}
    sent = json.dumps(rec['messages'])
    assert 'Rome' not in sent
    assert 'Ben' not in sent


def test_a_multi_word_name_is_one_placeholder_and_a_repeat_reuses_it(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('pictures of New York, then more of New York and Rome', vocab, ix)
    assert rec['masked'] == 'pictures of [place 1], then more of [place 1] and [place 2]'
    assert list(rec['placeholders']) == ['[place 1]', '[place 2]']


def test_words_the_parser_did_not_resolve_are_sent_as_typed(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('find pictures of Ana at the cafe with Ben', vocab, ix)
    assert 'Ana' in rec['masked']
    assert '[person 1]' in rec['masked']


def test_system_line_has_the_grammar_the_person_and_place_fields_and_one_line_per_placeholder(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('Rome with Ben and Garden', vocab, ix)
    system = rec['messages'][0]['content']
    assert system.startswith('You turn a few words about photos into a filter.')
    assert 'Today is 2026-07-15.' in system
    for field in (
        'taken_at',
        'year',
        'favourite',
        'class_name',
        'keyword',
        'text',
        'person',
        'place',
    ):
        assert f'- {field} (' in system
    assert '[place 1]' in system
    assert '[person 1]' in system
    assert '[album 1]' in system
    assert 'Rome' not in system
    assert 'Ben' not in system


def test_the_two_request_forms(vocab: dict[str, Any], ix: sp.Index) -> None:
    plain = record('cats', vocab, ix, 'json_object')
    assert plain['response_format'] == {'type': 'json_object'}
    schema = record('cats', vocab, ix, 'json_schema')['response_format']
    assert schema['type'] == 'json_schema'
    assert schema['json_schema']['name'] == 'library_rule'
    body = schema['json_schema']['schema']
    assert body['required'] == ['rule']
    assert '$defs' in body
    assert 'guided_json' not in json.dumps(schema)


def test_request_kwargs_are_greedy_bounded_and_thinking_off_only_when_asked(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('cats', vocab, ix)
    kw = ask.request_kwargs(rec, 'm', thinking_off=False)
    assert kw['model'] == 'm'
    assert kw['temperature'] == 0
    assert kw['max_tokens'] == 1024
    assert kw['response_format'] == {'type': 'json_object'}
    assert 'extra_body' not in kw
    off = ask.request_kwargs(rec, 'm', thinking_off=True)
    assert off['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}


# ---------------------------------------------------------------- sending


def test_send_all_is_resumable_and_asks_again_after_an_error(tmp_path: Path) -> None:
    out = tmp_path / 'replies.jsonl'
    out.write_text(
        json.dumps({'id': 'A', 'form': 'f', 'content': '{}', 'error': None})
        + '\n'
        + json.dumps({'id': 'B', 'form': 'f', 'content': None, 'error': 'APITimeoutError'})
        + '\n',
        encoding='utf-8',
    )
    asked: list[str] = []

    def one(rec: dict[str, Any]) -> dict[str, Any]:
        asked.append(rec['id'])
        return {'id': rec['id'], 'form': rec['form'], 'content': '{"rule": null}', 'error': None}

    recs = [{'id': i, 'form': 'f'} for i in ('A', 'B', 'C')]
    assert ask.send_all(recs, out, one, workers=1) == 2
    assert asked == ['B', 'C']
    assert ask.send_all(recs, out, one, workers=2) == 0
    last = ask.last_replies(out)
    assert sorted(last) == [('A', 'f'), ('B', 'f'), ('C', 'f')]
    assert last[('B', 'f')]['error'] is None


def test_the_client_gets_its_own_timeout_and_retry_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)

    class FakeModule:
        OpenAI = FakeOpenAI

    monkeypatch.setitem(sys.modules, 'openai', FakeModule)
    ask.make_client('http://h:1/v1', timeout=30.0, max_retries=1)
    assert seen == {
        'base_url': 'http://h:1/v1',
        'api_key': 'EMPTY',
        'timeout': 30.0,
        'max_retries': 1,
    }


def test_complete_records_the_reply_its_time_and_the_error_type() -> None:
    class Msg:
        content = '{"rule": null}'

    class Choice:
        message = Msg()
        finish_reason = 'stop'

    class Resp:
        choices = (Choice(),)

    class Completions:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.kwargs: dict[str, Any] = {}

        def create(self, **kw: Any) -> Any:
            self.kwargs = kw
            if self.fail:
                raise TimeoutError('slow')
            return Resp()

    def client(fail: bool) -> Any:
        comp = Completions(fail)
        chat = type('Chat', (), {'completions': comp})
        return type('C', (), {'chat': chat})(), comp

    rec = {
        'id': 'Q',
        'form': 'json_object',
        'messages': [],
        'response_format': {'type': 'json_object'},
    }
    ok_client, comp = client(False)
    row = ask.complete(ok_client, 'm', rec, thinking_off=False, errors=(TimeoutError,))
    assert row['content'] == '{"rule": null}'
    assert row['error'] is None
    assert row['finish_reason'] == 'stop'
    assert row['seconds'] >= 0
    assert comp.kwargs['model'] == 'm'
    bad_client, _ = client(True)
    row = ask.complete(bad_client, 'm', rec, thinking_off=False, errors=(TimeoutError,))
    assert row['content'] is None
    assert row['error'] == 'TimeoutError'


# ---------------------------------------------------------------- the quiet hold


def test_percentiles_by_nearest_rank() -> None:
    xs = [float(i) for i in range(1, 101)]
    assert ask.percentile(xs, 50) == 50.0
    assert ask.percentile(xs, 95) == 95.0
    assert ask.percentile([2.0], 95) == 2.0


def test_nvidia_smi_compute_app_rows_are_parsed_per_process() -> None:
    text = '1234, VLLM::EngineCore, 21500, GPU-aaa\n88, tritonserver, 3100, GPU-aaa\n'
    assert ask.parse_compute_apps(text) == [
        {'pid': 1234, 'name': 'VLLM::EngineCore', 'used_mib': 21500, 'gpu_uuid': 'GPU-aaa'},
        {'pid': 88, 'name': 'tritonserver', 'used_mib': 3100, 'gpu_uuid': 'GPU-aaa'},
    ]
    assert ask.parse_compute_apps('') == []
    assert ask.compute_apps_command(2)[:2] == [
        'nvidia-smi',
        '--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid',
    ]


# ---------------------------------------------------------------- the dry run


def test_build_and_the_dry_send_write_requests_without_a_model(tmp_path: Path) -> None:
    reqs = tmp_path / 'requests.jsonl'
    rc = ask.main(
        [
            'build',
            '--set',
            'tune',
            '--limit',
            '3',
            '--form',
            'json_schema',
            '--no-dateparser',
            '--out',
            str(reqs),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in reqs.read_text(encoding='utf-8').splitlines()]
    assert [r['id'] for r in rows] == ['QT001', 'QT002', 'QT003']
    bodies = tmp_path / 'bodies.jsonl'
    rc = ask.main(
        [
            'send',
            '--requests',
            str(reqs),
            '--model',
            'm',
            '--no-thinking',
            '--dry-run',
            '--out',
            str(bodies),
        ]
    )
    assert rc == 0
    out = [json.loads(line) for line in bodies.read_text(encoding='utf-8').splitlines()]
    assert len(out) == 3
    assert out[0]['model'] == 'm'
    assert out[0]['response_format']['type'] == 'json_schema'
    assert out[0]['extra_body']['chat_template_kwargs'] == {'enable_thinking': False}


# ---------------------------------------------------------------- scoring

PH = {
    '[person 1]': ('person', 'P152'),
    '[person 2]': ('person', 'P003'),
    '[place 1]': ('place', 'locality:2989799'),
    '[place 2]': ('place', 'locality:3006717'),
}


def reply(r: Any) -> str:
    return json.dumps({'rule': r})


def verdict(content: str | None, question: str = 'my favourite pictures of cats') -> sc.Verdict:
    return sc.check_reply(content, ctx(question), ask.usable_fields())


def test_a_reply_that_is_not_one_json_object_is_refused_and_not_right() -> None:
    for bad in (None, '', 'sure, here you go', '[1, 2]', '"rule"', '{"rule": '):
        v = verdict(bad)
        assert v.kind == 'refused', bad
    assert verdict('```json\n{"rule": null}\n```').kind == 'empty'
    assert verdict('{"rule": null}').kind == 'empty'


def test_an_invalid_or_ungrounded_rule_is_refused_with_its_reason_and_path() -> None:
    invented = verdict(reply(rule(cond('colour', 'is', 'red'))))
    assert (invented.kind, invented.reason) == ('refused', 'invalid')
    year = verdict(reply(rule(cond('year', 'in', ['1999']))))
    assert (year.kind, year.reason, year.path) == ('refused', 'ungrounded', 'rules[0].value')
    fine = verdict(reply(rule(cond('favourite', 'is', True))))
    assert fine.kind == 'ok'
    assert fine.rule == rule(cond('favourite', 'is', True))


def expected(*chips: tuple[str, Any]) -> list[dict[str, Any]]:
    return [{'kind': k, 'value': v} for k, v in chips]


def test_a_flat_all_reply_becomes_typed_chips_merged_with_the_parser_chips() -> None:
    parser = expected(('class', 'cat'), ('date', '2025-06-01..2025-08-31'))
    r = rule(
        cond('favourite', 'is', True),
        cond('class_name', 'contains_all', ['cat']),
        cond('person', 'contains_all', ['[person 1]']),
        cond('text', 'matches', 'Open Late'),
    )
    got = sc.final_chips(parser, r, PH)
    assert sc.keys(got) == sc.keys(
        expected(
            ('class', 'cat'),
            ('date', '2025-06-01..2025-08-31'),
            ('favourite', True),
            ('person', 'P152'),
            ('text', 'open late'),
        )
    )


def test_an_any_reply_that_equals_the_expected_rule_is_right_as_one_rule_chip() -> None:
    want = expected(('rule', {'match': 'any', 'parts': [['class', 'cat'], ['class', 'dog']]}))
    r = rule(cond('class_name', 'contains_any', ['dog', 'cat']))
    assert sc.keys(sc.final_chips([], r, PH)) == sc.keys(want)
    assert sc.keys(
        sc.final_chips(
            [],
            {
                'match': 'any',
                'rules': [
                    cond('class_name', 'contains_all', ['cat']),
                    cond('class_name', 'contains_all', ['dog']),
                ],
            },
            PH,
        )
    ) == sc.keys(want)
    other = rule(cond('class_name', 'contains_any', ['cat', 'car']))
    assert sc.keys(sc.final_chips([], other, PH)) != sc.keys(want)


def test_a_rule_chip_replaces_the_parser_chips_it_holds_and_a_nested_reply_is_never_equal() -> None:
    parser = expected(('class', 'cat'), ('place', 'locality:2989799'))
    r = rule(cond('class_name', 'contains_none', ['cat']))
    got = sc.final_chips(parser, r, PH)
    assert sc.keys(got) == sc.keys(
        expected(
            ('place', 'locality:2989799'), ('rule', {'match': 'none', 'parts': [['class', 'cat']]})
        )
    )
    nested = {
        'match': 'all',
        'rules': [{'group': rule(cond('class_name', 'contains_any', ['cat', 'dog']))}],
    }
    only = sc.final_chips([], nested, PH)
    assert [c['kind'] for c in only] == ['rule']
    assert sc.keys(only) != sc.keys(
        expected(('rule', {'match': 'any', 'parts': [['class', 'cat'], ['class', 'dog']]}))
    )


def test_two_people_any_is_person_any_and_two_places_any_are_two_place_chips() -> None:
    people = rule(cond('person', 'contains_any', ['[person 1]', '[person 2]']))
    assert sc.keys(sc.final_chips([], people, PH)) == sc.keys(
        expected(('person_any', ['P152', 'P003']))
    )
    places = rule(cond('place', 'contains_any', ['[place 1]', '[place 2]']))
    assert sc.keys(sc.final_chips([], places, PH)) == sc.keys(
        expected(('place', 'locality:2989799'), ('place', 'locality:3006717'))
    )


def test_a_year_is_a_whole_year_date_chip() -> None:
    got = sc.final_chips([], rule(cond('year', 'in', ['2019'])), PH)
    assert sc.keys(got) == sc.keys(expected(('date', '2019-01-01..2019-12-31')))


def test_arm_0_on_a_question_with_no_vocabulary_word_gives_its_words_only(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = record('Find me something blurry and strange', vocab, ix)
    assert rec['parser']['chips'] == []
    assert rec['parser']['words'] == ['something', 'blurry', 'strange']
    row = sc.judge({'id': 'T1', 'chips': []}, rec['parser']['chips'], verdict_kind='arm0')
    assert row['right'] is True
    assert (
        sc.judge({'id': 'T1', 'chips': expected(('favourite', True))}, [], verdict_kind='arm0')[
            'right'
        ]
        is False
    )


def test_a_refused_reply_is_not_right_strictly_and_shows_the_parser_chips_as_shown() -> None:
    parser = expected(('class', 'cat'))
    refused = sc.Verdict('refused', reason='ungrounded', path='rules[0].value')
    out = sc.judge_reply({'id': 'T1', 'chips': parser}, parser, refused, PH)
    assert out['right_strict'] is False
    assert out['right_shown'] is True
    empty = sc.judge_reply({'id': 'T1', 'chips': parser}, parser, sc.Verdict('empty'), PH)
    assert empty['right_strict'] is True
    assert empty['right_shown'] is True


def test_summary_has_wilson_intervals_and_a_paired_difference_to_arm_0() -> None:
    arm0 = [True] * 60 + [False] * 40
    model = [True] * 90 + [False] * 10
    s = sc.summarise(model, arm0)
    assert s['right'] == 90
    assert s['n'] == 100
    assert s['wilson'][0] < 0.9 < s['wilson'][1]
    assert abs(s['paired']['delta'] - 0.30) < 1e-9
    assert s['paired']['lo'] > 0
    assert sc.summarise(arm0, arm0)['paired']['delta'] == 0


def test_the_expected_files_cover_every_question_once() -> None:
    for name in ('tune', 'heldout'):
        questions = sc.load(ask.SETS / f'questions_{name}.jsonl')
        want = sc.load(ask.SETS / f'questions_expected_{name}.jsonl')
        assert [q['id'] for q in questions] == [w['id'] for w in want]


# ---------------------------------------------------------------- arm B of run RQ1 (sentences, the product's path today)


def arm_b_record(text: str, vocab: dict[str, Any], ix: sp.Index) -> dict[str, Any]:
    return ask.build_arm_b_record({'id': 'S1', 'text': text}, vocab, ix, use_dateparser=False)


def test_arm_b_sends_the_sentence_as_typed_with_the_product_system_line_only(
    vocab: dict[str, Any], ix: sp.Index
) -> None:
    rec = arm_b_record('Anna in Rome last summer', vocab, ix)
    system, user = rec['messages']
    assert user == {'role': 'user', 'content': 'Anna in Rome last summer'}
    assert rec['placeholders'] == {}
    assert rec['arm'] == 'B'
    assert rec['response_format'] == {'type': 'json_object'}
    assert system['content'] == ask._repository().rule_system(dt.date(2026, 7, 15))
    assert '- person (' not in system['content']
    assert '[person 1]' not in system['content']


def test_build_sentences_writes_the_sentence_set_as_arm_b_requests(tmp_path: Path) -> None:
    out = tmp_path / 'b.jsonl'
    argv = ['build', '--sentences', '--set', 'tune', '--limit', '2', '--no-dateparser']
    assert ask.main([*argv, '--out', str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert [r['id'] for r in rows] == ['S001', 'S002']
    assert rows[0]['messages'][1]['content'] == 'pizza in Italy 2019'
    assert {r['arm'] for r in rows} == {'B'}


def write_arm_b(tmp_path: Path, replies: dict[str, Any]) -> tuple[Path, Path]:
    reqs, reps = tmp_path / 'req.jsonl', tmp_path / 'rep.jsonl'
    ask.main(
        [
            'build',
            '--sentences',
            '--set',
            'tune',
            '--limit',
            '3',
            '--no-dateparser',
            '--out',
            str(reqs),
        ]
    )
    reps.write_text(
        ''.join(
            json.dumps({'id': i, 'form': 'json_object', 'content': c, 'error': None}) + '\n'
            for i, c in replies.items()
        ),
        encoding='utf-8',
    )
    return reqs, reps


def test_arm_b_scores_the_model_chips_alone_in_rq1_terms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # S001 "pizza in Italy 2019": expected keyword pizza, place country:IT, date 2019
    right_part = reply(
        rule(cond('keyword', 'contains_all', ['pizza']), cond('year', 'in', ['2019']))
    )
    reqs, reps = write_arm_b(
        tmp_path, {'S001': right_part, 'S002': '{"rule": null}', 'S003': 'not json'}
    )
    out = tmp_path / 's.json'
    assert (
        sc.main(
            [
                'sentences',
                '--set',
                'tune',
                '--requests',
                str(reqs),
                '--replies',
                str(reps),
                '--out',
                str(out),
            ]
        )
        == 0
    )
    summary = json.loads(out.read_text(encoding='utf-8'))['summary']
    assert summary['arm'] == 'B'
    assert summary['n'] == 3
    assert summary['fully_right'] == 0
    assert summary['wilson95'][0] == 0.0
    kinds = summary['per_kind']
    assert kinds['keyword']['tp'] == 1
    assert kinds['date']['tp'] == 1
    assert kinds['place']['recall'] == 0.0
    assert kinds['person']['recall'] == 0.0
    assert summary['empty'] == 1
    assert summary['refused_by_reason'] == {'not_json_object': 1}
    assert capsys.readouterr().out.startswith('{')


def test_arm_b_accepts_what_the_product_accepts_and_counts_what_grounding_would_refuse(
    tmp_path: Path,
) -> None:
    # the product's check (validate only) takes year 1999 that the sentence never names
    wrong = reply(rule(cond('keyword', 'contains_all', ['pizza']), cond('year', 'in', ['1999'])))
    person = reply(rule(cond('person', 'contains_all', ['Anna'])))
    reqs, reps = write_arm_b(tmp_path, {'S001': wrong, 'S002': person, 'S003': '{"rule": null}'})
    out = tmp_path / 's.json'
    sc.main(
        [
            'sentences',
            '--set',
            'tune',
            '--requests',
            str(reqs),
            '--replies',
            str(reps),
            '--out',
            str(out),
        ]
    )
    summary = json.loads(out.read_text(encoding='utf-8'))['summary']
    assert summary['refused_by_reason'] == {'invalid': 1}
    assert summary['would_be_refused_by_grounding'] == 1
    rows = json.loads(out.read_text(encoding='utf-8'))['rows']
    assert rows[0]['invented']
