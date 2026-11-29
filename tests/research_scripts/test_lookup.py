"""Run RQ12: reply parsing, the judge merge and the stratified split (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.research.lookup import ask, score


def _item(s: str, n: int) -> score.Item:
    return score.Item(f'{s}/{n}', s, Path(f'{s}{n}.jpg'), f'label{n}')


@pytest.mark.parametrize(
    'text',
    [
        '',
        'not json',
        '[{"name": "oak", "sure": true}]',
        '{"scientific_name": "x", "sure": true}',
        '{"name": "  "}',
        '"oak"',
        '{"a":1} {"b":2}',
    ],
)
def test_unusable_reply_is_never_right(text: str) -> None:
    reply = score.parse_reply(text)
    assert reply is None
    assert score.outcome(reply, True) == 'unusable'
    assert score.outcome(reply, False) == 'unusable'


def test_fenced_object_parses() -> None:
    r = score.parse_reply(
        '```json\n{"name": "Oak", "scientific_name": "Quercus", "sure": true}\n```'
    )
    assert r == score.Reply('Oak', 'Quercus', True)


def test_not_sure_with_wrong_name_is_not_wrong_sure() -> None:
    for text in (
        '{"name": "daisy", "scientific_name": "", "sure": false}',
        '{"name": "not sure", "sure": true}',
    ):
        assert score.outcome(score.parse_reply(text), False) == 'wrong_unsure'
    assert (
        score.outcome(score.parse_reply('{"name": "daisy", "sure": true}'), False) == 'wrong_sure'
    )
    s = score.summarise(
        [{'set': 'cub', 'outcome': 'wrong_unsure'}, {'set': 'cub', 'outcome': 'right'}]
    )
    assert s['wrong_sure']['k'] == 0
    assert s['right']['k'] == 1


def test_split_keeps_set_shares_in_both_halves() -> None:
    items = (
        [_item('plantnet', i) for i in range(200)]
        + [_item('landmark', i) for i in range(100)]
        + [_item('cub', i) for i in range(100)]
    )
    tune, held = score.stratified_split(items)
    assert len(tune) == 100
    assert len(held) == 300
    for s, n_tune, n_held in (('plantnet', 50, 150), ('landmark', 25, 75), ('cub', 25, 75)):
        assert sum(i.set == s for i in tune) == n_tune
        assert sum(i.set == s for i in held) == n_held
    assert not {i.key for i in tune} & {i.key for i in held}
    assert score.stratified_split(items) == (tune, held)


def test_judge_merge_agreement_dispute_and_settlement() -> None:
    a = {'c1': True, 'c2': True, 'c3': False, 'c4': True}
    b = {'c1': True, 'c2': False, 'c3': False}
    verdicts, open_cases = score.merge_judges(a, b)
    assert verdicts == {'c1': True, 'c3': False}
    assert open_cases == ['c2', 'c4']
    verdicts, open_cases = score.merge_judges(a, b, {'c2': False})
    assert verdicts['c2'] is False
    assert open_cases == ['c4']


def test_bar_uses_registered_numbers() -> None:
    ok = {'right': {'rate': 0.70}, 'wrong_sure': {'rate': 0.10}}
    assert score.bar_met(ok)
    assert not score.bar_met({'right': {'rate': 0.69}, 'wrong_sure': {'rate': 0.0}})
    assert not score.bar_met({'right': {'rate': 0.9}, 'wrong_sure': {'rate': 0.11}})


def test_request_forms_and_resume(tmp_path: Path) -> None:
    assert ask.response_format('json_object') == {'type': 'json_object'}
    rf = ask.response_format('json_schema')
    assert rf['json_schema']['name']
    assert rf['json_schema']['schema']['required'] == [
        'name',
        'scientific_name',
        'sure',
    ]
    body = ask.build_body(b'x', 'm', 'json_object', {'enable_thinking': False})
    assert body['messages'][1]['content'][0]['text'] == ask.QUESTION
    assert body['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    p = tmp_path / 'raw.jsonl'
    p.write_text(
        '\n'.join(
            json.dumps(r)
            for r in [
                {'key': 'a', 'content': '{}'},
                {'key': 'b', 'error': 'x'},
                {'key': 'c', 'error': 'x'},
                {'key': 'c', 'content': '{}'},
            ]
        )
    )
    assert ask.done_keys(p) == {'a', 'c'}
