"""The hosted sheet judge: what is sent, what is refused before sending, and what counts as an answer.

The SDK is the real one on a fake transport, so the request is the one the API would get.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anthropic
import httpx2
import pytest

from scripts.research import judge_anthropic as ja, judge_protocol as jp, judge_run as jr


if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'judge_ui_sheets', ROOT / 'scripts' / 'research' / 'judge_ui_sheets.py'
)
assert SPEC is not None
assert SPEC.loader is not None
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)

VERDICT = {'class_name': 'Traffic light', 'outliers': [2], 'split': False}


class _Api:
    def __init__(self, text: str = '', stop: str = 'end_turn', status: int = 200) -> None:
        self.requests: list[dict[str, Any]] = []
        self.text, self.stop, self.status = text, stop, status

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if self.status != 200:
            kind = 'authentication_error' if self.status == 401 else 'invalid_request_error'
            error = {'type': 'error', 'error': {'type': kind, 'message': 'no'}}
            return httpx2.Response(self.status, json=error)
        content = [
            {'type': 'thinking', 'thinking': '', 'signature': 's'},
            {'type': 'text', 'text': self.text},
        ]
        body = {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'model': 'claude-haiku-5-5',
            'content': content,
            'stop_reason': self.stop,
            'stop_sequence': None,
            'usage': {'input_tokens': 1500, 'output_tokens': 40},
        }
        return httpx2.Response(200, json=body, headers={'request-id': 'req_1'})

    def client(self) -> anthropic.Anthropic:
        transport = httpx2.MockTransport(self)
        return anthropic.Anthropic(
            api_key='test-key',
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=transport),
        )


def _request(kind: str = 'object', layout: str = 'cluster') -> jp.JudgeRequest:
    cells = [{'cell': n, 'item_id': f'i{n}', 'box_id': ''} for n in (1, 2)]
    manifest = {
        'sheet_id': 's1',
        'kind': kind,
        'layout': layout,
        'grid': [2, 1],
        'png_sha256': 'x',
        'cells': cells,
    }
    return jp.JudgeRequest(manifest, b'\x89PNG', 'the prompt')


def test_the_request_asks_for_a_schema_and_refuses_a_resized_sheet() -> None:
    api = _Api('{"same": true}')
    reply = ja.AnthropicBackend(api.client()).judge(_request())

    sent = api.requests[0]
    assert sent['model'] == 'claude-haiku-5-5'
    assert sent['thinking'] == {'type': 'adaptive'}
    assert sent['output_config']['effort'] == 'low'
    assert sent['output_config']['format']['schema']['required'] == [
        'same',
        'odd_cells',
        'name',
        'confidence',
    ]
    image, text = sent['messages'][0]['content']
    assert base64.b64decode(image['source']['data']) == b'\x89PNG'
    assert image['transformations'] == {'oversized_image': 'error'}
    assert text == {'type': 'text', 'text': 'the prompt'}
    assert (reply.text, reply.error, reply.input_tokens) == ('{"same": true}', None, 1500)
    assert reply.request_id == 'req_1'


@pytest.mark.parametrize('kind', sorted(jp.HOSTED_FORBIDDEN_KINDS))
def test_a_face_or_plate_sheet_is_refused_before_any_call(kind: str) -> None:
    api = _Api()
    with pytest.raises(jp.PrivacyRefusalError):
        ja.AnthropicBackend(api.client()).judge(_request(kind))
    assert api.requests == []


@pytest.mark.parametrize('stop', ['max_tokens', 'refusal', 'model_context_window_exceeded'])
def test_an_unfinished_reply_is_no_verdict_even_when_it_parses(stop: str, tmp_path: Path) -> None:
    good = '{"same": true, "odd_cells": [], "name": "cup", "confidence": "high"}'
    backend = ja.AnthropicBackend(_Api(good, stop=stop).client())
    budget = jr.Budget(tmp_path / 'b.json', max_calls=5, max_input_tokens=10_000)
    out = jr.run_requests([_request()], backend, budget, None, tmp_path / 'o.jsonl', run_id='r')

    assert out.invalid == ['s1']
    assert stop in json.loads((tmp_path / 'o.jsonl').read_text().splitlines()[-1])['error']


@pytest.fixture
def no_credential(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ('API_KEY', 'AUTH_TOKEN', 'PROFILE', 'FEDERATION_RULE_ID', 'CONFIG_DIR'):
        monkeypatch.delenv(f'ANTHROPIC_{name}', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))


@pytest.mark.usefixtures('no_credential')
def test_a_missing_credential_says_how_to_sign_in(tmp_path: Path) -> None:
    with pytest.raises(ja.JudgeCredentialError, match=r'ant auth login.*ANTHROPIC_API_KEY'):
        ja.make_client()
    empty = tmp_path / 'keys'
    empty.write_text('OTHER=1\n')
    with pytest.raises(ja.JudgeCredentialError):
        ja.make_client(empty)


@pytest.mark.usefixtures('no_credential')
def test_the_key_file_gives_the_key_and_a_refused_key_is_never_printed(tmp_path: Path) -> None:
    keys = tmp_path / 'keys'
    keys.write_text('OTHER=1\nANTHROPIC_API_KEY=from$file\n')
    assert ja.make_client(keys).api_key == 'from$file'

    with pytest.raises(ja.JudgeCredentialError) as caught:
        ja.ask(_Api(status=401).client(), b'', 'p', {}, model='m')
    assert 'test-key' not in str(caught.value)


@pytest.fixture
def run_dir(tmp_path: Path) -> Callable[..., Path]:
    def make(**manifest: Any) -> Path:
        run = tmp_path / 'run'
        for folder in ('pending', 'manifests'):
            (run / folder).mkdir(parents=True)
        for sheet_id in ('a', 'b'):
            cells = [{'cell': n, 'crop_id': f'{sheet_id}{n}'} for n in (1, 2, 3)]
            (run / 'pending' / f'{sheet_id}.png').write_bytes(b'\x89PNG')
            (run / 'pending' / f'{sheet_id}.prompt.txt').write_text('name them')
            (run / 'manifests' / f'{sheet_id}.json').write_text(
                json.dumps({'sheet_id': sheet_id, 'cells': cells, **manifest})
            )
        return run

    return make


def test_the_round_judge_writes_the_verdicts_the_apply_stage_reads(
    run_dir: Callable[..., Path], tmp_path: Path
) -> None:
    run, api = run_dir(), _Api(json.dumps(VERDICT))
    report = cli.judge_run(api.client(), run, run / 'verdicts', 'claude-haiku-5-5')

    assert (report['judged'], report['errors'], report['input_tokens']) == (2, [], 3000)
    assert json.loads((run / 'verdicts' / 'a.json').read_text()) == VERDICT
    again = cli.judge_run(api.client(), run, run / 'verdicts', 'claude-haiku-5-5')
    assert (again['judged'], len(api.requests)) == (0, 2)

    hand = tmp_path / 'hand'
    hand.mkdir()
    (hand / 'a.json').write_text(json.dumps(VERDICT))
    (hand / 'b.json').write_text(json.dumps({'class_name': 'lamp', 'outliers': [], 'split': False}))
    agreement = cli.compare(run, run / 'verdicts', hand)
    assert (agreement['sheets'], agreement['same_class']) == (2, 1)
    assert (agreement['cells'], agreement['same_cells']) == (6, 5)


@pytest.mark.parametrize(
    'api',
    [_Api(json.dumps({**VERDICT, 'outliers': [9]})), _Api('{}', stop='refusal'), _Api(status=400)],
    ids=['cell-not-on-sheet', 'refusal', 'api-error'],
)
def test_a_sheet_without_a_usable_verdict_is_named_and_not_written(
    api: _Api, run_dir: Callable[..., Path]
) -> None:
    run = run_dir()
    report = cli.judge_run(api.client(), run, run / 'verdicts', 'm')

    assert [r['sheet_id'] for r in report['errors']] == ['a', 'b']
    assert list((run / 'verdicts').iterdir()) == []


@pytest.mark.parametrize('subject', ['face', 'faces', 'license plate', 'plate text'])
def test_sheets_of_faces_or_plates_never_leave(subject: str, run_dir: Callable[..., Path]) -> None:
    run, api = run_dir(subject=subject), _Api(json.dumps(VERDICT))
    with pytest.raises(jp.PrivacyRefusalError):
        cli.judge_run(api.client(), run, run / 'verdicts', 'm')
    assert api.requests == []


def test_nothing_is_sent_unless_the_photos_are_said_to_be_public(
    run_dir: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, 'make_client', lambda _file: pytest.fail('a client was made'))
    with pytest.raises(SystemExit) as stopped:
        cli.main(['--run', str(run_dir())])
    assert stopped.value.code == 2
