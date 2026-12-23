"""``HttpApi`` honours ``503`` + ``Retry-After`` within bounds; ``ingest`` records a failed photo and goes on."""

from __future__ import annotations

import argparse
import importlib
import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import _eval_api
from scripts.bench._eval_api import HttpApi, ingest, ingest_failure_lines
from scripts.library._import_common import _why, http_api_factory
from tests.scripts.identity_reference_fakes import stamped


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(_eval_api.time, 'sleep', slept.append)
    return slept


def _api(handler: Callable[[httpx.Request], httpx.Response]) -> HttpApi:
    return HttpApi('http://stack', 'p', transport=httpx.MockTransport(handler))


def _busy(seconds: str | None = '2') -> httpx.Response:
    headers = {'Retry-After': seconds} if seconds is not None else {}
    return httpx.Response(503, headers=headers, json={'detail': 'busy'})


def test_503_with_retry_after_is_retried_after_that_many_seconds(sleeps: list[float]) -> None:
    calls: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.content)
        return _busy('2') if len(calls) == 1 else httpx.Response(200, json={'ok': True})

    assert _api(handler).post('/x', {'a': 1}) == {'ok': True}
    assert sleeps == [2]
    assert [json.loads(c) for c in calls] == [{'a': 1}, {'a': 1}]


def test_get_put_and_patch_retry_too(sleeps: list[float]) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.method)
        return _busy('1') if len(seen) % 2 else httpx.Response(200, json={})

    api = _api(handler)
    api.get('/x')
    api.put('/x', {})
    api.patch('/x', {})
    assert seen == ['GET', 'GET', 'PUT', 'PUT', 'PATCH', 'PATCH']
    assert sleeps == [1, 1, 1]


def test_a_503_that_never_clears_stops_after_the_retry_bound(sleeps: list[float]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _busy('1')

    with pytest.raises(httpx.HTTPStatusError):
        _api(handler).get('/x')
    assert calls == _eval_api.RETRIES_503 + 1
    assert sleeps == [1] * _eval_api.RETRIES_503


def test_the_total_wait_is_bounded_and_one_wait_is_capped(sleeps: list[float]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _busy('100000')

    with pytest.raises(httpx.HTTPStatusError):
        _api(handler).get('/x')
    assert all(s <= _eval_api.RETRY_WAIT_MAX_SECONDS for s in sleeps)
    assert sum(sleeps) <= _eval_api.RETRY_TOTAL_SECONDS
    assert calls == len(sleeps) + 1


def test_an_import_waits_for_loading_models_past_the_evals_bounds(sleeps: list[float]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _busy('5') if calls <= 40 else httpx.Response(200, json={'ok': True})

    make = http_api_factory(
        argparse.Namespace(api_key='k', allow_insecure_http=True),
        transport=httpx.MockTransport(handler),
    )
    assert make('http://stack', 'p', 5.0).post('/x', {}) == {'ok': True}
    assert sleeps == [5] * 40


def test_an_import_gives_up_soon_on_a_model_that_does_not_load(sleeps: list[float]) -> None:
    body = {
        'detail': 'The model my_det could not be loaded: bad weights',
        'load_failed': {'card_full': False},
    }
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(503, headers={'Retry-After': '5'}, json=body)
    )
    make = http_api_factory(
        argparse.Namespace(api_key='k', allow_insecure_http=True), transport=transport
    )
    with pytest.raises(httpx.HTTPStatusError) as refused:
        make('http://stack', 'p', 5.0).post('/x', {})
    assert len(sleeps) == _eval_api.RETRIES_503
    assert _why(refused.value).endswith('my_det could not be loaded: bad weights')


@pytest.mark.parametrize('header', [None, 'soon', 'Wed, 21 Oct 2026 07:28:00 GMT', '-3'])
def test_a_503_without_a_usable_retry_after_raises_at_once(
    sleeps: list[float], header: str | None
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _busy(header)

    with pytest.raises(httpx.HTTPStatusError):
        _api(handler).get('/x')
    assert calls == 1
    assert sleeps == []


def test_another_failed_status_is_not_retried(sleeps: list[float]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(409, headers={'Retry-After': '2'}, json={'detail': 'x'})

    with pytest.raises(httpx.HTTPStatusError):
        _api(handler).post('/x', {})
    assert calls == 1
    assert sleeps == []


def _ingest_handler(answers: dict[str, Callable[[], httpx.Response]]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        name = json.loads(request.content)['path'].rsplit('/', 1)[1]
        return answers[name]()

    return handler


def _ok(image_id: str) -> Callable[[], httpx.Response]:
    return lambda: httpx.Response(200, json={'status': 'success', 'image_id': image_id})


def test_a_photo_that_keeps_failing_is_recorded_and_the_rest_are_ingested(
    sleeps: list[float],
) -> None:
    api = _api(
        _ingest_handler(
            {
                'a.jpg': _ok('id-a'),
                'b.jpg': lambda: _busy('1'),
                'c.jpg': lambda: httpx.Response(200, json={'status': 'rejected'}),
                'd.jpg': lambda: (_ for _ in ()).throw(httpx.ConnectError('refused')),
                'e.jpg': _ok('id-e'),
            }
        )
    )
    photos = [{'file': f'{n}.jpg'} for n in 'abcde']
    failed = ingest(api, photos, '/data', 'src')
    assert [p.get('image_id') for p in photos] == ['id-a', None, None, None, 'id-e']
    assert [f['file'] for f in failed] == ['b.jpg', 'c.jpg', 'd.jpg']
    assert photos[1]['ingest_error'] == 'HTTP 503'
    assert photos[2]['ingest_error'] == 'status rejected'
    assert photos[3]['ingest_error'] == 'ConnectError: refused'
    assert [f['reason'] for f in failed] == [p['ingest_error'] for p in photos[1:4]]


def test_ingest_skips_a_photo_that_has_an_id_and_clears_an_old_error() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)['path'])
        return httpx.Response(200, json={'status': 'success', 'image_id': 'new'})

    photos = [
        {'file': 'a.jpg', 'image_id': 'old'},
        {'file': 'b.jpg', 'ingest_error': 'HTTP 503'},
    ]
    assert ingest(_api(handler), photos, '/data', 'src') == []
    assert calls == ['/data/b.jpg']
    assert photos[1] == {'file': 'b.jpg', 'image_id': 'new'}


class _Refusing:
    """An API that stores ``a.jpg`` and refuses every other photo."""

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if body['path'].endswith('/a.jpg'):
            return {'status': 'success', 'image_id': 'id-a'}
        return {'status': 'rejected'}

    def get(self, path: str, **params: Any) -> Any:
        raise AssertionError('a run with failed photos is not scored')


def _manifest(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    # a manifest of today's --prepare: the exclusion tool refuses one without the main face boxes
    photos = [
        {'file': f, 'identity': 'x', 'excluded': True, 'main_box': [0.1, 0.1, 0.4, 0.5]}
        for f in ('a.jpg', 'b.jpg')
    ]
    (work / 'manifest.json').write_text(json.dumps(stamped(photos)))
    (work / 'truth.jsonl').write_text(
        '\n'.join(json.dumps({'file': f, 'status': 'absent'}) for f in ('a.jpg', 'b.jpg'))
    )


@pytest.mark.parametrize('module', ['library_eval_memories', 'library_eval_exclusion'])
def test_a_scoring_run_with_failed_photos_reports_them_and_does_not_score(
    module: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main = importlib.import_module(f'scripts.bench.{module}').main
    _manifest(tmp_path)
    option = {'library_eval_exclusion': '--truth', 'library_eval_memories': '--truth-jsonl'}
    truth = [option[module], str(tmp_path / 'truth.jsonl')] if module in option else []
    code = main(
        ['--project', 'p', '--work', str(tmp_path), '--ingest-root', '/data', *truth],
        api=_Refusing(),
    )
    assert code == _eval_api.EXIT_TOO_FEW
    out = capsys.readouterr().out
    assert 'ingest failed: 1 of 2 photos' in out
    assert '  b.jpg: status rejected' in out
    saved = json.loads((tmp_path / 'manifest.json').read_text())['photos']
    assert saved[0]['image_id'] == 'id-a'
    assert saved[1]['ingest_error'] == 'status rejected'


def test_the_meanings_ingest_keeps_only_stored_photos_and_counts_the_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.bench.library_eval_meanings import main

    coco, utility = tmp_path / 'coco', tmp_path / 'utility'
    (coco / 'val2017').mkdir(parents=True)
    for name in ('a.jpg', 'b.jpg'):
        (coco / 'val2017' / name).write_bytes(b'')
    utility.mkdir()
    (utility / 'labels.csv').write_text('path,class\n')
    work = tmp_path / 'work'

    class Refusing(_Refusing):
        def post(self, path: str, body: dict[str, Any]) -> Any:
            return super().post(path, {**body, 'path': body['path'].replace('val2017/', '')})

    code = main(
        [
            '--ingest',
            '--project',
            'p',
            '--work',
            str(work),
            '--coco',
            str(coco),
            '--utility',
            str(utility),
        ],
        api=Refusing(),
    )
    assert code == _eval_api.EXIT_TOO_FEW
    out = capsys.readouterr().out
    assert '"photos": 1, "failed": 1' in out
    assert 'ingest failed: 1 of 2 photos' in out
    assert [p['file'] for p in json.loads((work / 'library.json').read_text())['photos']] == [
        'val2017/a.jpg'
    ]


def test_failure_lines_show_the_count_and_the_first_reasons() -> None:
    failed = [{'file': f'{n}.jpg', 'reason': 'HTTP 503'} for n in range(12)]
    lines = ingest_failure_lines(failed, 40)
    assert lines[0] == 'ingest failed: 12 of 40 photos'
    assert lines[1] == '  0.jpg: HTTP 503'
    assert len(lines) == 1 + 10 + 1
    assert lines[-1] == '  ... 2 more'
    assert ingest_failure_lines([], 40) == []


def test_a_photo_the_library_already_holds_is_taken_with_its_stored_id() -> None:
    """A re-run on a library that kept its photos answers ``duplicate`` with the stored photo's id:
    the photo is in the library, so the eval uses that id instead of counting a failure."""

    def handler(request: httpx.Request) -> httpx.Response:
        name = json.loads(request.content)['path'].rsplit('/', 1)[1]
        if name == 'a.jpg':
            return httpx.Response(200, json={'status': 'duplicate', 'image_id': 'held-a'})
        return httpx.Response(200, json={'status': 'duplicate'})

    photos = [{'file': 'a.jpg'}, {'file': 'b.jpg'}]
    failed = ingest(_api(handler), photos, '/data', 'src')
    assert photos[0] == {'file': 'a.jpg', 'image_id': 'held-a'}
    assert [f['reason'] for f in failed] == ['status duplicate']


def test_a_204_with_no_body_returns_none() -> None:
    api = _api(lambda _request: httpx.Response(204))
    assert api.post('/library/photos/viewed', {'image_ids': ['a']}) is None
