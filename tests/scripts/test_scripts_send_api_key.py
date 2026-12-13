"""Every script that calls the API sends the person's key: the shared clients, the importers' default factory,
the upload command line (to the API, never to a signed store address) and a guard over the scripts' sources."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import urllib.request
from pathlib import Path

import httpx
import pytest

from scripts.bench._eval_api import HttpApi
from scripts.curation.ingest_upload import UploadConfig, UploadRunner, direct_upload_served
from scripts.lib import api_auth
from scripts.library import _import_common as common
from scripts.validation.ch4_live_api import LiveApi


KEY = 'op_abcdefgh_' + 'b2' * 32
BEARER = f'Bearer {KEY}'
REPO = Path(__file__).resolve().parents[2]


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    api_auth.add_api_key_argument(parser)
    return parser.parse_args(['--api-key', KEY, *argv])


def test_http_api_sends_the_header_on_every_verb() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get('authorization'))
        return httpx.Response(200, json={})

    api = HttpApi(
        'http://localhost:4603',
        'p',
        transport=httpx.MockTransport(handler),
        headers=api_auth.headers_for('http://localhost:4603', _args()),
    )
    api.get('/x')
    api.post('/x', {})
    api.put('/x', {})
    assert seen == [BEARER] * 3


def test_http_api_without_headers_sends_none() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get('authorization'))
        return httpx.Response(200, json={})

    HttpApi('http://localhost:4603', 'p', transport=httpx.MockTransport(handler)).get('/x')
    assert seen == [None]


def test_the_importers_default_factory_sends_the_key_and_a_dry_run_needs_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get('authorization'))
        return httpx.Response(200, json={})

    make = common.http_api_factory(_args(), transport=httpx.MockTransport(handler))
    make('http://localhost:4603', 'p', 5.0).get('/x')
    assert seen == [BEARER]

    monkeypatch.delenv('OP_API_KEY', raising=False)
    no_key = common.http_api_factory(argparse.Namespace(api_key=None))
    with pytest.raises(api_auth.ApiKeyError, match='OP_API_KEY'):
        no_key('http://localhost:4603', 'p', 5.0)


def test_live_api_merges_the_key_into_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    class Reply(io.BytesIO):
        def __enter__(self) -> Reply:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> Reply:
        seen.append(request.get_header('Authorization'))
        return Reply(json.dumps({}).encode())

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    # the installer's basic-auth login is retired: the old variables name nothing
    monkeypatch.setenv('OP_CROPWRIGHT_LIVE_USER', 'op')
    monkeypatch.setenv('OP_CROPWRIGHT_LIVE_PASSWORD_FILE', str(Path(__file__)))
    api = LiveApi(
        'http://localhost:4603', headers=api_auth.headers_for('http://localhost:4603', _args())
    )
    api.get('/x')
    api.post('/x', {})
    assert seen == [BEARER] * 2


def test_a_live_api_without_headers_sends_no_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    class Reply(io.BytesIO):
        def __enter__(self) -> Reply:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> Reply:
        seen.append(request.get_header('Authorization'))
        return Reply(b'{}')

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setenv('OP_CROPWRIGHT_LIVE_USER', 'op')
    monkeypatch.setenv('OP_CROPWRIGHT_LIVE_PASSWORD_FILE', str(Path(__file__)))
    LiveApi('http://localhost:4603').get('/x')
    assert seen == [None]


def test_the_upload_sends_the_key_to_the_api_and_never_to_the_store() -> None:
    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers.get('authorization')))
        if request.url.path.endswith('/ingest/config'):
            return httpx.Response(200, json={'upload': {'direct': True}})
        if request.url.path.endswith('/uploads/direct'):
            file_entry = {'index': 0, 'post': {'url': 'https://store.example/bucket', 'fields': {}}}
            return httpx.Response(200, json={'upload_id': 'u1', 'files': [file_entry]})
        if request.url.host == 'store.example':
            return httpx.Response(204)
        done = {'status': 'success', 'summary': {'successful': 1}, 'results': []}
        return httpx.Response(200, json={'ingest': done, 'rejected': []})

    headers = api_auth.headers_for('http://localhost:4603', _args())
    cfg = UploadConfig(
        api_base='http://localhost:4603/curation/projects/p',
        direct=True,
        path_lookup=False,
        retry_backoff_s=0.0,
        api_headers=headers,
    )

    async def go(tmp: Path) -> None:
        photo = tmp / 'a.jpg'
        photo.write_bytes(b'x' * 10)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            assert await direct_upload_served(http, cfg.api_base, headers) is True
            await UploadRunner(cfg, http).run([photo])

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(go(Path(tmp)))
    api_calls = [auth for host, auth in seen if host == 'localhost']
    store_calls = [auth for host, auth in seen if host == 'store.example']
    assert api_calls
    assert set(api_calls) == {BEARER}
    assert store_calls
    assert set(store_calls) == {None}
    assert KEY not in repr(cfg)


# Scripts that name the API address but need no person's key, each with its reason.
NO_PERSON_KEY = {
    'scripts/curation/vlm_cli.py': 'a service: vlm_worker sends the vlm service key (service_keys)',
    'scripts/curation/vlm_worker.py': 'a service: sends the vlm service key',
    'scripts/curation/worker/bulk_writer.py': 'a service: sends the bulk writer service key',
    'scripts/lib/ports.sh': 'names the port only',
    'scripts/lib/model_setup.sh': 'names the port only',
    'scripts/setup.sh': 'names the port only',
    'scripts/lib/setup_access.sh': 'asks the public /auth/status route, which takes no key',
    'scripts/export_paddleocr.sh': 'names the port only',
    'scripts/codegen/cors_cases.py': 'builds cross-origin cases offline, calls no API',
    'scripts/codegen/csrf_cases.py': 'builds cross-site cases offline, calls no API',
    'scripts/bench/_accounts_rows_access.py': 'the accounts kit signs people in itself (EK13)',
    'scripts/bench/_accounts_rows_creds.py': 'the accounts kit signs people in itself (EK13)',
    'scripts/bench/phone_eval.py': 'sends the phone key of --key-file, the credential the phone rows act as',
    'scripts/bench/sqlaudit/load/locustfile.py': 'sends the key of OP_LOAD_API_KEY, or signs in with OP_LOAD_EMAIL, as the persona it plays',
    'scripts/bench/suite_probes.py': 'takes the client its caller made with the key',
    'scripts/admin/users.py': 'reads the database; its curl lines for the public setup routes take no key',
    'scripts/lib/cli_core.sh': 'names the port only, in the address the setup link tells a person to open',
    'scripts/validation/validate_models_lib.py': 'holds api_post, which sends the key',
}


def _names_the_api(text: str) -> bool:
    return bool(re.search(r'4603|API_BASE|OP_API\b|args\.api\b|args\.api_url\b', text))


def test_every_script_that_calls_the_api_goes_through_the_key_helper() -> None:
    missing = []
    for path in sorted((REPO / 'scripts').rglob('*')):
        rel = path.relative_to(REPO).as_posix()
        if path.suffix not in {'.py', '.sh'} or rel == 'scripts/lib/api_auth.py':
            continue
        text = path.read_text(encoding='utf-8')
        if not _names_the_api(text) or rel in NO_PERSON_KEY:
            continue
        if 'api_auth' not in text and 'OP_API_KEY' not in text and 'api_post' not in text:
            missing.append(rel)
    assert not missing, f'scripts that name the API but send no key: {missing}'
