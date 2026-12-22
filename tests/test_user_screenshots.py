"""The signed-in app capture refuses to write pictures of pages that show no data: an account that
cannot open the projects, a shot whose id the library does not list, and the owner of any install but a
release round's own."""

from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'frontend' / 'scripts'))
app = importlib.import_module('capture_user_screenshots')


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new('RGB', (4, 4)).save(buffer, 'PNG')
    return buffer.getvalue()


class _Reply:
    def __init__(self, body: dict[str, Any], ok: bool = True) -> None:
        self.ok, self.body = ok, body

    def json(self) -> dict[str, Any]:
        return self.body


def _get(owner: bool, member: bool, empty: str) -> Any:
    lists = {
        'people': 'person_id',
        'memories': 'memory_id',
        'smart_albums': 'smart_album_id',
        'videos': 'image_id',
        'prints': 'print_id',
        'events': 'event_id',
    }

    def get(url: str) -> _Reply:
        path = url.split('?', maxsplit=1)[0]
        if path.endswith('/auth/session'):
            return _Reply({'user': {'is_owner': owner}})
        if '/library/' not in path:
            return _Reply({}, ok=member)
        if not member:
            return _Reply({'error': 'project_not_found'}, ok=False)
        tail = path.rsplit('/', 1)[1]
        if tail == 'buckets':
            return _Reply({'buckets': [{'key': 'k'}]})
        if tail == 'photos':
            return _Reply({'photos': [{'image_id': 'p1'}]})
        if tail == 'albums':
            return _Reply({'albums': [{'album_id': 'a1', 'title': 'gate album'}]})
        rows = [] if tail == empty else [{lists[tail]: 'x1'}]
        return _Reply({'rows': rows})

    return get


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *extra: str,
    owner: bool = False,
    member: bool = True,
    empty: str = '',
    base: str = 'https://localhost:5284',
) -> tuple[int, list[str]]:
    page = MagicMock()
    page.request.get.side_effect = _get(owner, member, empty)
    page.screenshot.return_value = _png()
    playwright = MagicMock()
    chromium = playwright.return_value.__enter__.return_value.chromium
    chromium.launch.return_value.new_context.return_value.new_page.return_value = page
    monkeypatch.setattr(app, 'sync_playwright', playwright)
    secret = tmp_path / 'password'
    secret.write_text('pw\n')
    argv = ['capture', '--base-url', base, '--email', 'a@example.test']
    argv += ['--password-file', str(secret), '--library', 'r3-lib', '--workspace', 'r3-ws']
    argv += ['--out', str(tmp_path / 'out'), *extra]
    monkeypatch.setattr(sys, 'argv', argv)
    code = app.main()
    return int(code), sorted(p.name for p in (tmp_path / 'out').glob('*.webp'))


def test_an_account_that_cannot_open_the_projects_takes_no_picture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, written = _run(monkeypatch, tmp_path, '--only', 'library-photos', member=False)

    assert (code, written) == (2, [])
    assert 'r3-lib' in capsys.readouterr().err


def test_a_shot_without_its_id_fails_the_run_and_the_others_are_taken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, written = _run(
        monkeypatch, tmp_path, '--only', 'library-person', 'library-albums', empty='people'
    )

    assert code == 1
    assert written == ['library-albums-1440.webp']
    assert 'library-person' in capsys.readouterr().err


def test_the_owner_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code, written = _run(monkeypatch, tmp_path, '--only', 'library-albums', owner=True)

    assert (code, written) == (2, [])


def test_a_round_installs_own_owner_is_taken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code, written = _run(
        monkeypatch, tmp_path, '--only', 'library-albums', '--round-install', owner=True
    )

    assert (code, written) == (0, ['library-albums-1440.webp'])


def test_round_install_names_an_install_on_this_host_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, '--round-install', owner=True, base='https://nas.example:5184')
