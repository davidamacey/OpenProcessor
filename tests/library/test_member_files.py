"""``GET {L}/photos/{image_id}/files/{role}``: all five roles, ``n`` picks, the root guard, the typed 404."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from fastapi import HTTPException

from src.core.exceptions import RequestRejectedError
from src.core.untrusted_file import UNTRUSTED_FILE_HEADERS
from src.db.repos import library_photo_reads as reads
from src.routers.curation import library_photos
from src.schemas.curation.library_organise import FileRole
from src.services.library import member_files
from src.services.library.member_files import find_member_file, media_type_of


class _Store:
    """A store whose ``source`` root is a folder (``/data``) and whose ``store`` root is a bucket: a
    ``store/...`` key has no path, so the code must never ask for one."""

    def local_path_for(self, key: str) -> Path:
        if not key.startswith('source/'):
            msg = f'not a path of this store: {key}'
            raise ValueError(msg)
        return Path('/data') / key


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    by_role: dict[str, list[str]] = {}

    async def role_file_keys(_s: Any, _p: Any, _k: int, role: str) -> list[str]:
        return by_role.get(role, [])

    monkeypatch.setattr(reads, 'role_file_keys', role_file_keys)
    monkeypatch.setattr(member_files, 'build_rooted_store', lambda _paths: _Store())
    monkeypatch.setattr(member_files, 'storage_root_paths', lambda: None)
    return by_role


@pytest.mark.asyncio
@pytest.mark.parametrize('role', get_args(FileRole))
async def test_every_role_opens(keys: dict[str, list[str]], role: str) -> None:
    keys[role] = [f'store/projects/1/originals/ab/IMG_0042.{role}']
    found = await find_member_file(None, uuid.uuid4(), 1, role, 0)  # type: ignore[arg-type]
    assert found.key == f'store/projects/1/originals/ab/IMG_0042.{role}'
    assert found.path is None  # a file of the store is named by its key, never opened here
    assert found.display_name == f'IMG_0042.{role}'


@pytest.mark.asyncio
async def test_a_file_read_in_place_has_its_path(keys: dict[str, list[str]]) -> None:
    keys['edited'] = ['source/source_root/IMG_E1.JPG']
    found = await find_member_file(None, uuid.uuid4(), 1, 'edited', 0)  # type: ignore[arg-type]
    assert found.path == Path('/data/source/source_root/IMG_E1.JPG')


@pytest.mark.asyncio
async def test_n_picks_among_two_files_and_past_the_end_is_404(keys: dict[str, list[str]]) -> None:
    keys['raw'] = ['store/projects/1/a.RAF', 'store/projects/1/b.RAF']
    second = await find_member_file(None, uuid.uuid4(), 1, 'raw', 1)  # type: ignore[arg-type]
    assert second.display_name == 'b.RAF'
    with pytest.raises(RequestRejectedError) as caught:
        await find_member_file(None, uuid.uuid4(), 1, 'raw', 2)  # type: ignore[arg-type]
    assert caught.value.status_code == 404
    with pytest.raises(RequestRejectedError):
        await find_member_file(None, uuid.uuid4(), 1, 'motion', 0)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_key_outside_the_configured_roots_is_refused(keys: dict[str, list[str]]) -> None:
    keys['sidecar'] = ['/etc/passwd']
    with pytest.raises(RequestRejectedError) as caught:
        await find_member_file(None, uuid.uuid4(), 1, 'sidecar', 0)  # type: ignore[arg-type]
    assert caught.value.status_code == 404


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('a.JPG', 'image/jpeg'),
        ('clip.mov', 'video/quicktime'),
        ('a.xmp', 'application/octet-stream'),
        ('IMG', 'application/octet-stream'),
    ],
)
def test_content_type_by_extension(name: str, expected: str) -> None:
    got = media_type_of(name)
    assert got == expected or (name.endswith('.xmp') and got.endswith('xml'))


class _Sessions:
    async def __aenter__(self) -> object:
        return SimpleNamespace()

    async def __aexit__(self, *_a: object) -> None:
        return None


@pytest.mark.asyncio
async def test_a_gone_file_is_the_typed_404_and_a_present_one_is_sent_inline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def found(*_a: Any) -> Any:
        return SimpleNamespace(photo_key=1, locked=False)

    present = tmp_path / 'IMG_E1.JPG'
    present.write_bytes(b'\xff\xd8x')
    target = {'path': tmp_path / 'gone.RAF'}

    async def find_member(*_a: Any) -> Any:
        path = target['path']
        return member_files.MemberFile(
            f'source/source_root/{path.name}', path.name, media_type_of(path.name), path
        )

    monkeypatch.setattr(library_photos, 'async_session_factory', lambda: _Sessions)
    monkeypatch.setattr(library_photos, 'project_tx', tx)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_photos, 'find_photo', found)
    monkeypatch.setattr(library_photos, 'find_member_file', find_member)

    with pytest.raises(HTTPException) as caught:
        await library_photos.get_member_file('a' * 32, 'raw', 0)
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'source_missing'  # type: ignore[index]

    target['path'] = present
    response = await library_photos.get_member_file('a' * 32, 'edited', 0)
    assert response.headers['content-disposition'] == 'inline; filename="IMG_E1.JPG"'
    assert response.media_type == 'image/jpeg'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert (
        response.headers['content-security-policy']
        == UNTRUSTED_FILE_HEADERS['Content-Security-Policy']
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('present', [True, False])
async def test_a_file_of_the_store_is_named_to_the_front_when_the_store_holds_it(
    monkeypatch: pytest.MonkeyPatch, present: bool
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def found(*_a: Any) -> Any:
        return SimpleNamespace(photo_key=1, locked=False)

    key = 'store/projects/3/originals/ab/' + 'ab' * 32

    async def find_member(*_a: Any) -> Any:
        return member_files.MemberFile(key, 'IMG 0001.MOV', 'video/quicktime', None)

    asked: list[str] = []

    def held(member: member_files.MemberFile) -> bool:
        asked.append(member.key)
        return present

    monkeypatch.setattr(library_photos, 'async_session_factory', lambda: _Sessions)
    monkeypatch.setattr(library_photos, 'project_tx', tx)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_photos, 'find_photo', found)
    monkeypatch.setattr(library_photos, 'find_member_file', find_member)
    monkeypatch.setattr(library_photos, 'member_present', held)

    if not present:
        with pytest.raises(HTTPException) as caught:
            await library_photos.get_member_file('a' * 32, 'motion', 0)
        assert caught.value.detail['error'] == 'source_missing'  # type: ignore[index]
        return
    response = await library_photos.get_member_file('a' * 32, 'motion', 0)
    assert asked == [key]
    assert response.body == b''
    assert response.headers['x-op-store-key'] == 'projects/3/originals/ab/' + 'ab' * 32
    assert response.headers['content-disposition'] == "inline; filename*=utf-8''IMG%200001.MOV"
    assert response.headers['content-type'] == 'video/quicktime'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert (
        response.headers['content-security-policy']
        == UNTRUSTED_FILE_HEADERS['Content-Security-Policy']
    )


@pytest.mark.parametrize('in_store', [True, False])
def test_a_member_is_present_when_the_store_or_the_folder_holds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, in_store: bool
) -> None:
    class _Held:
        def exists(self, key: str) -> bool:
            return key.endswith('/held')

    monkeypatch.setattr(member_files, 'build_rooted_store', lambda _paths: _Held())
    monkeypatch.setattr(member_files, 'storage_root_paths', lambda: None)
    if in_store:
        held = member_files.MemberFile('store/projects/1/held', 'held', 'x/y', None)
        gone = member_files.MemberFile('store/projects/1/gone', 'gone', 'x/y', None)
    else:
        (tmp_path / 'held').write_bytes(b'x')
        held = member_files.MemberFile('source/source_root/held', 'held', 'x/y', tmp_path / 'held')
        gone = member_files.MemberFile('source/source_root/gone', 'gone', 'x/y', tmp_path / 'gone')
    assert member_files.member_present(held) is True
    assert member_files.member_present(gone) is False


def test_the_headers_for_a_file_the_user_supplied_follow_the_owasp_svg_guidance() -> None:
    """A stored SVG opened directly runs its script in the API's origin unless the response forbids
    it (OWASP File Upload Cheat Sheet; Content Security Policy Cheat Sheet): no sniffing, no
    sources, no script, sandboxed."""
    assert UNTRUSTED_FILE_HEADERS['X-Content-Type-Options'] == 'nosniff'
    policy = UNTRUSTED_FILE_HEADERS['Content-Security-Policy']
    assert policy == "default-src 'none'; style-src 'unsafe-inline'; sandbox"


@pytest.mark.asyncio
async def test_a_kept_original_is_sent_as_bytes_a_browser_may_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import _derived_send

    monkeypatch.setattr(_derived_send, 'stored_original_present', lambda _key: True)
    response = await _derived_send.send_stored_original(
        'store/projects/3/originals/ab/' + 'ab' * 32, 'a.svg', {'Cache-Control': 'public'}
    )
    assert response.headers['content-type'] == 'application/octet-stream'
    for name, value in UNTRUSTED_FILE_HEADERS.items():
        assert response.headers[name.lower()] == value
    assert response.headers['cache-control'] == 'public'
