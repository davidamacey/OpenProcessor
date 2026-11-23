"""``GET {L}/photos/{image_id}/files/{role}``: all five roles, ``n`` picks, the root guard, the typed 404."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from fastapi import HTTPException

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_photo_reads as reads
from src.routers.curation import library_photos
from src.schemas.curation.library_organise import FileRole
from src.services.library import member_files
from src.services.library.member_files import find_member_file, media_type_of


class _Store:
    def local_path_for(self, key: str) -> Path:
        if not key.startswith('store/'):
            msg = f'not under a configured root: {key}'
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
    keys[role] = [f'store/x/IMG_0042.{role}']
    found = await find_member_file(None, uuid.uuid4(), 1, role, 0)  # type: ignore[arg-type]
    assert found.path == Path(f'/data/store/x/IMG_0042.{role}')
    assert found.display_name == f'IMG_0042.{role}'


@pytest.mark.asyncio
async def test_n_picks_among_two_files_and_past_the_end_is_404(keys: dict[str, list[str]]) -> None:
    keys['raw'] = ['store/a.RAF', 'store/b.RAF']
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
        return SimpleNamespace(photo_key=1)

    present = tmp_path / 'IMG_E1.JPG'
    present.write_bytes(b'\xff\xd8x')
    target = {'path': tmp_path / 'gone.RAF'}

    async def find_member(*_a: Any) -> Any:
        path = target['path']
        return member_files.MemberFile(path, path.name, media_type_of(path.name))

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
