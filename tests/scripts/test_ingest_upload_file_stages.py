"""``--file-stages`` of the byte-upload client: per-file task sets read from a JSON Lines file and sent as the
upload form's ``stages_by_file``, each photo under its index in the batch."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.curation import ingest_upload
from scripts.curation.ingest_upload import (
    UploadConfig,
    UploadRunner,
    load_file_stages,
    stages_by_file,
)


if TYPE_CHECKING:
    from pathlib import Path


def _manifest(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / 'sets.jsonl'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def test_each_line_names_a_path_and_the_stages_that_file_skips(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        '{"path": "/media/a/scan.tif", "stages": {"faces": false, "ocr": false}}',
        '',
        '{"path": "/media/a/people.jpg", "stages": {"ocr": false}}',
    )
    assert load_file_stages(manifest, None) == {
        '/media/a/scan.tif': {'stages': {'faces': False, 'ocr': False}},
        '/media/a/people.jpg': {'stages': {'ocr': False}},
    }


def test_the_path_is_keyed_by_the_identifier_it_is_uploaded_under(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, '{"path": "/media/usb0/a/b.jpg", "stages": {"ocr": false}}')
    assert load_file_stages(manifest, ('/media/usb0/a', 'archive://')) == {
        'archive://b.jpg': {'stages': {'ocr': False}}
    }


@pytest.mark.parametrize(
    ('line', 'why'),
    [
        ('not json', 'not JSON'),
        ('[]', 'needs a "path"'),
        ('{"path": "/a.jpg"}', 'needs a "path"'),
        ('{"path": "/a.jpg", "stages": []}', 'needs a "path"'),
        ('{"path": "", "stages": {}}', 'needs a "path"'),
        ('{"path": "/a.jpg", "stages": {"sharpen": false}}', 'known stages'),
        ('{"path": "/a.jpg", "stages": {"ocr": true}}', 'set to false'),
    ],
)
def test_a_line_that_is_not_a_path_with_known_skipped_stages_is_refused(
    tmp_path: Path, line: str, why: str
) -> None:
    with pytest.raises(ValueError, match=why) as refused:
        load_file_stages(_manifest(tmp_path, line), None)
    assert ':1:' in str(refused.value)


def test_a_line_may_carry_a_video_choice_instead_of_a_stage_set(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        '{"path": "/media/a/clip.mov", "video": {"preset": "find_in_videos"}}',
        '{"path": "/media/a/one.jpg", "stages": {"ocr": false}}',
    )
    assert load_file_stages(manifest, None) == {
        '/media/a/clip.mov': {'video': {'preset': 'find_in_videos'}},
        '/media/a/one.jpg': {'stages': {'ocr': False}},
    }
    assert stages_by_file(['one.jpg', '/media/a/clip.mov'], load_file_stages(manifest, None)) == {
        '1': {'video': {'preset': 'find_in_videos'}}
    }


@pytest.mark.parametrize(
    'line',
    [
        '{"path": "/a.mov", "video": {}, "stages": {"ocr": false}}',
        '{"path": "/a.mov", "video": []}',
        '{"path": "/a.mov", "video": "full"}',
    ],
)
def test_a_line_with_both_a_stage_set_and_a_video_choice_or_a_bad_video_is_refused(
    tmp_path: Path, line: str
) -> None:
    with pytest.raises(ValueError, match='"stages" or "video"'):
        load_file_stages(_manifest(tmp_path, line), None)


def test_a_path_listed_twice_is_refused(tmp_path: Path) -> None:
    line = '{"path": "/a.jpg", "stages": {"ocr": false}}'
    with pytest.raises(ValueError, match='listed twice'):
        load_file_stages(_manifest(tmp_path, line, line), None)


def test_a_batch_names_the_send_index_of_each_listed_photo() -> None:
    sets = {'b.jpg': {'stages': {'ocr': False}}, 'd.jpg': {'stages': {'faces': False}}}
    assert stages_by_file(['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg'], sets) == {
        '1': {'stages': {'ocr': False}},
        '3': {'stages': {'faces': False}},
    }
    assert stages_by_file(['a.jpg'], sets) == {}


async def _sent_form(cfg: UploadConfig, batch: list[tuple[str, bytes]]) -> bytes:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={'summary': {}, 'results': []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await UploadRunner(cfg, client)._post_batch(batch)
    return seen[0]


@pytest.mark.asyncio
async def test_the_upload_form_carries_stages_by_file_only_when_a_photo_is_listed() -> None:
    batch = [('a.jpg', b'aaa'), ('b.jpg', b'bbb')]
    cfg = UploadConfig(
        api_base='http://api/curation/projects/p',
        stages={'near_duplicates': False},
        file_choices={'b.jpg': {'stages': {'ocr': False}}},
    )
    form = await _sent_form(cfg, batch)
    expected = json.dumps({'1': {'stages': {'ocr': False}}}).encode()
    assert b'name="stages_by_file"\r\n\r\n' + expected in form
    assert b'name="stages"\r\n\r\n{"near_duplicates": false}' in form

    plain = await _sent_form(UploadConfig(api_base='http://api/curation/projects/p'), batch)
    assert b'stages_by_file' not in plain


@pytest.mark.asyncio
async def test_a_direct_upload_server_with_file_stages_is_refused_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def served(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(ingest_upload, 'direct_upload_served', served)
    monkeypatch.setattr(ingest_upload.api_auth, 'headers_for', lambda *_a, **_k: {})
    sets = _manifest(tmp_path, '{"path": "/a.jpg", "stages": {"ocr": false}}')
    args = ingest_upload.build_parser().parse_args(
        ['--root', str(tmp_path), '--project', 'p', '--file-stages', str(sets)]
    )
    with caplog.at_level(logging.ERROR, logger='ingest_upload'):
        assert await ingest_upload._async_main(args) == 1
    assert 'direct uploads' in caplog.text


@pytest.mark.asyncio
async def test_a_bad_file_stages_file_ends_the_run_with_a_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sets = _manifest(tmp_path, 'nope')
    args = ingest_upload.build_parser().parse_args(
        ['--root', str(tmp_path), '--project', 'p', '--file-stages', str(sets)]
    )
    with caplog.at_level(logging.ERROR, logger='ingest_upload'):
        assert await ingest_upload._async_main(args) == 1
    assert 'cannot read --file-stages' in caplog.text
