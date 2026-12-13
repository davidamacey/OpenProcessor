"""A share serves a video under its own rule and no other (plan 15 section 4.12): a video outside the share, one the
share does not hold now, one that is no video and a malformed file name are the one 404 before any byte.

Offline, with the share rule stood in for. Database tier (``-m db``, pending the wave run): another share's video
through a real link, shared album and partner share.
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.photo_reads import PhotoSource
from src.domain.wire_ids import to_wire
from src.services.sharing import videos
from src.services.sharing.refusals import not_found


PROJECT = uuid.uuid4()
IMAGE = uuid.UUID(int=5)
VIDEO = PhotoSource(
    9, to_wire(IMAGE), 'store/v', 10, 'ab' * 8, 'cd' * 32, 1920, 1080, media_kind='video'
)
PHOTO = PhotoSource(8, to_wire(IMAGE), 'store/p', 10, 'ab' * 8, 'cd' * 32, 640, 480)
SCOPE: Any = SimpleNamespace(project_id=PROJECT, details='keep')


class Share:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.in_share = True
        self.photo: PhotoSource | None = VIDEO
        self.row: dict[str, Any] | None = {'source_state': 'present', **_facts()}

        @contextlib.asynccontextmanager
        async def share_read(_scope: Any) -> Any:
            yield None

        async def photo_key(_s: Any, _scope: Any, _image_id: str) -> int:
            if not self.in_share:
                raise not_found('photo_not_shared')
            return 9

        async def read_photo(*_a: Any) -> PhotoSource | None:
            return self.photo

        async def video_row(*_a: Any) -> dict[str, Any] | None:
            return self.row

        monkeypatch.setattr(videos, 'share_read', share_read)
        monkeypatch.setattr(videos, 'shared_photo_key', photo_key)
        monkeypatch.setattr(videos, 'read_photo', read_photo)
        monkeypatch.setattr(videos.library_video_reads, 'video_by_image_id', video_row)


def _facts() -> dict[str, Any]:
    return {
        'container': 'mp4', 'codec': 'avc1', 'codec_string': 'avc1.640028', 'audio_codec': None,
        'bit_depth': 8, 'transfer': 'bt709', 'width': 1920, 'height': 1080, 'rotation_deg': 0,
        'frame_rate': 30.0, 'size_bytes': 10, 'duration_s': 4.0,
    }  # fmt: skip


@pytest.fixture
def share(monkeypatch: pytest.MonkeyPatch) -> Share:
    return Share(monkeypatch)


@pytest.mark.asyncio
async def test_a_video_of_the_share_is_found(share: Share) -> None:
    found = await videos.shared_video(SCOPE, to_wire(IMAGE))
    assert found.photo is VIDEO
    assert found.facts.duration_s == 4.0


@pytest.mark.asyncio
async def test_another_shares_video_is_the_one_404(share: Share) -> None:
    share.in_share = False
    with pytest.raises(RequestRejectedError) as caught:
        await videos.shared_video(SCOPE, to_wire(IMAGE))
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_photo_named_as_a_video_is_the_one_404(share: Share) -> None:
    share.photo = PHOTO
    with pytest.raises(RequestRejectedError) as caught:
        await videos.shared_video(SCOPE, to_wire(IMAGE))
    assert caught.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize('what', ['photo', 'row'])
async def test_a_video_the_library_no_longer_reads_is_the_one_404(share: Share, what: str) -> None:
    if what == 'photo':
        share.photo = None
    else:
        share.row = None
    with pytest.raises(RequestRejectedError) as caught:
        await videos.shared_video(SCOPE, to_wire(IMAGE))
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_copy_name_that_is_not_an_id_is_the_one_404(share: Share) -> None:
    found = await videos.shared_video(SCOPE, to_wire(IMAGE))
    with pytest.raises(RequestRejectedError) as caught:
        await videos.is_current(SCOPE, found, 'not-an-id', 'share')
    assert caught.value.status_code == 404
