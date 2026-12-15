"""Which file a share sends of a video (plan 15 section 4.12): the file rule, the byte-range check and the nine routes.

Offline, with the share rule, the copy repository and the front's answer stood in for. The file rule: a burned copy
while a redaction applies (or pending, or failed: never the file), the original only where the share's own rules let it
go, else the share copy. The file route names a copy by its id and checks, at every byte range, that it is ready, of
the current privacy revision, of the current ledger stamp and of the styles the send needs now; otherwise 409
``redaction_pending`` with ``Retry-After`` and no byte. A walk of the router sources proves that every video route goes
through ``_videos``. Database tier (``-m db``, pending the wave run): the same through a real share.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import HTTPException, Request

from src.core.exceptions import RequestRejectedError
from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.domain import redaction
from src.domain.outbound_keys import video_key
from src.domain.privacy_display import PrivacyValues
from src.domain.video_burn import ledger_stamp
from src.domain.video_codec import VideoFacts
from src.domain.wire_ids import to_wire
from src.routers.curation.sharing import _videos
from src.services.privacy import outbound
from src.services.sharing import videos
from tests._fake_args import fake_as, fake_session


if TYPE_CHECKING:
    from src.domain.redaction import Send


ROOT = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.UTC)
pytestmark = pytest.mark.usefixtures('outbound_covers_on')

PROJECT = uuid.uuid4()
VIDEO = PhotoSource(9, 'b' * 32, 'store/v', 10, 'ab' * 8, 'cd' * 32, 1920, 1080, media_kind='video')
COPY = uuid.UUID(int=77)
LEDGER = [('face_detector', 4, 'done', dt.datetime(2026, 12, 1, tzinfo=dt.UTC))]
PLAIN = VideoFacts(
    'mp4', 'avc1', 'avc1.640028', 'mp4a.40.2', 8, 'bt709', 1920, 1080, 0, 30.0, 10, 42.5
)
HEVC = dataclasses.replace(PLAIN, codec='hvc1', codec_string='hvc1.1.6.L120')


NO_REQUEST = fake_as(Request, None)


def _scope(**over: Any) -> Any:
    values = {
        'project_id': PROJECT,
        'details': 'keep',
        'allow_download': True,
        'source': None,
        **over,
    }
    return SimpleNamespace(**values)


def _video(facts: VideoFacts = PLAIN, state: str = 'present') -> videos.SharedVideo:
    return videos.SharedVideo(VIDEO, {'source_state': state, 'path': 'store/v.mp4'}, facts)


class Policy:
    """The library's location policy and what ``outbound`` answers for a send."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.location = 'store'
        self.answer: outbound.Copy | outbound.Original = outbound.Ready(COPY)
        self.asked: list[tuple[str, bool]] = []

        async def location(_scope: Any) -> str:
            return self.location

        async def resolve(_p: Any, _photo: Any, sends: str, *, original_may_go: bool) -> Any:
            self.asked.append((sends, original_may_go))
            return self.answer

        monkeypatch.setattr(videos, 'location_policy', location)
        monkeypatch.setattr(videos.outbound, 'resolve_video', resolve)


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> Policy:
    return Policy(monkeypatch)


# --- the file rule ----------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('details', 'location', 'facts', 'state', 'may_go'),
    [
        ('keep', 'store', PLAIN, 'present', True),
        ('coarse', 'store', PLAIN, 'present', False),
        ('strip', 'store', PLAIN, 'present', False),
        ('keep', 'drop', PLAIN, 'present', False),
        ('keep', 'store', HEVC, 'present', False),
        ('keep', 'store', PLAIN, 'missing', False),
        ('keep', 'store', dataclasses.replace(PLAIN, container=None), 'present', False),
        ('keep', 'store', dataclasses.replace(PLAIN, container='mov'), 'present', False),
    ],
)
async def test_the_original_may_go_only_for_keep_a_store_policy_and_a_file_every_browser_plays(
    policy: Policy, details: str, location: str, facts: VideoFacts, state: str, may_go: bool
) -> None:
    policy.location = location
    await videos.share_file(_scope(details=details), _video(facts, state), 'share')
    assert policy.asked == [('share', may_go)]


@pytest.mark.asyncio
async def test_a_download_asks_for_the_stricter_styles(policy: Policy) -> None:
    await videos.share_file(_scope(), _video(), 'share_file')
    assert policy.asked[0][0] == 'share_file'


# --- the byte-range check ---------------------------------------------------------------------------------------


class Check:
    """The copy repository and the privacy row behind :func:`outbound.video_file_current`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.policy: Any = SimpleNamespace(
            actions=PrivacyValues(face_shares='blur'), revision=3, plate_mode='raw'
        )
        self.ledger = list(LEDGER)
        self.row = CopyRow(
            5, COPY, VIDEO.photo_key, 'video', 3, 'face=blur;plate=show', 'a' * 64, 1, 'ready',
            None, 'segments', 10, NOW, ledger_stamp(LEDGER),
        )  # fmt: skip

        async def read_policy(*_a: Any) -> Any:
            return self.policy

        async def library(*_a: Any) -> Any:
            return SimpleNamespace()

        async def by_id(_s: Any, _p: Any, copy_id: uuid.UUID) -> CopyRow | None:
            return self.row if copy_id == COPY else None

        async def ledger(*_a: Any) -> list[Any]:
            return self.ledger

        monkeypatch.setattr(outbound.privacy_policies, 'read_policy', read_policy)
        monkeypatch.setattr(outbound.settings, 'read_values', library)
        monkeypatch.setattr(outbound, 'faces_on', lambda _v: True)
        monkeypatch.setattr(
            outbound, 'copies', SimpleNamespace(by_copy_id=by_id, ledger_rows=ledger)
        )

    async def ok(self, copy_id: uuid.UUID = COPY, sends: Send = 'share') -> bool:
        return await outbound.video_file_current(
            fake_session(),
            PROJECT,
            VIDEO.photo_key,
            copy_id,
            sends,
        )


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch) -> Check:
    return Check(monkeypatch)


@pytest.mark.asyncio
async def test_a_ready_copy_of_the_current_revision_stamp_and_styles_may_be_sent(
    check: Check,
) -> None:
    assert await check.ok()


@pytest.mark.asyncio
async def test_a_copy_that_is_not_ready_is_refused(check: Check) -> None:
    check.row = dataclasses.replace(check.row, state='pending')
    assert not await check.ok()


@pytest.mark.asyncio
async def test_a_copy_of_an_older_privacy_revision_is_refused(check: Check) -> None:
    check.policy.revision = 4
    assert not await check.ok()


@pytest.mark.asyncio
async def test_a_copy_of_an_older_ledger_stamp_is_refused(check: Check) -> None:
    check.ledger = [*LEDGER, ('video_object_reads', 5, 'done', NOW)]
    assert not await check.ok()


@pytest.mark.asyncio
async def test_a_copy_of_other_styles_than_the_send_needs_now_is_refused(check: Check) -> None:
    """Faces switched off and on again leaves the revision where it was: a copy made while the face style was
    ``show`` is not the copy of ``blur``."""
    check.row = dataclasses.replace(check.row, styles='face=show;plate=show')
    assert not await check.ok()


@pytest.mark.asyncio
async def test_a_copy_of_another_video_or_an_unknown_id_is_refused(check: Check) -> None:
    check.row = dataclasses.replace(check.row, photo_key=VIDEO.photo_key + 1)
    assert not await check.ok()
    assert not await check.ok(uuid.uuid4())


@pytest.mark.asyncio
async def test_the_original_is_named_only_while_every_style_is_show(check: Check) -> None:
    allowed = outbound.original_allowed
    assert not await allowed(fake_session(), PROJECT, 'share')
    check.policy.actions = PrivacyValues()
    assert await allowed(fake_session(), PROJECT, 'share')


# --- the routes' answers ----------------------------------------------------------------------------------------


class Routes:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.current = True
        self.sent: outbound.Copy | outbound.Original = outbound.Ready(COPY)
        self.checked: list[tuple[str, str]] = []

        async def shared_video(_scope: Any, _image_id: str) -> videos.SharedVideo:
            return _video()

        async def is_current(_scope: Any, _video: Any, named: str, sends: str) -> bool:
            self.checked.append((named, sends))
            return self.current

        async def share_file(_scope: Any, _video: Any, sends: str) -> Any:
            self.checked.append(('file', sends))
            return self.sent

        monkeypatch.setattr(_videos.videos, 'shared_video', shared_video)
        monkeypatch.setattr(_videos.videos, 'is_current', is_current)
        monkeypatch.setattr(_videos.videos, 'share_file', share_file)
        monkeypatch.setattr(_videos, 'current_project_key', lambda: 5)


@pytest.fixture
def routes(monkeypatch: pytest.MonkeyPatch) -> Routes:
    return Routes(monkeypatch)


FILE = f'projects/5/derived/exports/outbound/{VIDEO.image_id}/{COPY.hex}/video.mp4'


@pytest.mark.asyncio
async def test_the_file_route_names_the_copy_in_the_store_for_the_front(routes: Routes) -> None:
    answer = await _videos.send_file(NO_REQUEST, _scope(), VIDEO.image_id, to_wire(COPY))
    assert answer.headers['x-op-store-key'] == FILE
    assert answer.media_type == 'video/mp4'
    assert routes.checked == [(to_wire(COPY), 'share')]


@pytest.mark.asyncio
async def test_the_file_route_answers_409_with_retry_after_and_no_byte_when_the_copy_is_not_current(
    routes: Routes,
) -> None:
    routes.current = False
    with pytest.raises(HTTPException) as caught:
        await _videos.send_file(NO_REQUEST, _scope(), VIDEO.image_id, to_wire(COPY))
    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == 'redaction_pending'
    assert caught.value.headers == {'Retry-After': '5'}


@pytest.mark.asyncio
async def test_a_download_names_the_copy_under_a_numbered_name(routes: Routes) -> None:
    answer = await _videos.send_download(NO_REQUEST, _scope(), VIDEO.image_id)
    assert answer.headers['x-op-store-key'] == FILE
    assert answer.headers['content-disposition'].endswith(f'video-{VIDEO.image_id[:8]}.mp4"')
    assert routes.checked == [('file', 'share_file')]


@pytest.mark.asyncio
async def test_a_download_the_share_does_not_allow_is_the_one_404_before_anything_is_read(
    routes: Routes,
) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await _videos.send_download(NO_REQUEST, _scope(allow_download=False), VIDEO.image_id)
    assert caught.value.status_code == 404
    assert routes.checked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('sent', 'error'),
    [
        (outbound.Pending(redaction.PENDING_RENDER), 'redaction_pending'),
        (outbound.Pending(redaction.PENDING_ANALYSIS), 'redaction_pending'),
        (outbound.Failed('encoder_unavailable'), 'redaction_failed'),
    ],
)
async def test_a_download_of_a_copy_that_is_not_ready_is_a_409_and_never_the_file(
    routes: Routes, sent: Any, error: str
) -> None:
    routes.sent = sent
    with pytest.raises(HTTPException) as caught:
        await _videos.send_download(NO_REQUEST, _scope(), VIDEO.image_id)
    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert isinstance(detail, dict)
    assert detail['error'] == error
    assert 'Retry-After' in (caught.value.headers or {})


def test_the_copy_key_is_under_the_projects_exports_folder() -> None:
    assert video_key(5, VIDEO.image_id, COPY) == f'store/{FILE}'


# --- every video route goes through the helpers -----------------------------------------------------------------

ROUTERS = (
    'src/routers/curation/sharing/link.py',
    'src/routers/curation/sharing/recipient.py',
)
ENDINGS = {'/playback': 'send_playback', '/file': 'send_file', '/download': 'send_download'}


def _video_routes(path: str) -> dict[str, str]:
    """``{route path: the helper its handler calls}`` of every video route in one router module."""
    found: dict[str, str] = {}
    for node in ast.walk(ast.parse((ROOT / path).read_text(encoding='utf-8'))):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        for decorator in node.decorator_list:
            if not (isinstance(decorator, ast.Call) and decorator.args):
                continue
            route = ast.literal_eval(decorator.args[0])
            if '/videos/' not in route:
                continue
            called = {
                n.func.attr
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == '_videos'
            }
            found[route] = ','.join(sorted(called))
    return found


def test_the_nine_video_routes_exist_and_each_calls_its_helper() -> None:
    found: dict[str, str] = {}
    for path in ROUTERS:
        found |= {f'{path}:{k}': v for k, v in _video_routes(path).items()}
    assert len(found) == 9, found
    for route, helper in found.items():
        want = next(h for ending, h in ENDINGS.items() if route.endswith(ending))
        assert helper == want, (route, helper)
