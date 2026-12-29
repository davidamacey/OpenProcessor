"""End to end against ``op-vision-fake``, the contract's fake engine: the real door and refusals.

The binary is not built here. It is taken from the Cargo target folder (``CARGO_TARGET_DIR``, else
``engine/target``); ``cargo build --release -p op_vision_fake`` in ``engine/`` puts it there.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import select
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grpc
import pytest
from openprocessor_vision import AsyncVisionClient, VisionClient, pb
from openprocessor_vision.masks import mask_to_array

from ._engine import secret_file


if TYPE_CHECKING:
    from collections.abc import Iterator


ROOT = Path(__file__).resolve().parents[2]
TARGET = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'engine' / 'target'))
BINARY = next(
    (
        path
        for profile in ('release', 'debug')
        if (path := TARGET / profile / 'op-vision-fake').is_file()
    ),
    None,
)

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        BINARY is None, reason=f'the fake engine binary op-vision-fake is not built under {TARGET}'
    ),
]

CLIP = b'a clip of the fake engine' * 8000


@pytest.fixture
def address(secret: Path) -> Iterator[str]:
    assert BINARY is not None
    fake = subprocess.Popen(
        [str(BINARY), '--listen', '127.0.0.1:0', '--client', f'my-app:{secret}'],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert fake.stdout is not None
        ready, _, _ = select.select([fake.stdout], [], [], 20)
        assert ready, 'the fake engine did not say where it listens'
        line = fake.stdout.readline()
        assert line.startswith('listening on '), line
        yield line.removeprefix('listening on ').split(';')[0]
    finally:
        fake.terminate()
        fake.wait(timeout=20)


def _clip() -> list[pb.AnalyzeVideoRequest]:
    upload = pb.ClipUpload(size_bytes=len(CLIP), sha256=hashlib.sha256(CLIP).hexdigest())
    return [
        pb.AnalyzeVideoRequest(start=pb.VideoStart(upload=upload, detect=pb.DetectSpec())),
        pb.AnalyzeVideoRequest(chunk=pb.VideoChunk(offset_bytes=0, data=CLIP)),
        pb.AnalyzeVideoRequest(end=pb.VideoEnd()),
    ]


def test_a_photo_in_boxes_out(address: str, secret: Path) -> None:
    with VisionClient(address, 'my-app', secret) as vision:
        caller = vision.stub.Capabilities(pb.CapabilitiesRequest()).caller
        reply = vision.stub.Detect(pb.DetectRequest(image=pb.ImageSource(content=b'a photo')))
    assert caller.name == 'my-app'
    assert reply.result.detections
    for found in reply.result.detections:
        assert found.class_name
        assert 0.0 <= found.box.x1 <= found.box.x2 <= 1.0


def test_a_clip_is_streamed_and_answered(address: str, secret: Path) -> None:
    with VisionClient(address, 'my-app', secret) as vision:
        events = list(vision.stub.AnalyzeVideo(iter(_clip())))
    assert events[-1].done.frames_answered_count == len([e for e in events if e.HasField('frame')])
    assert events[-1].done.frames_answered_count > 0


@pytest.mark.asyncio
async def test_a_clip_is_streamed_and_answered_on_asyncio(address: str, secret: Path) -> None:
    async def parts():
        for part in _clip():
            yield part

    async with AsyncVisionClient(address, 'my-app', secret) as vision:
        events = [event async for event in vision.stub.AnalyzeVideo(parts())]
    assert events[-1].done.frames_answered_count > 0


def _masked(vision: VisionClient, prompt: pb.Prompt) -> pb.SegmentPromptResponse:
    photo = pb.ImageSource(content=b'a photo')
    return vision.stub.SegmentPrompt(
        pb.SegmentPromptRequest(image=photo, prompts=[prompt], want_masks=True)
    )


def test_a_click_gives_a_mask_and_an_exclude_point_cuts_it(address: str, secret: Path) -> None:
    click, away = pb.Point(x=0.5, y=0.5), pb.Point(x=0.6, y=0.5)
    with VisionClient(address, 'my-app', secret) as vision:
        alone = _masked(vision, pb.Prompt(include=[click]))
        cut = _masked(vision, pb.Prompt(include=[click], exclude=[away]))
    (found,) = alone.results[0].candidates
    array = mask_to_array(found.mask)
    assert array.shape == (alone.image.height_px, alone.image.width_px)
    column, row = int(away.x * alone.image.width_px), int(away.y * alone.image.height_px)
    assert array[row, column], 'the picture proves nothing: the point is outside the mask anyway'
    assert not mask_to_array(cut.results[0].candidates[0].mask)[row, column]
    rows, columns = array.nonzero()
    assert found.box.x1 == pytest.approx(columns.min() / array.shape[1])
    assert found.box.y2 == pytest.approx((rows.max() + 1) / array.shape[0])


def test_a_box_is_refused_unless_the_fake_was_started_with_boxes(
    address: str, secret: Path
) -> None:
    errors = importlib.import_module('openprocessor_vision.errors')
    box = pb.Box(x1=0.1, y1=0.1, x2=0.5, y2=0.5)
    with VisionClient(address, 'my-app', secret) as vision:
        limits = vision.stub.Capabilities(pb.CapabilitiesRequest()).limits
        with pytest.raises(grpc.RpcError) as refused:
            _masked(vision, pb.Prompt(box=box))
    assert (limits.max_prompt_points, limits.max_prompt_boxes) == (14, 0)
    assert errors.reason_of(refused.value) == 'PROMPT_NOT_SUPPORTED'
    assert errors.retry_after(refused.value) is None


def _refused(vision: VisionClient, content: bytes) -> Any:
    with pytest.raises(grpc.RpcError) as refused:
        vision.stub.Detect(pb.DetectRequest(image=pb.ImageSource(content=content)))
    return refused.value


def test_refusals_say_why_and_whether_to_try_again(
    address: str, secret: Path, tmp_path: Path
) -> None:
    errors = importlib.import_module('openprocessor_vision.errors')
    other = tmp_path / 'other'
    other.mkdir()
    wrong = secret_file(other, 'not-the-secret-of-my-app-0123456789')
    with VisionClient(address, 'my-app', wrong) as vision:
        refused = _refused(vision, b'a photo')
    assert errors.reason_of(refused) == 'CREDENTIALS_REFUSED'
    assert errors.retry_after(refused) is None
    with VisionClient(address, 'my-app', secret, queue_class='live') as vision:
        refused = _refused(vision, b'a photo')
    assert errors.reason_of(refused) == 'QUEUE_CLASS_NOT_ALLOWED'
    assert errors.retry_after(refused) is None
    with VisionClient(address, 'my-app', secret) as vision:
        busy = _refused(vision, b'fake:fail=QUEUE_FULL')
    assert errors.reason_of(busy) == 'QUEUE_FULL'
    assert errors.retry_after(busy) == 0.25
