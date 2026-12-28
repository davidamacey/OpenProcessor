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
