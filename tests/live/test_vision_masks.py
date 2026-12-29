"""The first real answer of SAM 3 through the one engine (plan 39, card msk-first-proof): another app
signs in, sends a photo with a click or with a word, and gets the mask of the object, held against the
true mask of COCO (``vision_mask_objects.json``: ten val2017 photos, one object each).

Needs the real-engine stack with the real segmenter (``docker/test/compose.real-segmenter.yml`` before
``compose.real-engine.yml``, tier ``py-gpu``), the SAM 3 files as ``OP_TEST_SAM3_DIR`` and the val2017
photos as ``OP_PARITY_COCO``. A missing input fails.
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grpc
import pytest
from openprocessor_vision import VisionClient, errors, pb
from openprocessor_vision.masks import mask_to_coco

from scripts.validation.mask_measures import decode, overlap

from ._run import run_logged
from ._vision_engine import CALL_S, CLIENT, Engine, capability, open_engine
from .conftest import compose, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np
    from numpy.typing import NDArray


pytestmark = pytest.mark.live

logger = logging.getLogger(__name__)

OBJECTS: list[dict[str, Any]] = json.loads(
    Path(__file__).with_name('vision_mask_objects.json').read_text(encoding='utf-8')
)['objects']
#: The median overlap with the true masks, of the clicks and of the words each (plan 39). Fixed before
#: the first run: a miss is looked into, never lowered.
BAR = 0.80
MODEL = 'sam3'
#: From a healthy segmenter to the engine listing its model: the engine asks it every 2 s.
LISTED_S = 60.0


@pytest.fixture(scope='module')
def engine(api: Any) -> Iterator[Engine]:
    yield from open_engine()


@pytest.fixture(scope='module')
def served(engine: Engine) -> str:
    """The name of the loaded model of ``SegmentPrompt``, once the engine lists it."""

    def loaded() -> bool:
        answer = engine.client.stub.Capabilities(pb.CapabilitiesRequest(), timeout=CALL_S)
        return any(
            model.state == pb.MODEL_STATE_LOADED
            for task in answer.tasks
            if task.task == pb.TASK_SEGMENT_PROMPT
            for model in task.models
        )

    assert wait_until(loaded, timeout=LISTED_S, interval=2.0), 'no loaded model for SegmentPrompt'
    name = str(capability(engine, pb.TASK_SEGMENT_PROMPT).model.name)
    assert name == MODEL
    return name


def _photo(entry: dict[str, Any]) -> bytes:
    folder = os.environ.get('OP_PARITY_COCO')
    if not folder:
        pytest.fail('OP_PARITY_COCO is not set: the folder of the COCO val2017 photos')
    return (Path(folder) / entry['file_name']).read_bytes()


def _request(entry: dict[str, Any], prompt: pb.Prompt, model: str = '') -> pb.SegmentPromptRequest:
    return pb.SegmentPromptRequest(
        image=pb.ImageSource(content=_photo(entry)),
        prompts=[prompt],
        want_masks=True,
        model=model,
    )


def _click(entry: dict[str, Any]) -> pb.Prompt:
    return pb.Prompt(include=[pb.Point(x=entry['click']['x'], y=entry['click']['y'])])


def _refusal(client: VisionClient, request: pb.SegmentPromptRequest) -> grpc.RpcError:
    with pytest.raises(grpc.RpcError) as caught:
        client.stub.SegmentPrompt(request, timeout=CALL_S)
    return caught.value


def _pixels(mask: pb.MaskRuns, entry: dict[str, Any]) -> NDArray[np.bool_]:
    """The answered mask as pycocotools reads it; it is the displayed photo's size."""
    size = (entry['height_px'], entry['width_px'])
    assert (mask.height_px, mask.width_px) == size
    assert sum(mask.runs) == size[0] * size[1], 'the runs do not cover the picture'
    return decode(mask_to_coco(mask))


def _segmenter_mib() -> int:
    """What the segmenter's process holds on its card, as ``nvidia-smi`` counts it (0: not listed)."""
    container = compose('ps', '-q', 'segmenter').stdout.strip()
    pids = set(run_logged(['docker', 'top', container, '-o', 'pid'], timeout=60).stdout.split()[1:])
    held = run_logged(
        ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'],
        timeout=60,
    ).stdout
    rows = [line.replace(' ', '').split(',') for line in held.splitlines() if line.strip()]
    return sum(int(mib) for pid, mib in rows if pid in pids and mib.isdigit())


def test_a_call_without_the_secret_is_refused(engine: Engine, tmp_path: Path) -> None:
    wrong = tmp_path / 'secret'
    wrong.write_text('not-the-secret\n', encoding='ascii')
    with VisionClient(engine.address, CLIENT, wrong) as stranger:
        refused = _refusal(stranger, _request(OBJECTS[0], _click(OBJECTS[0])))
    assert refused.code() == grpc.StatusCode.UNAUTHENTICATED
    assert errors.reason_of(refused) == 'CREDENTIALS_REFUSED'


def test_a_box_and_a_model_that_is_not_served_are_refused(engine: Engine, served: str) -> None:
    entry = OBJECTS[0]
    x, y, width, height = entry['bbox_px']
    box = pb.Box(
        x1=x / entry['width_px'],
        y1=y / entry['height_px'],
        x2=min((x + width) / entry['width_px'], 1.0),
        y2=min((y + height) / entry['height_px'], 1.0),
    )
    refused = _refusal(engine.client, _request(entry, pb.Prompt(box=box)))
    assert errors.reason_of(refused) == 'PROMPT_NOT_SUPPORTED'
    refused = _refusal(engine.client, _request(entry, _click(entry), model='no-such-model'))
    assert errors.reason_of(refused) == 'MODEL_UNKNOWN'
    # the card's promise: the refusal names what is served
    assert served in refused.details()


def test_a_click_and_a_word_match_the_ground_truth(
    engine: Engine, served: str, record_property: Any
) -> None:
    """Every call's time and overlap go into the report, and the segmenter's memory after them. The
    word follows the click on the same photo, which the segmenter has then encoded already."""
    overlaps: dict[str, dict[int, float]] = {'click': {}, 'word': {}}
    unanswered_clicks: list[int] = []
    for entry in OBJECTS:
        image = entry['image_id']
        truth = decode(entry['mask'])
        prompts = {'click': _click(entry), 'word': pb.Prompt(text=entry['category_name'])}
        for kind, prompt in prompts.items():
            request = _request(entry, prompt)
            started = time.perf_counter()
            answer = engine.client.stub.SegmentPrompt(request, timeout=CALL_S)
            took_ms = (time.perf_counter() - started) * 1000

            assert answer.model.name == served
            assert (answer.image.height_px, answer.image.width_px) == truth.shape
            (result,) = answer.results
            assert result.status.state == pb.ITEM_STATE_OK, result.status.reason
            if kind == 'click' and len(result.candidates) != 1:
                unanswered_clicks.append(image)
            # the best candidate is the model's surest, never the one that fits the truth best
            best = max(result.candidates, key=lambda c: c.score, default=None)
            found = 0.0 if best is None else overlap(_pixels(best.mask, entry), truth)

            overlaps[kind][image] = round(found, 3)
            record_property(f'{kind}_{image}_ms', round(took_ms, 1))
            record_property(f'{kind}_{image}_iou', round(found, 3))
            logger.info(
                '%s %s (%s): %.1f ms, IoU %.3f', kind, image, entry['category_name'], took_ms, found
            )

    medians = {kind: statistics.median(found.values()) for kind, found in overlaps.items()}
    memory_mib = _segmenter_mib()
    for kind, median in medians.items():
        record_property(f'{kind}_median_iou', round(median, 3))
    record_property('segmenter_memory_mib', memory_mib)
    logger.info('medians %s, the segmenter holds %s MiB', medians, memory_mib)

    assert not unanswered_clicks, f'no mask for the click of images {unanswered_clicks}'
    assert all(median >= BAR for median in medians.values()), (medians, overlaps)
