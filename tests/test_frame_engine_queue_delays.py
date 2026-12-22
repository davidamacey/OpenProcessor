"""A lone photo does not wait in a batching queue: delays of 2 to 5 ms, the preferred sizes kept.

The frame engine's dynamic batcher holds a request until a preferred or the maximum batch forms or
``max_queue_delay_microseconds`` runs out (user guide, "Dynamic Batcher"); a photo through the
detector and then an encoder waited 40 to 65 ms in the queues alone (docs/design/v080_rust/02_sources.md,
finding F5). A bulk ingest keeps 32 to 128 requests in flight, so it fills the batches anyway; the
measured sweeps (docs/PERFORMANCE.md, "The frame engine arms") lost nothing at 2 ms for the encoder and 5 ms for the
detector.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DETECTORS = ('yolov11_small_trt_end2end', 'yolo26_small_trt', 'plate_detector')
ENCODERS = ('pe_image_encoder', 'pe_crop_encoder', 'mobileclip2_s2_image_encoder')
FACES = ('arcface_w600k_r50', 'arcface_w600k_r50_uint8')
#: The preferred sizes each model had before the delays were cut; the review kept them. Two follow a later cap of the
#: max batch (the TensorRT arena is linear in it): the YOLO26 detector at 16 (97f4655230) and ArcFace uint8 at 32
#: (4e7ca9d87e); the sizes above the cap went with it.
PREFERRED = {
    'yolov11_small_trt_end2end': [8, 16, 32, 64],
    'yolo26_small_trt': [4, 8, 16],
    'plate_detector': [8],
    'pe_image_encoder': [4, 8, 16, 32],
    'pe_crop_encoder': [4, 8, 16, 32],
    'mobileclip2_s2_image_encoder': [8, 16, 32, 64],
    'arcface_w600k_r50': [8, 16, 32, 64],
    'arcface_w600k_r50_uint8': [8, 16, 32],
}


def _config(model: str) -> str:
    return (ROOT / 'models' / model / 'config.pbtxt').read_text()


def _delay(model: str) -> int:
    found = re.search(r'max_queue_delay_microseconds:\s*(\d+)', _config(model))
    assert found, model
    return int(found.group(1))


@pytest.mark.parametrize('model', DETECTORS)
def test_a_detector_waits_at_most_five_milliseconds(model: str) -> None:
    assert _delay(model) == 5000


@pytest.mark.parametrize('model', ENCODERS)
def test_an_image_encoder_waits_at_most_two_milliseconds(model: str) -> None:
    assert _delay(model) == 2000


@pytest.mark.parametrize('model', FACES)
def test_the_face_recogniser_waits_at_most_five_milliseconds(model: str) -> None:
    assert _delay(model) == 5000


@pytest.mark.parametrize('model', sorted(PREFERRED))
def test_the_preferred_batch_sizes_are_kept(model: str) -> None:
    found = re.search(r'preferred_batch_size:\s*\[([^\]]*)\]', _config(model))
    assert found, model
    assert [int(s) for s in found.group(1).split(',')] == PREFERRED[model]
