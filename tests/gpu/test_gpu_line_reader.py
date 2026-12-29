"""The frame engine's line reader on a real GPU: parity with run R7's script and throughput against
today's region text path (card T1, "Owed").

Run (GPU tier; needs the frame engine image and a running engine with ``plate_reader``,
``paddleocr_det_trt_uint8`` and ``paddleocr_rec_trt_uint8`` loaded, see docker/test/README.md
"GPU tier"; install the reader with ``./openprocessor models install --only plate_reader``):

    OP_TEST_FRAME_ENGINE_GRPC=<engine host:port> \\
    OP_TEST_OPENALPR_ROOT=<the OpenALPR benchmark checkout R7 read> \\
    OP_TEST_PLATE_PREDS=<artifacts_local/research/R7/full/preds_openalpr_cct-s-v2-global-model.jsonl> \\
        .venv/bin/python -m pytest tests/gpu/test_gpu_line_reader.py -q --no-cov -m gpu

An unreachable engine or a missing input FAILS these tests; they are never skipped. Readings are
text of a person's data: nothing here prints or stores one, a failure message names counts only.

Pass rules (docs/research/plate_reading_eval.md, rule 5 and the T1 card):

- parity: on the 200 evenly spaced public check crops at least 98% of the engine's readings equal the
  research script's (the resize filters differ: the engine's resampler, not OpenCV's);
- accuracy: on all public crops the exact match with the human text is inside R7's interval for this
  reader, 87.2% to 92.7%;
- throughput: crops per second with 32 calls in flight through the line reader is not below today's
  region text path (detector and recogniser) on the same crops, best of 3 repetitions each.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from tenacity import Retrying, retry_if_exception, stop_after_delay, wait_exponential_jitter

from scripts.research.plates import product
from scripts.research.plates.read_plates import Item, load_openalpr
from src.config.engine_client import engine_headers
from src.domain import frame_engine_wire as wire
from src.services import engine_inference


pytestmark = pytest.mark.gpu

READER = engine_inference.LINE_READER_MODEL
#: the models the module calls, loaded first when the engine did not preload them (conftest.py)
ENGINE_MODELS = (engine_inference.OCR_DETECTOR, engine_inference.OCR_RECOGNISER, READER)
CHECK_CROPS = 200
PARITY_FLOOR = 0.98
ACCURACY_INTERVAL = (0.872, 0.927)
IN_FLIGHT = 32
REPETITIONS = 3
CALL_TIMEOUT_S = 120
#: How long one call waits for the engine's budget across overload retries (the product's worker
#: deadline, ``frame_engine.DEADLINE_SECONDS``).
OVERLOAD_WAIT_S = 120
#: The shorter side a region cut is raised to, as the profile's ``text_crop_min_height`` default.
REGION_MIN_SIDE = 56


def _need_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f'GPU tier needs {name}')
    return value


@pytest.fixture(scope='module')
def engine() -> Any:
    from tritonclient.grpc import InferenceServerClient

    url = _need_env('OP_TEST_FRAME_ENGINE_GRPC')
    e = InferenceServerClient(url=url)
    try:
        ready = e.is_model_ready(wire.MODEL_NAME, headers=engine_headers())
    except Exception as exc:
        pytest.fail(f'GPU tier needs a frame engine at {url}: {exc}')
    assert ready, f'the frame engine at {url} is not ready'
    return e


@pytest.fixture(scope='module')
def crops() -> list[Item]:
    return load_openalpr(Path(_need_env('OP_TEST_OPENALPR_ROOT')))


@pytest.fixture(scope='module')
def check_crops() -> list[Item]:
    """The 200 evenly spaced crops of R7's public check (the research script's own selection)."""
    return load_openalpr(Path(_need_env('OP_TEST_OPENALPR_ROOT')), CHECK_CROPS)


def _png(crop: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', crop)
    assert ok
    return bytes(buf)


def _plan(*, line_reader: bool) -> wire.EnginePlan:
    spec = engine_inference.ocr_spec()
    if line_reader:
        spec = wire.OcrSpec(
            **{**spec.__dict__, 'line_reader': engine_inference.line_reader_spec(READER)}
        )
    else:
        spec = wire.OcrSpec(**{**spec.__dict__, 'det_limit': 'min', 'det_side': REGION_MIN_SIDE})
    return wire.EnginePlan(branches=('ocr',), ocr=spec)


def _infer_waiting_its_turn(engine: Any, inputs: list[Any]) -> Any:
    """One engine call, an overload (``RESOURCE_EXHAUSTED``) retried with a jittered backoff until
    ``OVERLOAD_WAIT_S``: a photo waits its turn, as the product client does
    (``src/clients/frame_engine.py``, ``process``)."""
    from tritonclient.utils import InferenceServerException

    def overloaded(exc: BaseException) -> bool:
        return isinstance(exc, InferenceServerException) and 'RESOURCE_EXHAUSTED' in str(
            exc.status()
        )

    for attempt in Retrying(
        retry=retry_if_exception(overloaded),
        wait=wait_exponential_jitter(initial=0.05, max=2.0, jitter=0.2),
        stop=stop_after_delay(OVERLOAD_WAIT_S),
        reraise=True,
    ):
        with attempt:
            return engine.infer(
                wire.MODEL_NAME, inputs, client_timeout=CALL_TIMEOUT_S, headers=engine_headers()
            )
    raise AssertionError('unreachable')


def _read(engine: Any, picture: bytes, plan_text: bytes) -> str:
    """The normalised text of the picture: every line the engine answers, joined."""
    from tritonclient.grpc import InferInput

    inputs = []
    for name, value in ((wire.IMAGE, picture), (wire.PLAN, plan_text)):
        inp = InferInput(name, [1], 'BYTES')
        inp.set_data_from_numpy(np.array([value], dtype=np.object_))
        inputs.append(inp)
    result = _infer_waiting_its_turn(engine, inputs)
    status = json.loads(result.as_numpy('branch_status')[0])
    assert status == {'ocr': {'status': 'ok'}}, status
    texts = [t.decode() if isinstance(t, bytes) else str(t) for t in result.as_numpy('ocr_texts')]
    return product.normalize(''.join(texts))


def _read_all(engine: Any, items: list[Item], *, line_reader: bool) -> list[str]:
    plan_text = _plan(line_reader=line_reader).to_json().encode()
    pictures = [_png(i.crop) for i in items]
    with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
        return list(pool.map(lambda p: _read(engine, p, plan_text), pictures))


def _research_readings() -> dict[str, str]:
    rows = [
        json.loads(line) for line in Path(_need_env('OP_TEST_PLATE_PREDS')).read_text().splitlines()
    ]
    return {r['id']: product.normalize(r['text']) for r in rows}


def test_the_engine_reads_what_the_research_script_read(
    engine: Any, check_crops: list[Item]
) -> None:
    check = check_crops
    assert len(check) == CHECK_CROPS, len(check)
    research = _research_readings()
    missing = [i.id for i in check if i.id not in research]
    assert not missing, (
        f'OP_TEST_PLATE_PREDS has no reading for {len(missing)} of the {len(check)} check crops: '
        'point it at the full R7 run (R7/full), not the 50-crop dry run'
    )
    got = _read_all(engine, check, line_reader=True)
    same = sum(1 for item, text in zip(check, got, strict=True) if text == research[item.id])
    assert same / len(check) >= PARITY_FLOOR, f'{same} of {len(check)} readings equal'


def test_the_engine_reads_the_public_crops_inside_the_researched_interval(
    engine: Any, crops: list[Item]
) -> None:
    got = _read_all(engine, crops, line_reader=True)
    exact = sum(1 for item, text in zip(crops, got, strict=True) if text == item.truth)
    lo, hi = ACCURACY_INTERVAL
    assert lo <= exact / len(crops) <= hi, f'{exact} of {len(crops)} exact'


def _best_rate(engine: Any, items: list[Item], *, line_reader: bool) -> float:
    _read_all(engine, items, line_reader=line_reader)  # warm the instances and the plan caches
    rates = []
    for _ in range(REPETITIONS):
        started = time.perf_counter()
        _read_all(engine, items, line_reader=line_reader)
        rates.append(len(items) / (time.perf_counter() - started))
    return max(rates)


def test_the_line_reader_is_not_slower_than_todays_region_text_path(
    engine: Any, check_crops: list[Item]
) -> None:
    check = check_crops
    reader = _best_rate(engine, check, line_reader=True)
    today = _best_rate(engine, check, line_reader=False)
    assert reader >= today, f'{reader:.1f} against {today:.1f} crops per second'
