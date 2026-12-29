#!/usr/bin/env python3
"""Made-up engine tensors and what the product's own readers answer for them.

Writes ``tests/fixtures/vision/mapping/*.json``, one file per reader, for the engine's mapping of
tensors to messages:

* ``detect.json``: ``engine_inference.detections`` and ``build_response`` (``POST /detect``);
* ``faces.json``: ``engine_faces.face_result``, with and without the face vectors;
* ``text.json``: ``engine_inference.ocr_result``, unfiltered and at the floors of ``POST /ocr``;
* ``pose.json``: ``ingest_pose_items.pose_rows``;
* ``classify.json``: ``ingest_classify_items.classifications``;
* ``plate_text.json``: ``region_text.read_dominant_text`` and ``RegionTextRules`` under the library's
  plate profile, for what a line reader alone read (no tensors: the reading and its confidence);
* ``vectors.json``: ``near_duplicates.candidates.unit_rows``, the unit length of every vector the
  core routes answer.

A tensor is ``{name, datatype, shape, data}`` with the data row by row; ``null`` in a float
tensor is NaN. Each product call is fed from the tensors as written, after a round trip through
this form, and its answer is stored as it came. ``labels`` are a model's class names by class
number (the generator puts them where the product reads them). Inputs stay in the range the
engine answers: detections by falling score, pose values and text corners inside the picture,
every class number named.

``--check`` exits 1 when a committed file differs (a pre-commit hook).
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict
from unittest import mock

from _vision_files import render_json, run


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests' / 'fixtures' / 'vision' / 'mapping'
SCRIPT = 'scripts/codegen/vision_mapping_goldens.py'
_DTYPES = {'FP32': 'float32', 'FP64': 'float64', 'INT32': 'int32', 'INT64': 'int64', 'BOOL': 'bool'}
_FACE_WIDTH = 512

Tensors = list[dict[str, Any]]


class Labels(TypedDict):
    """A model's name and its class names by class number."""

    model: str
    names: list[str]


def tensor(name: str, data: Sequence[Any], *shape: int) -> dict[str, Any]:
    """One output tensor in the file's form. ``data`` is flat; FP32 values are stored as the
    float32 they are read as, NaN as ``None``."""
    import numpy as np

    from src.domain.frame_engine_outputs import OUTPUT_DATATYPES

    datatype = OUTPUT_DATATYPES[name]
    values = list(data)
    if datatype in ('FP32', 'FP64'):
        kind = _DTYPES[datatype]
        values = [None if math.isnan(v) else float(np.asarray(v, kind)) for v in values]
    if len(values) != math.prod(shape):
        msg = f'{name}: {len(values)} values for shape {shape}'
        raise ValueError(msg)
    return {'name': name, 'datatype': datatype, 'shape': list(shape), 'data': values}


def rows(name: str, table: Sequence[Sequence[Any]], width: int) -> dict[str, Any]:
    if any(len(row) != width for row in table):
        msg = f'{name}: every row holds {width} values'
        raise ValueError(msg)
    return tensor(name, [v for row in table for v in row], len(table), width)


def outputs_of(tensors: Tensors) -> dict[str, Any]:
    """The engine answer's outputs as the product's gRPC client hands them over."""
    import numpy as np

    out: dict[str, Any] = {}
    for t in tensors:
        if t['datatype'] == 'BYTES':
            values = np.array([v.encode() for v in t['data']], dtype=object)
        else:
            data = [math.nan if v is None else v for v in t['data']]
            values = np.array(data, _DTYPES[t['datatype']])
        out[t['name']] = values.reshape(t['shape'])
    return out


def _engine(tensors: Tensors) -> Any:
    from src.clients.frame_engine import EngineAnswer
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
    from src.services.engine_inference import Engine

    outputs = outputs_of(tensors)
    width, height = (int(v) for v in outputs[engine_out.SIZE])
    ran: tuple[wire.BranchState, str] = ('ok', '')
    branches = dict.fromkeys(engine_out.BRANCH_OUTPUTS, ran)
    return Engine(EngineAnswer('ok', 'generated', branches, outputs), width, height)


def size(width: int, height: int) -> dict[str, Any]:
    return tensor('size', [width, height], 2)


@contextlib.contextmanager
def _model_labels(labels: Labels | None) -> Iterator[None]:
    """A model repository that holds only ``labels``, where the product looks a class name up."""
    from src.utils.class_names import clear_class_name_cache

    with tempfile.TemporaryDirectory(prefix='vision-labels-') as repo:
        if labels is not None:
            folder = Path(repo) / labels['model']
            folder.mkdir()
            (folder / 'labels.txt').write_text('\n'.join(labels['names']) + '\n', 'utf-8')
        with mock.patch.dict(os.environ, {'OP_MODEL_REPO': repo}):
            clear_class_name_cache()
            try:
                yield
            finally:
                clear_class_name_cache()


# --- detect ------------------------------------------------------------------------------------

_LABELS: Labels = {
    'model': 'made_up_detector',
    'names': ['person', 'car', 'traffic light', 'véhicule'],
}


def _detect_case(
    name: str,
    frame: tuple[int, int],
    letterbox: tuple[float, float, float],
    boxes: Sequence[tuple[Sequence[float], float, int]],
) -> dict[str, Any]:
    """``boxes`` are ``(letterbox pixel box, score, class number)``, best score first."""
    from src.services import engine_inference as product

    tensors = [
        size(*frame),
        rows('det_boxes', [b for b, _s, _c in boxes], 4),
        tensor('det_scores', [s for _b, s, _c in boxes], len(boxes)),
        tensor('det_classes', [c for _b, _s, c in boxes], len(boxes)),
        tensor('letterbox', letterbox, 3),
    ]
    with _model_labels(_LABELS):
        eng = _engine(tensors)
        answer = product.build_response(
            product.detections(eng, _LABELS['model']), (eng.height, eng.width), _LABELS['model']
        )
    return {'name': name, 'labels': _LABELS, 'tensors': tensors, 'answer': answer}


def _detect_cases() -> list[dict[str, Any]]:
    return [
        _detect_case(
            'landscape_with_top_and_bottom_padding',
            (1920, 1080),
            (1 / 3, 0.0, 140.0),
            [
                ((100.0, 200.0, 300.5, 400.25), 0.97, 1),
                ((10.0, 100.0, 90.0, 200.0), 0.8, 2),  # starts in the top padding
                ((600.0, 420.0, 700.0, 560.0), 0.6, 3),  # past the right and the bottom edge
                ((-5.0, 300.0, 0.0, 320.0), 0.45, 0),  # left of the picture: no width left
                ((50.0, 10.0, 80.0, 120.0), 0.3, 0),  # all of it in the padding: no height left
                ((200.0, 200.0, 210.0, 210.0), 0.3, 1),  # a tie: the engine's order stands
            ],
        ),
        _detect_case(
            'portrait_with_side_padding',
            (1080, 1920),
            (1 / 3, 140.0, 0.0),
            [
                ((140.0, 0.0, 500.0, 640.0), 0.91, 0),  # exactly the picture
                ((100.0, 30.0, 200.0, 90.0), 0.55, 2),  # starts in the left padding
                ((450.0, 600.0, 640.0, 700.0), 0.26, 3),
            ],
        ),
        _detect_case(
            'fractional_padding',
            (1000, 667),
            (0.64, 0.0, 106.5),
            [((0.3, 106.5, 320.7, 533.4), 0.77, 2), ((13.1, 217.9, 600.2, 300.0), 0.51, 1)],
        ),
        _detect_case(
            'upscaled_small_picture',
            (320, 240),
            (2.0, 0.0, 80.0),
            [((64.0, 144.0, 128.0, 208.0), 0.66, 3), ((0.0, 80.0, 640.0, 560.0), 0.4, 0)],
        ),
        _detect_case('nothing_found', (640, 480), (1.0, 0.0, 80.0), []),
    ]


# --- faces -------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Face:
    """One row of the face outputs: the pixel box, the score, the five points (fractions of the
    box, so a box at an edge puts points outside the picture) and what the other branches made."""

    box: tuple[float, float, float, float]
    score: float
    #: ``None``: sums of this row alone, so a sharpness read from another row shows.
    sums: tuple[int, int, int] | None = None
    vector: tuple[float, ...] | None = (3.0, 4.0)
    expression: tuple[float, float] | None = (0.125, 0.75)

    def landmarks(self) -> list[float]:
        x1, y1, x2, y2 = self.box
        marks = ((0.02, 0.35), (0.98, 0.35), (0.5, 0.6), (0.3, 0.8), (0.7, 0.99))
        return [v for fx, fy in marks for v in (x1 + fx * (x2 - x1), y1 + fy * (y2 - y1))]


def _vector(head: tuple[float, ...], index: int) -> list[float]:
    """A vector of the face space's width that is not of unit length: ``head`` first, and one more
    value at a place of its own."""
    out = [0.0] * _FACE_WIDTH
    out[: len(head)] = head
    out[_FACE_WIDTH - 1 - index] = 12.0
    return out


def _face_case(
    name: str,
    frame: tuple[int, int],
    faces: Sequence[Face],
    *,
    overflow: int = 0,
    expressions: bool = False,
) -> dict[str, Any]:
    from src.services.engine_faces import face_result

    count = len(faces)
    nan = (math.nan, math.nan)
    vectors = [_vector(f.vector, i) for i, f in enumerate(faces) if f.vector is not None]
    tensors = [
        size(*frame),
        rows('face_boxes', [f.box for f in faces], 4),
        tensor('face_scores', [f.score for f in faces], count),
        rows('face_landmarks', [f.landmarks() for f in faces], 10),
        rows(
            'face_blur_sums',
            [f.sums or (400, 2000, 90000 + 2800 * i) for i, f in enumerate(faces)],
            3,
        ),
        tensor('face_overflow', [overflow], 1),
        rows('face_embeddings', vectors, _FACE_WIDTH),
        tensor('face_embedded', [f.vector is not None for f in faces], count),
    ]
    if expressions:
        tensors += [
            rows('face_expressions', [f.expression or nan for f in faces], 2),
            tensor('face_expressed', [f.expression is not None for f in faces], count),
        ]
    eng = _engine(tensors)
    return {
        'name': name,
        'expressions': expressions,
        'tensors': tensors,
        'with_vectors': face_result(eng, embedded=True, expressions=expressions),
        'without_vectors': face_result(eng, embedded=False, expressions=expressions),
    }


def _face_cases() -> list[dict[str, Any]]:
    return [
        _face_case(
            'edges_and_refusals',
            (1000, 800),
            [
                Face((100.25, 100.5, 420.75, 520.0), 0.99),  # large: the size share tops out
                Face((-30.0, -20.0, 120.0, 160.0), 0.97),  # over the left and top edges
                Face((900.0, 700.0, 1080.0, 850.0), 0.95),  # over the right and bottom edges
                Face((1000.0, 100.0, 1100.0, 200.0), 0.93),  # outside: no area, not answered
                Face((500.0, 300.0, 500.0, 380.0), 0.91),  # no width: not answered
                Face((600.2, 400.1, 601.4, 401.2), 0.89),  # under two pixels: sharpness 0
                # half-to-even rounding of the edges makes 40.5 to 41.5 two pixels wide
                Face((40.5, 200.0, 41.5, 230.0), 0.87),
                Face((200.0, 150.0, 260.0, 230.0), 0.85, vector=None),  # no vector
                Face((15.0, 300.0, 100.0, 400.0), 0.83),  # within 2% of the left edge
                Face((25.0, 500.0, 110.0, 600.0), 0.81),  # just clear of it
                Face((300.0, 600.0, 360.0, 790.0), 0.79),  # within 2% of the bottom edge
                Face((700.0, 100.0, 760.0, 180.0), 0.77, sums=(0, 0, 0)),  # nothing summed
            ],
            overflow=3,
        ),
        _face_case(
            'expressions_judged_or_not',
            (720, 1280),
            [
                Face((100.0, 200.0, 300.0, 460.0), 0.98, expression=(0.0, 1.0)),
                Face((400.0, 500.0, 440.0, 548.0), 0.7, expression=None),  # not judged
                Face((200.0, 800.0, 420.0, 1100.0), 0.6, vector=None, expression=(0.9, 0.05)),
                Face((-50.0, 100.0, -10.0, 160.0), 0.55),  # outside, between answered faces
                Face((500.0, 900.0, 640.0, 1080.0), 0.51, vector=(0.0, -5.0)),
            ],
            expressions=True,
        ),
        _face_case('no_faces', (640, 480), []),
        _face_case('no_faces_with_expressions', (640, 480), [], expressions=True),
        _face_case(
            'no_face_can_be_embedded',
            (640, 480),
            [Face((10.0, 20.0, 110.0, 140.0), 0.6, vector=None)],
        ),
    ]


# --- text --------------------------------------------------------------------------------------


def _text_case(
    name: str, frame: tuple[int, int], lines: Sequence[tuple[Sequence[float], str, float, float]]
) -> dict[str, Any]:
    """``lines`` are ``(quad, text, detector score, reader score)`` in reading order."""
    from src.routers.ocr import ocr_predict
    from src.services.engine_inference import ocr_result

    route = inspect.signature(ocr_predict).parameters
    floors = {key: route[key].default for key in ('min_det_score', 'min_rec_score')}
    count = len(lines)
    tensors = [
        size(*frame),
        rows('ocr_quads', [q for q, _t, _d, _r in lines], 8),
        tensor('ocr_texts', [t for _q, t, _d, _r in lines], count),
        tensor('ocr_scores', [r for _q, _t, _d, r in lines], count),
        tensor('ocr_char_min', [r / 2 for _q, _t, _d, r in lines], count),
        tensor('ocr_det_scores', [d for _q, _t, d, _r in lines], count),
        tensor('ocr_overflow', [0], 1),
    ]
    eng = _engine(tensors)
    return {
        'name': name,
        'floors': floors,
        'tensors': tensors,
        'all_lines': ocr_result(eng, filter_by_score=False, **floors),
        'at_floors': ocr_result(eng, filter_by_score=True, **floors),
    }


def _text_cases() -> list[dict[str, Any]]:
    upright = (100.0, 50.0, 420.0, 50.0, 420.0, 90.0, 100.0, 90.0)
    return [
        _text_case(
            'lines_at_and_around_the_floors',
            (1280, 720),
            [
                (upright, 'EXIT 42', 0.99, 0.98),
                ((600.0, 100.0, 900.0, 160.0, 885.0, 230.0, 585.0, 170.0), 'tilted', 0.9, 0.95),
                ((0.0, 0.0, 1280.0, 0.0, 1280.0, 40.0, 0.0, 40.0), ' edge to edge ', 0.8, 0.9),
                ((10.5, 300.25, 90.0, 290.0, 93.0, 320.0, 13.5, 330.25), 'café № 5', 0.5, 0.8),
                (upright, 'det too low', 0.4999, 0.99),
                (upright, 'rec too low', 0.99, 0.7999),
                ((1000.0, 600.0, 1100.0, 600.0, 1100.0, 640.0, 1000.0, 640.0), '', 0.7, 0.85),
                (
                    (50.0, 650.0, 400.0, 650.0, 400.0, 700.0, 50.0, 700.0),
                    'سيارة 赤い車 🚗',
                    0.6,
                    0.81,
                ),
            ],
        ),
        _text_case('no_lines', (640, 480), []),
    ]


# --- the text of a plate ------------------------------------------------------------------------


def _plate_text_cases() -> list[dict[str, Any]]:
    from src.config.library_plates import LIBRARY_PLATE_PROFILE
    from src.services.detection.region_text import DominantTextConfig, OcrLine, read_dominant_text
    from src.services.detection.region_text_rules import NO_READING_WORDS, RegionTextRules

    config = DominantTextConfig.from_profile(LIBRARY_PLATE_PROFILE)
    rules = RegionTextRules.from_profile(LIBRARY_PLATE_PROFILE)
    readings = [
        ('7ABC123', 0.97),
        ('7abc123', 0.97),
        ('AB-12 CD', 0.8),
        ('ÄB12', 0.9),
        ('STRAßE1', 0.9),
        ('A', 0.99),
        ('--', 0.99),
        ('A1', 0.99),
        ('AB12345678', 0.99),
        ('AB123456789', 0.99),
        ('XK42', 0.6),
        ('XK42', 0.5999),
        ('NO PLATE', 0.99),
        ('NOP', 0.99),
        ('NO', 0.99),
        ('NOPLATE1', 0.99),
        ('999', 0.99),
        ('99', 0.99),
        ('12345', 0.99),
        ('CBA', 0.99),
        ('ABD', 0.99),
        ('135', 0.99),
        ('AB1', 0.99),
        ('N/A', 0.99),
        *((word, 0.99) for word in sorted(NO_READING_WORDS)),
    ]
    cases = []
    for text, confidence in readings:
        line = OcrLine(box=(0.0, 0.0, 1.0, 1.0), text=text, score=confidence)
        read = read_dominant_text([line], config).text
        answer = '' if read is None or rules.invalid_reason(read) else read
        cases.append({'reading': text, 'confidence': confidence, 'text': answer})
    return cases


# --- pose and classify -------------------------------------------------------------------------


def _pose_case(
    name: str, points: int, labels: Labels, people: Sequence[tuple[Sequence[float], float]]
) -> dict[str, Any]:
    """``people`` are ``(normalized box, score)``; the key points are made from the box."""
    from src.domain import frame_engine_wire as wire
    from src.services.curation.ingest_pose_items import pose_rows

    flat = []
    for (x1, y1, x2, y2), _score in people:
        flat.append(
            [
                v
                for k in range(points)
                for v in (
                    x1 + (x2 - x1) * (k + 1) / (points + 1),
                    y1 + (y2 - y1) * (k % 3) / 2,
                    k / (points - 1),
                )
            ]
        )
    count = len(people)
    tensors = [
        size(1920, 1080),
        rows('pose_boxes', [box for box, _s in people], 4),
        rows('pose_keypoints', flat, points * 3),
        tensor('pose_scores', [score for _b, score in people], count),
        tensor('pose_classes', [0] * count, count),
    ]
    spec = wire.PoseSpec(labels['model'], 640, 114)
    with _model_labels(labels):
        found = pose_rows(outputs_of(tensors), spec)
    return {
        'name': name,
        'keypoint_count': points,
        'labels': labels,
        'tensors': tensors,
        'answer': [dataclasses.asdict(row) for row in found],
    }


def _pose_cases() -> list[dict[str, Any]]:
    person: Labels = {'model': 'made_up_pose', 'names': ['person']}
    hand: Labels = {'model': 'made_up_hand', 'names': ['hand']}
    return [
        _pose_case(
            'two_people_seventeen_points',
            17,
            person,
            [((0.1, 0.2, 0.4, 0.9), 0.93), ((0.0, 0.0, 1.0, 1.0), 0.41)],
        ),
        _pose_case('three_points_without_names', 3, hand, [((0.5, 0.5, 0.75, 0.8), 0.7)]),
        _pose_case('nobody', 17, person, []),
    ]


def _classify_case(
    name: str,
    top_k: int,
    boxes: Sequence[Sequence[tuple[int, float]] | None],
) -> dict[str, Any]:
    """``boxes`` are each box's ``(class number, probability)`` best first, ``None`` for a box the
    engine did not send."""
    from src.services.curation.ingest_classify_items import classifications
    from src.services.engine_classify import CLASSIFY_INPUT_SIZE, classify_spec_of

    labels: Labels = {
        'model': 'made_up_classifier',
        'names': ['sedan', 'pickup truck', 'bus', 'vélo'],
    }
    empty = [(0, 0.0)] * top_k
    count = len(boxes)
    tensors = [
        size(640, 480),
        rows('crop_class_ids', [[c for c, _p in box or empty] for box in boxes], top_k),
        rows('crop_class_scores', [[p for _c, p in box or empty] for box in boxes], top_k),
        tensor('crop_classified', [box is not None for box in boxes], count),
    ]
    spec = dataclasses.replace(classify_spec_of(labels['model'], CLASSIFY_INPUT_SIZE), top_k=top_k)
    with _model_labels(labels):
        found = classifications(outputs_of(tensors), spec, count)
    return {
        'name': name,
        'top_k': top_k,
        'labels': labels,
        'tensors': tensors,
        'answer': [None if c is None else dataclasses.asdict(c) for c in found],
    }


def _classify_cases() -> list[dict[str, Any]]:
    return [
        _classify_case('best_class', 1, [[(1, 0.875)], None, [(3, 0.25)], [(0, 1.0)]]),
        _classify_case(
            'best_of_three',
            3,
            [[(2, 0.5), (1, 0.3), (0, 0.1)], None, [(3, 0.4), (0, 0.4), (2, 0.1)]],
        ),
        _classify_case('no_boxes', 1, []),
    ]


# --- vectors -----------------------------------------------------------------------------------


def _vector_case(name: str, table: Sequence[Sequence[float]]) -> dict[str, Any]:
    import numpy as np

    from src.services.near_duplicates.candidates import unit_rows

    width = len(table[0])
    matrix = np.array(table, np.float32).reshape(len(table), width)
    return {
        'name': name,
        'shape': [len(table), width],
        'data': [None if math.isnan(v) else v for row in matrix.tolist() for v in row],
        'answer': unit_rows(matrix).tolist(),
    }


def _vector_cases() -> list[dict[str, Any]]:
    rng = random.Random(20261228)
    return [
        _vector_case(
            'plain_zero_and_unit_rows',
            [
                [3.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [-2.0, 0.0, 2.0, -1.0],
                [0.0, 0.0, -1.0, 0.0],
                [1000.0, -1000.0, 1000.0, 1000.0],
                [0.001, 0.002, -0.002, 0.0],
            ],
        ),
        _vector_case('a_row_that_holds_nan_is_a_zero_row', [[1.0, math.nan, 0.0], [0.0, 2.0, 0.0]]),
        _vector_case(
            'seeded_rows', [[rng.uniform(-8.0, 8.0) for _ in range(16)] for _ in range(6)]
        ),
    ]


FILES = {
    'detect.json': ('src.services.engine_inference.detections', _detect_cases),
    'faces.json': ('src.services.engine_faces.face_result', _face_cases),
    'text.json': ('src.services.engine_inference.ocr_result', _text_cases),
    'pose.json': ('src.services.curation.ingest_pose_items.pose_rows', _pose_cases),
    'classify.json': (
        'src.services.curation.ingest_classify_items.classifications',
        _classify_cases,
    ),
    'plate_text.json': (
        'src.services.detection.region_text.read_dominant_text',
        _plate_text_cases,
    ),
    'vectors.json': ('src.services.near_duplicates.candidates.unit_rows', _vector_cases),
}


def render() -> dict[str, str]:
    """Each file's text for the product's readers as they stand."""
    return {
        name: render_json({'generated_by': SCRIPT, 'function': function, 'cases': cases()})
        for name, (function, cases) in FILES.items()
    }


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=Path(__file__), out=OUT, render=render, sandbox=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
