#!/usr/bin/env python3
"""The vector spaces and default models of the product, for the engine's vision service.

Writes ``contracts/json/vision_spaces.json``. Nothing in it is typed here: the image spaces come
from ``src/services/core_encoder.py`` (the catalogue ``examples/embedding/catalog.tsv``), the face
space from ``src/config/faces.py``, each default model from ``ServedModels`` with the plan spec the
product sends the engine, the text floors from the ``POST /ocr/predict`` route, and the text towers'
context length, padding and cleaning from what the product's own text calls hand the tokenizer.

The values are those of a deployment with no model setting: the generator runs in a clean
environment. Text token numbers are ``tests/fixtures/vision/token_ids.json``.

``--check`` exits 1 when the committed file differs (a pre-commit hook).
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import sys
from pathlib import Path
from typing import Any
from unittest import mock

from _vision_files import render_json, run


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'vision_spaces.json'
SCRIPT = 'scripts/codegen/vision_spaces.py'
#: A text that the cleaning changes: what reaches the tokenizer says whether a tower cleans.
PROBE = ' &amp; '


class _RecordingTokenizer:
    """Stands where the tokenizer stands and keeps what each tower asks of it."""

    def __init__(self) -> None:
        self.text = ''
        self.context = 0

    def __call__(self, text: str, *, truncation: bool, max_length: int) -> dict[str, list[int]]:
        self.text, self.context = text, max_length
        return {'input_ids': [1] if truncation else []}


def _tower(recorder: _RecordingTokenizer, model: str, row: list[int]) -> dict[str, Any]:
    if len(row) != recorder.context:
        msg = f'{model}: {len(row)} token numbers for a context of {recorder.context}'
        raise RuntimeError(msg)
    return {
        'model': model,
        'context_length': recorder.context,
        'pad_id': row[-1],
        'clean': recorder.text != PROBE,
    }


def _text_towers() -> dict[str, dict[str, Any]]:
    """``{encoder: text tower}``, read from the product's two text calls with the tokenizer and the
    engine client replaced."""
    import numpy as np

    from src.clients.pe_encoder import PEEncoder
    from src.services import clip_text_encoder
    from src.services.core_encoder import encoder_of
    from src.utils import cache

    recorder = _RecordingTokenizer()
    sent: list[list[int]] = []

    class _Engine:
        def encode_text(self, tokens: Any) -> Any:
            sent.append(np.asarray(tokens)[0].tolist())
            return np.ones(encoder_of('mobileclip').frame.width, np.float32)

    with mock.patch.object(cache, 'get_clip_tokenizer', return_value=recorder):
        tokens = PEEncoder()._load_tokenizer()([PROBE])
        pe = _tower(recorder, encoder_of('pe').text_model, tokens[0].tolist())
        with mock.patch.object(clip_text_encoder, 'engine_client', _Engine):
            clip_text_encoder.ClipTextEncoder().encode_text([PROBE])
        mobileclip = _tower(recorder, encoder_of('mobileclip').text_model, sent[0])
    return {'pe': pe, 'mobileclip': mobileclip}


def _cut(use: Any) -> dict[str, Any]:
    return {'input_size': use.size, 'recipe': use.recipe, 'fill': use.fill}


def _image_spaces() -> list[dict[str, Any]]:
    """One row per space key, the install's frame space first, then its crop space."""
    from src.config.crop_encoder import CROP_ENCODERS
    from src.config.settings import ServedModels
    from src.services.core_encoder import ENCODER_KEYS, encoder_of, use_of_version
    from src.services.embedding_spaces.catalog import load_catalog

    contexts = {
        (r.model_key, r.version): r.input_spec['text']['context_length']
        for r in load_catalog()
        if 'text' in r.input_spec
    }
    towers = _text_towers()
    spaces: dict[str, dict[str, Any]] = {}

    def add(encoder: str, use: Any, target: str) -> None:
        model_key, version = use.space.rsplit('_v', 1)
        tower = towers[encoder]
        if contexts[model_key, int(version)] != tower['context_length']:
            msg = f'{use.space}: the catalogue and the text call differ on the context length'
            raise RuntimeError(msg)
        row = spaces.setdefault(
            use.space,
            {
                'space': use.space,
                'encoder': encoder,
                'dimension': use.width,
                'unit_length': True,
                'image_model': use.model,
                'frame': None,
                'crop': None,
                'text': tower,
            },
        )
        row[target] = _cut(use)

    for key in ENCODER_KEYS:
        encoder = encoder_of(key)
        add(key, encoder.frame, 'frame')
        add(key, encoder.crop, 'crop')
        if key == 'pe':
            for size, (model_key, version) in CROP_ENCODERS.items():
                if size != ServedModels.PE_CROP_SIZE:
                    add(key, use_of_version(model_key, version, 'crop'), 'crop')
    return list(spaces.values())


def _face_space() -> dict[str, Any]:
    from src.config.faces import FACE_INPUT_SIZE, FACE_SPACE_ENCODER, FRAME_ENGINE_FACE_RECOGNISER
    from src.domain.embedding_spaces import space_key
    from src.services.embedding_spaces.catalog import load_catalog

    (row,) = [r for r in load_catalog() if (r.model_key, r.version) == FACE_SPACE_ENCODER]
    if row.image_model != FRAME_ENGINE_FACE_RECOGNISER:
        msg = 'the catalogue and src/config/faces.py name different face recognisers'
        raise RuntimeError(msg)
    return {
        'space': space_key(*FACE_SPACE_ENCODER),
        'dimension': row.native_dim,
        'unit_length': True,
        'image_model': row.image_model,
        'input_size': FACE_INPUT_SIZE,
    }


def _defaults() -> dict[str, Any]:
    """Each default model as the plan the product sends the engine writes it."""
    from src.config.settings import ServedModels
    from src.routers.ocr import ocr_predict
    from src.services import engine_inference
    from src.services.engine_classify import CLASSIFY_INPUT_SIZE, classify_spec_of
    from src.services.engine_faces import expression_spec

    async def dynamic_shape(_model: str, _may_load: Any = None) -> Any:
        return engine_inference._Served(engine_inference.DEFAULT_DETECTOR_SIZE, 1)

    async def plan() -> Any:
        with mock.patch.object(engine_inference, 'served_input', dynamic_shape):
            return engine_inference.engine_plan(
                ['detect', 'pose', 'faces', 'ocr'],
                detector=await engine_inference.detector_spec(ServedModels.YOLO_MODEL),
                pose=await engine_inference.pose_spec(),
            )

    classify = classify_spec_of(ServedModels.CLASSIFY_MODEL, CLASSIFY_INPUT_SIZE)
    sent = json.loads(
        dataclasses.replace(
            asyncio.run(plan()), expressions=expression_spec(), crop_classify=classify
        ).to_json()
    )
    route = inspect.signature(ocr_predict).parameters
    return {
        'detector': sent['detector'],
        'pose': sent['pose'],
        'classify': sent['crop_classify'],
        'crop_batch': engine_inference.CROP_BATCH,
        'faces': sent['faces'],
        'expressions': sent['expressions'],
        'text': sent['ocr'],
        'text_floors': {name: route[name].default for name in ('min_det_score', 'min_rec_score')},
    }


def render() -> str:
    """The file's text for the product as it stands."""
    from src.config.settings import ServedModels
    from src.services.core_encoder import install_encoder

    served = install_encoder()
    text: str = render_json(
        {
            'generated_by': SCRIPT,
            'notes': [
                'The values of a deployment with no model setting.',
                (
                    'input_size of the detector and pose specs is what the product uses for a '
                    'model with a dynamic shape; a model with a fixed shape is run at its own '
                    'size.'
                ),
                (
                    'frame and crop are the cut of a whole picture and of a box; null when the '
                    'product makes no such vector in that space.'
                ),
            ],
            'default_encoder': served.key,
            'default_frame_space': served.frame.space,
            'default_crop_space': served.crop.space,
            'default_crop_size': ServedModels.PE_CROP_SIZE,
            'image_spaces': _image_spaces(),
            'face_space': _face_space(),
            'defaults': _defaults(),
        }
    )
    return text


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=Path(__file__), out=OUT, render=render, sandbox=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
