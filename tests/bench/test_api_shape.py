"""The 0.7 and 0.8 request shapes of the bench clients ask for the same branches."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.bench.api_shape import (
    Work,
    analyze_branches,
    analyze_form,
    analyze_params,
    near_duplicates_field,
)
from src.domain.processing_plan import ALLOWED


def _legacy_analyze_branches(params: dict[str, str]) -> set[str]:
    """What 0.7's flags made ``/analyze`` run (detect and faces were always on there)."""
    asked = {'detect', 'faces'}
    if params['include_embedding'] == 'true':
        asked |= {'embed_frame', 'embed_crops'}
    if params['include_face_embeddings'] == 'true':
        asked.add('face_embed')
    if params['enable_ocr'] == 'true':
        asked.add('ocr')
    return asked


def _plan(form: dict[str, str]) -> dict[str, list[str]]:
    assert set(form) == {'plan'}
    return json.loads(form['plan'])


def test_near_duplicate_field_shapes() -> None:
    assert near_duplicates_field('0.7', False) == {'detect_near_duplicates': 'false'}
    assert json.loads(near_duplicates_field('0.8', True)['stages']) == {'near_duplicates': True}
    assert set(near_duplicates_field('0.8', False)) == {'stages'}


@pytest.mark.parametrize(
    'work',
    [
        Work(),
        Work(ocr=True),
        Work(frame_vector=False, ocr=True),
        Work(crop_vectors=True, face_vectors=True, ocr=True),
    ],
)
def test_analyze_shapes_ask_for_the_same_branches(work: Work) -> None:
    # 0.7's include_embedding asks for the frame vector and the crop vectors together.
    work = replace(work, crop_vectors=work.frame_vector)
    legacy = _legacy_analyze_branches(analyze_params('0.7', work))
    assert set(_plan(analyze_form('0.8', work))['branches']) == legacy


def test_analyze_08_branches_are_allowed_and_ordered() -> None:
    work = Work(ocr=True, crop_vectors=True, face_vectors=True)
    branches = analyze_branches(work)
    assert set(branches) <= ALLOWED['analyze']
    assert branches == ['detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr']


def test_analyze_08_sends_no_legacy_flag() -> None:
    work = Work(ocr=True)
    assert analyze_params('0.8', work) == {}
    assert _plan(analyze_form('0.8', work)) == {
        'branches': ['detect', 'embed_frame', 'faces', 'ocr']
    }
    assert analyze_form('0.7', work) == {}


_GO_DIR = Path(__file__).resolve().parents[2] / 'scripts' / 'bench' / 'ingest_go'
_FLAG_STAGE = {
    'enable_detection': 'detect',
    'enable_clip': 'embed_frame',
    'enable_faces': 'faces',
    'enable_ocr': 'ocr',
}


@pytest.mark.parametrize('name', ['ingest_benchmark.go', 'ingest_benchmark_batch.go'])
def test_go_clients_map_flags_and_stages_to_the_same_config_field(name: str) -> None:
    """Each 0.7 flag and its 0.8 stage read the same Config switch, so both shapes ask for the same work."""
    source = (_GO_DIR / name).read_text()
    flags = dict(
        re.findall(r'WriteField\("(enable_\w+)", fmt\.Sprintf\("%t", config\.(\w+)\)\)', source)
    )
    stages = dict(re.findall(r'"(\w+)":\s+config\.(\w+),', source))
    assert set(flags) == set(_FLAG_STAGE)
    for flag, stage in _FLAG_STAGE.items():
        assert flags[flag] == stages[stage], (flag, stage)
    assert 'WriteField("stages"' in source
