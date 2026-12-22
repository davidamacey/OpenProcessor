"""One default detector, named the same everywhere: ``/detect``, video, the engine's compose start list and the
installer's primary ingest detector."""

from __future__ import annotations

import re

import pytest
from compose._helpers import REPO_ROOT, default_model_preload

from src.config.settings import DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL, TritonModelConfig
from src.config.video_engine import DEFAULT_OBJECT_MODEL
from src.domain import model_sets
from src.routers import detect


DEFAULT = 'yolo26_small_trt'


def test_detect_and_video_default_to_one_detector() -> None:
    assert DEFAULT_DETECTOR_MODEL == DEFAULT
    assert detect.DEFAULT_MODEL == TritonModelConfig.YOLO_MODEL == DEFAULT
    assert DEFAULT_OBJECT_MODEL == DEFAULT


def test_the_compose_start_list_names_the_default_detector_and_no_other() -> None:
    listed = default_model_preload()
    detectors = [
        name
        for name in listed
        if (entry := model_sets.entry_of(name, encoder='pe')).model_set == 'detectors'
        or 'detect' in entry.stages
    ]
    assert detectors == [TritonModelConfig.YOLO_MODEL]


def test_the_two_detectors_answer_the_same_class_names_in_the_same_order() -> None:
    """A caller that reads a class by name sees no difference; one that reads it by index sees none either."""
    new, old = (
        (REPO_ROOT / 'models' / name / 'labels.txt').read_text(encoding='utf-8').splitlines()
        for name in (DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL)
    )
    assert new == old
    assert len(new) == 80


@pytest.mark.parametrize('model', [DEFAULT_DETECTOR_MODEL, PREVIOUS_DETECTOR_MODEL])
def test_a_detector_runs_one_instance(model: str) -> None:
    """One instance per card: a second one doubles the detector's memory on the smallest card."""
    config = (REPO_ROOT / 'models' / model / 'config.pbtxt').read_text(encoding='utf-8')
    assert re.findall(r'^\s*count:\s*(\d+)', config, re.MULTILINE) == ['1']


def test_the_installer_writes_the_default_detector() -> None:
    script = (REPO_ROOT / 'setup-openprocessor.sh').read_text(encoding='utf-8')
    assert f'env_set_default OP_INGEST_PRIMARY_DETECTOR_MODEL {DEFAULT}' in script
