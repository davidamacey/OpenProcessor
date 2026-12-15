"""The trainer image is a target over ``ml-base``: the runtime set (``requirements.txt``) and the ML
set (``requirements-ml.txt``) arrive through the base layers, and ``docker/trainer/requirements.txt``
lists only what neither pins. The job runtime and the database layer (``src.tasks.runtime``,
``src.db``) import packages of the runtime set, so those must stay in it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _pins(rel: str) -> dict[str, str]:
    out = {}
    for line in (ROOT / rel).read_text(encoding='utf-8').splitlines():
        m = re.match(r'^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s;#]+)', line)
        if m:
            out[m.group(1).lower().replace('_', '-')] = m.group(2)
    return out


@pytest.mark.parametrize(
    'package',
    [
        # src/db/pool_metrics.py (via src.db.engine) does `from prometheus_client import Histogram`
        'prometheus-client',
        # src/tasks/runtime/context.py imports tenacity.AsyncRetrying
        'tenacity',
        # src/clients/storage/s3.py (the object store a run reads its export from)
        'boto3',
        'botocore',
        # docker/trainer/job_status.py imports `pynvml`, which nvidia-ml-py provides
        'nvidia-ml-py',
    ],
)
def test_trainer_runtime_imports_come_from_the_runtime_set(package: str) -> None:
    assert package in _pins('requirements/requirements.txt')
    assert package not in _pins('docker/trainer/requirements.txt')


def test_trainer_extras_repeat_no_pin_of_the_base_layers() -> None:
    """Each extra set installs under its parent's freeze and holds only what the parent lacks; a
    repeated pin would be a second copy of the same wheel in a second layer."""
    parent = _pins('requirements/requirements.txt') | _pins('requirements/requirements-ml.txt')
    repeated = sorted(set(_pins('docker/trainer/requirements.txt')) & set(parent))
    assert repeated == [], repeated


def test_trainer_extras_are_what_neither_base_layer_pins() -> None:
    assert set(_pins('docker/trainer/requirements.txt')) == {'albumentations', 'mlflow', 'onnxslim'}
