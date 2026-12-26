"""Fixtures shared by the primary and secondary class-by-name tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _class_registry_fake import class_entry

from src.config import DetectionProfile
from src.services.curation.ingest_detect import WholeImageDetector


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from src.services.classes.registry import RegistryDoc

# model output index -> name; registry id 3 carries the name of model index 2
MODEL_NAMES = ['alpha', 'bravo', 'delta']
GAPPED = (class_entry(0, 'alpha'), class_entry(1, 'bravo'), class_entry(3, 'delta'))
IN_ORDER = (class_entry(0, 'alpha'), class_entry(1, 'bravo'), class_entry(2, 'delta'))


def write_model_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The model's labels file, inside the (patched) model repository."""
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    path = tmp_path / 'labels.txt'
    path.write_text('\n'.join(MODEL_NAMES) + '\n')
    return str(path)


def primary_detector(labels: str, registry: RegistryDoc) -> WholeImageDetector:
    profile = DetectionProfile(
        name='item', detector_model='prim', assigns_class=True, labels_path=labels
    )
    return WholeImageDetector(registry=registry, profile=profile)
