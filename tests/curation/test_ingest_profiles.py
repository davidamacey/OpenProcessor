"""Ingest detector configuration: ``OP_INGEST_PRIMARY_*`` /
``OP_INGEST_SECONDARY_*``, separate from the region profile's
``OP_REGION_PROFILE`` / ``OP_REGION_DETECTION_*``.

A real deployment runs a generic item proposer at ingest AND a different
region detector in the cascade at the same time, so the two must never read
the same env vars. The retired shared ``OP_DETECTION_*`` prefix fails loudly.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import structlog.testing
from _class_registry_fake import InMemoryRegistry

from src.clients.curation_opensearch import RegistryClassEntry
from src.config import DetectionProfile
from src.config.ingest_profiles import ingest_primary_profile, ingest_secondary_profile
from src.services.classes.registry import RegistryDoc
from src.services.curation.ingest_detect import WholeImageDetector
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.detection import profile_registry


@pytest.fixture(autouse=True)
def _labels_inside_the_model_repository(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    for key in list(os.environ):
        if key.startswith(('OP_INGEST_', 'OP_DETECTION_', 'OP_REGION_DETECTION_')):
            monkeypatch.delenv(key)
    monkeypatch.delenv('OP_REGION_PROFILE', raising=False)
    profile_registry._reset_registry_for_tests()
    yield monkeypatch
    profile_registry._reset_registry_for_tests()


def test_primary_profile_reads_ingest_primary_namespace(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer')
    clean_env.setenv('OP_INGEST_PRIMARY_INPUT_SIZE', '640')
    profile = ingest_primary_profile()
    assert profile.name == 'item'
    assert profile.detector_model == 'item_proposer'
    assert profile.input_size == 640


def test_secondary_profile_off_unless_model_set(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_INGEST_SECONDARY_INPUT_SIZE', '640')
    assert ingest_secondary_profile() is None


def test_secondary_profile_from_ingest_secondary_namespace(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'ensemble_classifier')
    clean_env.setenv('OP_INGEST_SECONDARY_DETECTOR_VERSION', '3')
    clean_env.setenv('OP_INGEST_SECONDARY_INPUT_SIZE', '1280')
    clean_env.setenv('OP_INGEST_SECONDARY_CONFIDENCE_FLOOR', '0.6')
    clean_env.setenv('OP_INGEST_SECONDARY_NAME', 'v2')
    profile = ingest_secondary_profile()
    assert profile is not None
    assert profile.detector_model == 'ensemble_classifier'
    assert profile.detector_version == '3'
    assert profile.input_size == 1280
    assert profile.confidence_floor == 0.6
    assert profile.name == 'v2'


def test_ingest_and_region_profiles_are_independent(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer')
    clean_env.setenv('OP_REGION_DETECTION_DETECTOR_MODEL', 'region_detector_test')
    region = profile_registry.get_active_region_profile()
    assert region is not None
    assert region.detector_model != 'item_proposer'
    assert ingest_primary_profile().detector_model == 'item_proposer'


def test_retired_detection_prefix_fails_loudly(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_DETECTION_DETECTOR_MODEL', 'item_proposer')
    with pytest.raises(ValueError, match='OP_INGEST_PRIMARY_'):
        ingest_primary_profile()
    with pytest.raises(ValueError, match='OP_REGION_DETECTION_'):
        profile_registry.region_profile_from_env()


class _NoSettingsDoc:
    """An OpenSearch client whose project has no settings document yet."""

    async def get(self, **_: Any) -> Any:
        raise RuntimeError('404 not_found')


@pytest.mark.asyncio
async def test_ingest_service_receives_the_secondary_profile(
    clean_env: pytest.MonkeyPatch,
) -> None:
    import src.app.resources as resources_module
    import src.main as main_module

    clean_env.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer')
    clean_env.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'ensemble_classifier')
    clean_env.setattr(resources_module, 'get_async_triton_pool', object)
    clean_env.setattr(resources_module, 'get_frame_engine_pool', object)
    clean_env.setattr(main_module.app.state, 'pe_encoder', object(), raising=False)

    service = await get_ingest_service(_NoSettingsDoc(), InMemoryRegistry())
    assert service.profile.detector_model == 'item_proposer'
    assert service.secondary_profile is not None
    assert service.secondary_profile.detector_model == 'ensemble_classifier'
    assert service.detector.secondary_profile is service.secondary_profile


@pytest.mark.asyncio
async def test_ingest_service_503s_on_retired_prefix(clean_env: pytest.MonkeyPatch) -> None:
    import src.main as main_module
    from src.core.exceptions import RequestRejectedError

    clean_env.setenv('OP_DETECTION_DETECTOR_MODEL', 'item_proposer')
    clean_env.setattr(main_module.app.state, 'pe_encoder', object(), raising=False)
    with pytest.raises(RequestRejectedError) as info:
        await get_ingest_service(object(), object())
    assert info.value.status_code == 503
    assert 'OP_INGEST_PRIMARY_' in str(info.value.detail)


class _Registry:
    def get(self, _class_id: int) -> Any:
        return None


def _decode(profile: DetectionProfile, classes: list[int]) -> list[Any]:
    detector = WholeImageDetector(
        triton_pool=None, registry=cast('Any', _Registry()), profile=profile
    )
    n = len(classes)
    return detector.decode_primary_row(
        np.array([[64.0, 64.0, 320.0, 320.0]] * n, dtype=np.float32),
        np.array([0.9] * n, dtype=np.float32),
        np.array(classes, dtype=np.float32),
        1.0,
        (0.0, 0.0),
    )


def test_primary_decodes_every_class_the_model_emits() -> None:
    items = _decode(DetectionProfile(name='item'), [0, 2, 7, 15])
    assert len(items) == 4


def test_retired_class_ids_env_is_ignored_and_warned(
    clean_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clean_env.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer')
    clean_env.setenv('OP_INGEST_PRIMARY_CLASS_IDS', '2,3')
    with structlog.testing.capture_logs() as logs:
        profile = ingest_primary_profile()
    assert not hasattr(profile, 'class_ids')
    assert any(entry['event'] == 'retired_env_ignored' for entry in logs)
    assert len(_decode(profile, [0, 2, 7, 15])) == 4


# =============================================================================
# assigns_class: a generic proposer never labels from its own class ids
# =============================================================================


class _DomainRegistry:
    """A domain taxonomy whose ids collide with the proposer's ids."""

    class _Entry:
        def __init__(self, name: str) -> None:
            self.class_name = name

    def get(self, class_id: int) -> Any:
        return self._Entry(f'domain_class_{class_id}')


def _named_registry(*classes: tuple[str, int]) -> RegistryDoc:
    """A registry document snapshot holding the classes ``(name, id)``."""
    return RegistryDoc(classes=[RegistryClassEntry(class_id=i, class_name=n) for n, i in classes])


def test_default_primary_does_not_assign_class(tmp_path: Any) -> None:
    labels = tmp_path / 'labels.txt'
    labels.write_text('person\nbicycle\ncar\n')
    profile = DetectionProfile(name='item', labels_path=str(labels))
    detector = WholeImageDetector(
        triton_pool=None, registry=cast('Any', _DomainRegistry()), profile=profile
    )
    items = detector.decode_primary_row(
        np.array([[64.0, 64.0, 320.0, 320.0]] * 2, dtype=np.float32),
        np.array([0.99, 0.2], dtype=np.float32),
        np.array([2, 7], dtype=np.float32),
        1.0,
        (0.0, 0.0),
    )
    assert [i.class_id for i in items] == [None, None]
    assert [i.class_name for i in items] == [None, None]
    assert [i.class_source for i in items] == ['item_proposal', 'item_proposal']
    # The proposer's own label, not the registry entry sharing its id;
    # an id past the labels file falls back to the bare id.
    assert [i.proposal_name for i in items] == ['car', '7']


def test_assigning_primary_labels_with_the_registry_class_of_the_same_name(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    labels = tmp_path / 'labels.txt'
    labels.write_text('person\nbicycle\ncar\n')
    profile = DetectionProfile(name='item', assigns_class=True, labels_path=str(labels))
    detector = WholeImageDetector(
        triton_pool=None, registry=_named_registry(('car', 7)), profile=profile
    )
    items = detector.decode_primary_row(
        np.array([[64.0, 64.0, 320.0, 320.0]], dtype=np.float32),
        np.array([0.99], dtype=np.float32),
        np.array([2], dtype=np.float32),
        1.0,
        (0.0, 0.0),
    )
    # model index 2 is "car"; the registry's "car" has id 7
    assert items[0].class_id == 7
    assert items[0].class_name == 'car'
    assert items[0].class_source == 'item_model'


def test_assigns_class_and_labels_path_from_env(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv('OP_INGEST_PRIMARY_ASSIGNS_CLASS', 'true')
    clean_env.setenv('OP_INGEST_PRIMARY_LABELS_PATH', '/models/proposer/labels.txt')
    profile = ingest_primary_profile()
    assert profile.assigns_class is True
    assert profile.labels_path == '/models/proposer/labels.txt'
    clean_env.delenv('OP_INGEST_PRIMARY_ASSIGNS_CLASS')
    assert ingest_primary_profile().assigns_class is False


# =============================================================================
# class_source vocabulary derives from the configured profile names
# =============================================================================


def test_class_sources_follow_profile_names(clean_env: pytest.MonkeyPatch) -> None:
    from src.domain import ingest_class_sources as cs

    clean_env.setenv('OP_INGEST_PRIMARY_NAME', 'proposer')
    assert cs.unlabeled_proposal_class_sources() == {
        'proposer_proposal',
        'proposer_low_conf',
        'secondary_proposal',
        'secondary_low_conf',
        'open_vocab_proposal',
    }
    # The primary's ``_model`` source is reserved for classes it assigns, by id
    # (assigns_class) or by name (the project's ingest policy).
    assert cs.classifier_class_sources() == {'proposer_model', 'secondary_model'}
    assert cs.confident_class_sources() == (
        'assist_propagated',
        'external_label',
        'human',
        'proposer_model',
        'secondary_model',
        'vlm',
    )

    clean_env.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'clf')
    clean_env.setenv('OP_INGEST_SECONDARY_NAME', 'clf')
    assert cs.classifier_class_sources() == {'clf_model', 'proposer_model'}
    clean_env.setenv('OP_INGEST_PRIMARY_ASSIGNS_CLASS', '1')
    assert cs.classifier_class_sources() == {'clf_model', 'proposer_model'}
    assert cs.confident_class_sources() == (
        'assist_propagated',
        'clf_model',
        'external_label',
        'human',
        'proposer_model',
        'vlm',
    )


# A unit test named test_worker_cohort_gate_uses_configured_names
# lived here, covering the deleted combined module's cohort-gate helper.
# That "cohort gate" concept doesn't exist in the live streaming
# pipeline: the runner's combined stage always takes the combined-call
# path for every candidate; the write-guard in
# tests/curation/test_write_guards.py decides only whether that call
# also fills the class fields, not whether the call happens at all. So
# the test was removed rather than ported. The env-name resolution it
# exercised is still covered by the classifier/confident class-sources
# assertions above.


def test_confident_sources_resolved_from_env_at_import(clean_env: pytest.MonkeyPatch) -> None:
    import subprocess  # nosec B404 - this repo's interpreter on a fixed snippet
    import sys
    from pathlib import Path

    snippet = (
        'from src.services.curation.clustering import residual_fetch as e\n'
        'print(",".join(e.CONFIDENT_CLASS_SOURCES))\n'
    )
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith('OP_INGEST_')},
        'OP_INGEST_SECONDARY_DETECTOR_MODEL': 'clf',
        'OP_INGEST_SECONDARY_NAME': 'clf',
    }
    out = subprocess.run(  # nosec B603
        [sys.executable, '-c', snippet],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == (
        'assist_propagated,clf_model,external_label,human,item_model,vlm'
    )
