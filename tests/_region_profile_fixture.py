"""Shared, domain-neutral :class:`DetectionProfile` fixtures for tests.

``NEUTRAL_REGION_PROFILE`` mirrors a fully-populated profile's numeric
shape (the same aspect bands / OCR thresholds a real deployment would
tune) with no domain-specific naming, for tests that need *a* realistic
profile but are not testing the ``license_plate`` example specifically.

``EXAMPLE_LICENSE_PLATE_PROFILE`` loads the actual worked example the
app ships in ``examples/region_profiles/license_plate.json`` -- only
tests that exercise that example file itself should use it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from src.config import DetectionProfile
from src.services.detection.profile_registry import region_profile_from_file


_REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_LICENSE_PLATE_PROFILE_PATH = str(
    _REPO_ROOT / 'examples' / 'region_profiles' / 'license_plate.json'
)
EXAMPLE_LICENSE_PLATE_PROFILE: DetectionProfile = region_profile_from_file(
    EXAMPLE_LICENSE_PLATE_PROFILE_PATH
)
# The example profile runs segmenter-only (empty detector_model); tests that
# drive the detector leg on it configure this model on top, as a deployment
# with its own detector would (the ``reference_region_profile`` fixture does).
REFERENCE_REGION_DETECTOR_MODEL = 'license_plate_detector'
# The example profile in the shape the cascade tests were written for (see the ``reference_region_profile``
# fixture in ``tests/conftest.py``).
REFERENCE_REGION_PROFILE: DetectionProfile = replace(
    EXAMPLE_LICENSE_PLATE_PROFILE,
    parent_classes=frozenset(),
    detector_model=REFERENCE_REGION_DETECTOR_MODEL,
    text_reader='both',
    text_recognizer='ocr',
    text_line_reader_model='',
    text_line_reader_version='',
)


def _bound_slug() -> str | None:
    from src.config.project_context import try_current_project

    bound = try_current_project()
    return None if bound is None else bound.record.slug


def register_profile(profile: DetectionProfile, *, default: bool = False) -> None:
    """Store ``profile`` as a region profile document of the bound project, as a person's save is; ``default``
    activates it too (the project's active profile).

    Both stores a test reads are written: the in-memory config repository (what a route's refresh loads) and the
    process's config-store snapshot (what ``get_active_region_profile`` reads with no refresh in between).
    Nothing reaches the database: a ``db`` test has no in-memory repository, so only the snapshot is written
    and the test seeds its own database rows. A test that stores profiles resets them with
    ``reset_registered_profiles``."""
    from config_store.memory_config import installed as memory_config

    from src.services.config_store import get_config_store
    from src.services.config_store.profiles import profile_body
    from src.services.config_store.snapshot import StoredConfig

    body = profile_body(profile)
    slug = _bound_slug()
    revision = 1
    memory = memory_config()
    if slug is not None and memory is not None:
        revision = memory.seed(
            slug,
            'region_profile',
            profile.name,
            body,
            activate_axis='detection_profile' if default else None,
        )
    store = get_config_store()
    current = store.current
    stored = StoredConfig('region_profile', profile.name, revision, body)
    store.current = replace(
        current,
        profiles={**current.profiles, profile.name: stored},
        active_profile=(profile.name, revision) if default else current.active_profile,
        active_profile_body=stored if default else current.active_profile_body,
    )


def reset_registered_profiles() -> None:
    """No stored region profile and no activation in the bound project (repository and snapshot); a ``db`` test
    has no in-memory repository and its database is reset per test."""
    from config_store.memory_config import installed as memory_config

    from src.services.config_store import get_config_store

    slug = _bound_slug()
    memory = memory_config()
    if slug is not None and memory is not None:
        pid = memory.project_id(slug)
        memory.docs = {
            i: d
            for i, d in memory.docs.items()
            if not (d.project_id == pid and d.kind == 'region_profile')
        }
        memory.active.pop((pid, 'detection_profile'), None)
        memory._bump(pid)
    store = get_config_store()
    store.current = replace(
        store.current, profiles={}, active_profile=None, active_profile_body=None
    )


def register_example_profile(path: str = EXAMPLE_LICENSE_PLATE_PROFILE_PATH, **fields: Any) -> None:
    """Make the profile file at ``path`` (with ``fields`` replaced) the project's only, active profile."""
    reset_registered_profiles()
    register_profile(replace(region_profile_from_file(path), **fields), default=True)


NEUTRAL_REGION_PROFILE = DetectionProfile(
    name='region',
    detector_model='region_detector_test',
    detector_version='1',
    input_size=640,
    confidence_floor=0.4,
    batch_limit=16,
    letterbox_fill=(114, 114, 114),
    text_hint_aspect_min=1.5,
    text_hint_aspect_max=7.0,
    text_hint_rec_floor=0.70,
    text_hint_len_min=4,
    text_hint_len_max=10,
    segmenter_name='segmenter_test',
    segmenter_version='1',
    human_detector_name='human',
    human_detector_version='1',
    ocr_rec_model='paddleocr_rec_trt_uint8',
    ocr_rec_version='1',
    text_reader='both',
    text_crop_margin=0.0,
    text_crop_min_height=56,
    text_min_height_ratio=0.6,
    text_border_margin=0.08,
    text_uppercase=True,
    text_charset='[A-Z0-9]',
    text_join='',
    text_len_min=2,
    text_len_max=10,
    # Not domain-secret: issuer names printed on a real license plate are
    # public geographic data, kept here so tests exercising the
    # stopword-removal mechanism (not the example profile) still have
    # realistic content to remove.
    text_stopwords=frozenset({'NEW YORK', 'TEXAS', 'CALIFORNIA'}),
    text_min_confidence=0.6,
    text_reject_sequences=True,
    segmenter_text_prompt='test region, test marker',
    secondary_shape_groups=frozenset(),
    region_class_name='region',
    display_name='Regions',
)
