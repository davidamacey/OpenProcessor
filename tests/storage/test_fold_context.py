"""``fold_context``: the fold's settings and reader consensus come from the project's active profile.

No database: the two repository reads (an axis's activation and the pinned document) are replaced
by fakes. The consensus must give what the region-text worker gives for the same readings.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import DetectionProfile
from src.config.ingest_profiles import ingest_primary_name
from src.db.repos import config as repo
from src.db.repos.fold_load import BoxReading
from src.domain.results import DEFAULT_PRECEDENCE
from src.domain.text_consensus import resolve_region_text
from src.services.config_store.project_usage import UnreadableRegionProfileError
from src.services.detection.region_text import DominantTextConfig, DominantTextReading, ocr_reader
from src.services.detection.region_text_rules import region_text_rules
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK
from src.services.record.context import (
    NoActiveRegionProfileError,
    UnreadablePromptPackError,
    build_text_consensus,
    fold_context,
)


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000a1')
PROFILE_BODY: dict[str, Any] = {
    'text_reader': 'vlm',
    'text_uppercase': True,
    'text_charset': '[A-Z0-9]',
    'text_len_min': 3,
    'text_confusables': {'O': '0'},
}


def _reading(reader: str, text: str | None, raw: str | None, confidence: float) -> BoxReading:
    name, version = ('rec_model', '7') if reader == 'ocr' else ('vlm_model', '3')
    return BoxReading(reader, name, version, text, raw, text, None, confidence, None, None, None)


def _profile(mode: str) -> DetectionProfile:
    return DetectionProfile(
        name='t',
        text_reader=mode,
        text_uppercase=True,
        text_charset='[A-Z0-9]',
        text_len_min=3,
        text_confusables={'O': '0'},
    )


def _worker(profile: DetectionProfile, vlm: str | None, ocr: str | None) -> dict[str, Any]:
    """What the region-text worker stores for these readings (its call, copied from the stage)."""
    rules = region_text_rules(profile)
    reading = DominantTextReading(ocr, ocr, 0.8, 0.8, (), 'ok') if ocr is not None else None
    return resolve_region_text(
        profile.text_reader,
        vlm_text=vlm,
        vlm_confidence='high' if vlm else None,
        vlm_engine='vlm_model',
        ocr=reading,
        ocr_reader=ocr_reader(profile),
        normalizer=DominantTextConfig.from_profile(profile).normalizer,
        confusables=profile.text_confusables,
        rules=rules,
    )


READINGS = [
    ('AB1', 'AB1'),  # the readers agree
    ('AB1', 'AB2'),  # they disagree
    ('NOT_READABLE', 'AB2'),  # the VLM's reading is no reading
    ('AB1', None),  # the VLM alone
    (None, 'AB2'),  # the OCR reader alone
    ('N/A', '??'),  # nothing valid
    ('ab0', 'AB0'),  # normalisation and the confusable fold
]


@pytest.mark.parametrize('mode', ['vlm', 'ocr', 'vlm_then_ocr', 'both', 'none'])
@pytest.mark.parametrize(('vlm', 'ocr'), READINGS)
def test_the_consensus_is_the_workers(mode: str, vlm: str | None, ocr: str | None) -> None:
    profile = _profile(mode)
    stored = [
        *([_reading('vlm', vlm, vlm, 0.92)] if vlm else []),
        *([_reading('ocr', ocr, ocr, 0.8)] if ocr else []),
    ]
    got = build_text_consensus(profile, region_text_rules(profile))(stored)
    want = _worker(profile, vlm, ocr)
    if not want:
        assert got is None
        return
    assert got is not None
    assert (got.text, got.source, got.choice, got.disagreement, got.confidence, got.fold) == (
        want.get('text'),
        want.get('text_source'),
        want.get('text_choice'),
        want.get('text_disagreement'),
        want.get('text_confidence'),
        want.get('text_fold'),
    )


def test_no_stored_reading_is_no_consensus() -> None:
    profile = _profile('both')
    assert build_text_consensus(profile, region_text_rules(profile))([]) is None


def test_the_stored_vlm_confidence_is_kept() -> None:
    profile = _profile('vlm')
    got = build_text_consensus(profile, region_text_rules(profile))(
        [_reading('vlm', 'AB1', 'AB1', 0.55)]
    )
    assert got is not None
    assert got.confidence == 0.55


class _Axes:
    """Fakes of the two reads: ``axes`` maps an axis to the body of its active document."""

    def __init__(self, axes: dict[str, dict[str, Any] | None]) -> None:
        self.axes = axes

    async def get_activation(self, _session: object, project_id: uuid.UUID, axis: str) -> Any:
        assert project_id == PROJECT
        if self.axes.get(axis) is None:
            return None
        return SimpleNamespace(state='active', config_id=axis, revision=2)

    async def get_config_by_id(self, _session: object, config_id: str, revision: int) -> Any:
        assert revision == 2
        return SimpleNamespace(name=f'{config_id}-doc', body=self.axes[config_id])


def _use(monkeypatch: pytest.MonkeyPatch, axes: dict[str, dict[str, Any] | None]) -> None:
    fake = _Axes(axes)
    monkeypatch.setattr(repo, 'get_activation', fake.get_activation)
    monkeypatch.setattr(repo, 'get_config_by_id', fake.get_config_by_id)


@pytest.mark.asyncio
async def test_settings_come_from_the_profile_and_the_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(
        monkeypatch,
        {'detection_profile': {**PROFILE_BODY, 'text_confusables': {'O': '0', 'I': '1'}}},
    )
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    assert ctx.settings.primary_detector_name == ingest_primary_name()
    assert ctx.settings.precedence == DEFAULT_PRECEDENCE
    assert ctx.settings.confusables == (('I', '1'), ('O', '0'))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['vlm', 'ocr'])
async def test_the_consensus_follows_the_profile_text_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _use(monkeypatch, {'detection_profile': {**PROFILE_BODY, 'text_reader': mode}})
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    got = ctx.text_consensus(
        [_reading('vlm', 'AB1', 'AB1', 0.9), _reading('ocr', 'AB2', 'AB2', 0.8)]
    )
    assert got is not None
    assert got.text == ('AB1' if mode == 'vlm' else 'AB2')
    assert got.choice == ('vlm_preferred' if mode == 'vlm' else 'ocr_mode')


@pytest.mark.asyncio
async def test_a_text_free_profile_has_no_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, {'detection_profile': {**PROFILE_BODY, 'text_reader': 'none'}})
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    assert ctx.text_consensus([_reading('vlm', 'AB1', 'AB1', 0.9)]) is None


@pytest.mark.asyncio
async def test_the_active_prompt_packs_examples_are_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = {**GENERIC_ITEM_PACK.to_dict(), 'class_system': 'Say {"text": "ZZ9"} when unsure.'}
    _use(monkeypatch, {'detection_profile': PROFILE_BODY, 'prompt_pack': pack})
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    got = ctx.text_consensus(
        [_reading('vlm', 'ZZ9', 'ZZ9', 0.9), _reading('ocr', 'AB2', 'AB2', 0.8)]
    )
    assert got is not None
    assert (got.text, got.choice) == ('AB2', 'vlm_invalid')


@pytest.mark.asyncio
async def test_no_active_profile_folds_items_without_readings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, {'detection_profile': None})
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    assert ctx.settings.confusables == ()
    assert ctx.text_consensus([]) is None


@pytest.mark.asyncio
async def test_no_active_profile_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, {'detection_profile': None})
    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]
    with pytest.raises(NoActiveRegionProfileError, match=str(PROJECT)):
        ctx.text_consensus([_reading('vlm', 'AB1', 'AB1', 0.9)])


@pytest.mark.asyncio
async def test_an_unreadable_profile_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, {'detection_profile': {'a_retired_field': 1}})
    with pytest.raises(UnreadableRegionProfileError, match='cannot be read'):
        await fold_context(object(), PROJECT)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_an_unreadable_prompt_pack_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, {'detection_profile': PROFILE_BODY, 'prompt_pack': {'name': 'broken'}})
    with pytest.raises(UnreadablePromptPackError, match='cannot be read'):
        await fold_context(object(), PROJECT)  # type: ignore[arg-type]
