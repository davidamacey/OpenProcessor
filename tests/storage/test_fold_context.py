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
from src.services.record import context as record_context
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


@pytest.fixture(autouse=True)
def _workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The project is a workspace unless a test says it is a library."""

    async def workspace(*_a: object) -> bool:
        return False

    monkeypatch.setattr(record_context, '_is_library', workspace)


@pytest.mark.asyncio
async def test_a_library_with_no_active_profile_folds_readings_under_the_plate_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def library(*_a: object) -> bool:
        return True

    monkeypatch.setattr(record_context, '_is_library', library)
    _use(monkeypatch, {'detection_profile': None})

    ctx = await fold_context(object(), PROJECT)  # type: ignore[arg-type]

    line, general = _row('line_reader', 'AB123'), _row('ocr', 'ab-123')
    got = ctx.text_consensus([line, general])
    assert got is not None
    assert (got.text, got.tier) == ('AB123', 'confident')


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


# ------------------------------------------------------------- two readers on one cut


def _pair_profile() -> DetectionProfile:
    return DetectionProfile(
        name='t',
        text_reader='ocr',
        text_recognizer='pair',
        text_line_reader_model='line_model',
        text_line_reader_version='2',
        text_uppercase=True,
        text_charset='[A-Z0-9]',
        text_len_min=3,
        text_confusables={'O': '0'},
        text_confident_char_min=0.0,
    )


def _row(reader: str, text: str | None, *, tier: str = 'partial') -> BoxReading:
    name, version = ('line_model', '2') if reader == 'line_reader' else ('rec_model', '7')
    return BoxReading(
        reader, name, version, text, text, text, None, 0.9, 0.8, None, None, tier=tier
    )


def _pair_consensus(*rows: BoxReading) -> Any:
    profile = _pair_profile()
    return build_text_consensus(profile, region_text_rules(profile))(list(rows))


def test_two_agreeing_rows_fold_to_one_confident_text_of_the_line_reader() -> None:
    got = _pair_consensus(_row('line_reader', 'AB123'), _row('ocr', 'ab-123'))

    assert got is not None
    assert (got.text, got.source, got.choice, got.disagreement) == (
        'AB123',
        'line_reader',
        'readers_agree',
        False,
    )
    assert got.tier == 'confident'
    assert (got.reader, got.reader_version) == ('line_model', '2')


def test_two_differing_rows_fold_to_the_line_readers_text_flagged_partial() -> None:
    got = _pair_consensus(_row('line_reader', 'AB123', tier='confident'), _row('ocr', 'AB128'))

    assert got is not None
    assert (got.text, got.choice, got.disagreement, got.tier) == (
        'AB123',
        'readers_disagree',
        True,
        'partial',
    )


def test_one_row_alone_is_partial_whichever_reader_it_is() -> None:
    only_ocr = _pair_consensus(_row('ocr', 'AB123', tier='confident'))
    only_line = _pair_consensus(_row('line_reader', 'AB123', tier='confident'))

    assert only_ocr is not None
    assert (only_ocr.source, only_ocr.choice, only_ocr.tier) == ('ocr', 'ocr_only', 'partial')
    assert only_line is not None
    assert (only_line.source, only_line.choice, only_line.tier) == (
        'line_reader',
        'line_reader_only',
        'partial',
    )


def test_a_row_that_is_not_text_leaves_the_other_alone_and_no_row_is_no_text() -> None:
    got = _pair_consensus(_row('line_reader', 'AB'), _row('ocr', 'AB123'))
    assert got is not None
    assert (got.text, got.choice) == ('AB123', 'ocr_only')
    assert _pair_consensus() is None


def test_a_vote_row_keeps_its_own_tier_above_the_pair() -> None:
    got = _pair_consensus(
        _row('line_reader', 'AB123'),
        _row('ocr', 'AB123'),
        BoxReading(
            'vote',
            'vote_m',
            '1',
            'AB124',
            'AB124',
            'AB124',
            None,
            0.9,
            0.8,
            None,
            None,
            tier='partial',
        ),
    )
    assert got is not None
    assert (got.text, got.source, got.choice, got.tier) == ('AB124', 'vote', 'vote', 'partial')


def test_the_single_reader_profiles_ignore_a_line_reader_row() -> None:
    profile = _profile('ocr')
    got = build_text_consensus(profile, region_text_rules(profile))(
        [_row('line_reader', 'AB123'), _row('ocr', 'AB999')]
    )
    assert got is not None
    assert (got.text, got.source) == ('AB999', 'ocr')
