"""The fold's context, built once from a project's active profile (15a Q12).

Every caller of :func:`src.services.record.apply.apply` gets its :class:`FoldContext` here: the
deployment values the fold needs and the reader consensus over the readings stored in
``box_texts``, resolved under the project's ACTIVE region profile and prompt pack. The consensus
is the one the region-text worker applies (:func:`src.domain.text_consensus.resolve_region_text`);
the fold re-runs it, so a changed text rule takes effect at the next fold of an item.

Fail closed: a profile that no longer decodes refuses the fold; with no active profile, readings
are refused, except in a library, which has no region stage and folds the readings of its plate pass
under the built-in plate profile (:data:`~src.config.library_identity_text.LIBRARY_PLATE_PROFILE`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from src.config.ingest_profiles import ingest_primary_name
from src.config.library_identity_text import LIBRARY_PLATE_PROFILE
from src.db.repos import config as repo
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE, MachineText
from src.domain.text_consensus import (
    TEXT_SOURCE_LINE_READER,
    TEXT_SOURCE_VLM,
    TEXT_SOURCE_VOTE,
    VLM_READER,
    VOTE_READER,
    Reader,
    resolve_reader_pair,
    resolve_region_text,
)
from src.domain.wire_ids import to_wire
from src.services.config_store.project_usage import UnreadableRegionProfileError
from src.services.detection.region_text import pair_readers
from src.services.record.apply import FoldContext


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile
    from src.db.repos.fold_load import BoxReading, TextConsensus
    from src.services.detection.region_text_rules import RegionTextRules

OCR_READER = 'ocr'
LINE_READER = TEXT_SOURCE_LINE_READER
REGION_PROFILE_AXIS = 'detection_profile'
PROMPT_PACK_AXIS = 'prompt_pack'


class NoActiveRegionProfileError(ValueError):
    """The project has no active region profile, so no text rule says what its readings mean."""

    def __init__(self, project_id: uuid.UUID) -> None:
        super().__init__(f'project {project_id} has no active region profile; the fold is refused')
        self.project_id = project_id


class UnreadablePromptPackError(ValueError):
    """The project's active prompt pack no longer decodes."""

    def __init__(self, project_id: uuid.UUID, pack: str, reason: str) -> None:
        super().__init__(f'project {project_id} prompt pack {pack!r} cannot be read: {reason}')
        self.project_id = project_id
        self.pack = pack
        self.reason = reason


@dataclass(frozen=True)
class _OcrVerdict:
    """A stored OCR reading in the shape the consensus takes (``OcrReading``)."""

    text: str | None
    raw: str
    confidence: float | None
    char_min: float | None


async def _active_document(
    session: AsyncSession, project_id: uuid.UUID, axis: str
) -> repo.ConfigDoc | None:
    """The document an axis points at, at the revision pinned when it was activated."""
    ref = await repo.get_activation(session, project_id, axis)
    if ref is None or ref.state != 'active' or ref.config_id is None or ref.revision is None:
        return None
    return await repo.get_config_by_id(session, ref.config_id, ref.revision)


async def active_region_profile(
    session: AsyncSession, project_id: uuid.UUID
) -> DetectionProfile | None:
    """The project's active region profile at the revision pinned when it was activated, or
    ``None`` when it has none."""
    from src.services.detection.profile_registry import region_profile_from_dict

    doc = await _active_document(session, project_id, REGION_PROFILE_AXIS)
    if doc is None:
        return None
    try:
        return region_profile_from_dict({**doc.body, 'name': doc.name}, source=doc.name)
    except (ValueError, TypeError) as exc:
        raise UnreadableRegionProfileError(str(project_id), doc.name, str(exc)) from exc


async def _text_rules(
    session: AsyncSession, project_id: uuid.UUID, profile: DetectionProfile
) -> RegionTextRules:
    """The profile's rules with the quoted examples of the project's active prompt pack; a
    project that never activated one uses the deployment's default pack, as the worker does."""
    from src.services.detection.region_text_rules import region_text_rules
    from src.services.labeling.vlm_prompts import PromptPack

    doc = await _active_document(session, project_id, PROMPT_PACK_AXIS)
    if doc is None:
        return region_text_rules(profile)
    try:
        pack = PromptPack.from_dict({**doc.body, 'name': doc.name})
    except (ValueError, TypeError) as exc:
        raise UnreadablePromptPackError(project_id, doc.name, str(exc)) from exc
    return region_text_rules(profile, pack)


def _with_row(text: MachineText, row: BoxReading) -> MachineText:
    """``text`` with what the winning ``box_texts`` row says of itself: its tier, its analyser, the
    reader's own reading of this frame and, for a vote, the frames and the vote's id."""
    return replace(
        text,
        tier=row.tier,
        reader=row.analyser_name,
        reader_version=row.analyser_version,
        conf_char_min=row.conf_char_min,
        frame=row.text_frame,
        frames=row.n_frames,
        frames_agree=row.n_agree,
        vote_id=None if row.vote_id is None else to_wire(row.vote_id),
    )


def build_text_consensus(profile: DetectionProfile, rules: RegionTextRules) -> TextConsensus:
    """The reader consensus of a box from its stored readings, under ``profile``.

    ``None`` is no reading: a text-free profile, or no reader stored anything. A VLM reading keeps
    the stored confidence number (the worker stored the category's number there). A ``pair``
    profile folds its two rows, the line reader's and PP-OCR's, by the pair rule.
    """
    mode = profile.text_reader
    confusables = profile.text_confusables

    if profile.text_recognizer == 'pair':

        def pair_consensus(readings: Sequence[BoxReading]) -> MachineText | None:
            return _pair_consensus(profile, rules, {r.reader: r for r in readings})

        return pair_consensus

    def consensus(readings: Sequence[BoxReading]) -> MachineText | None:
        by_reader = {r.reader: r for r in readings}
        vlm = by_reader.get(VLM_READER)
        ocr = by_reader.get(OCR_READER)
        vote = by_reader.get(VOTE_READER)
        out = resolve_region_text(
            mode,
            vlm_text=vlm.text if vlm else None,
            vlm_confidence=None,
            vlm_engine=vlm.analyser_version if vlm else '',
            ocr=_OcrVerdict(ocr.text, ocr.text_raw or '', ocr.confidence, ocr.conf_char_min)
            if ocr
            else None,
            ocr_reader=Reader(ocr.analyser_name, ocr.analyser_version) if ocr else Reader('', ''),
            normalizer=rules.normalizer,
            confusables=confusables,
            rules=rules,
            vote=_OcrVerdict(vote.text, vote.text_raw or '', vote.confidence, vote.conf_char_min)
            if vote
            else None,
            vote_reader=Reader(vote.analyser_name, vote.analyser_version) if vote else None,
        )
        if not out:
            return None
        source = out.get('text_source')
        confidence = out.get('text_confidence')
        if source == TEXT_SOURCE_VLM and vlm is not None and vlm.confidence is not None:
            confidence = vlm.confidence
        text = MachineText(
            text=out.get('text'),
            source=source,
            choice=out.get('text_choice'),
            disagreement=out.get('text_disagreement'),
            confidence=confidence,
            fold=out.get('text_fold'),
        )
        winner = by_reader.get(source) if source else None
        return text if winner is None else _with_row(text, winner)

    return consensus


def _verdict(row: BoxReading | None) -> _OcrVerdict | None:
    if row is None:
        return None
    return _OcrVerdict(row.text, row.text_raw or '', row.confidence, row.conf_char_min)


def _pair_consensus(
    profile: DetectionProfile, rules: RegionTextRules, by_reader: dict[str, BoxReading]
) -> MachineText | None:
    """The consensus of a ``pair`` profile: the line reader's row and PP-OCR's, folded as the worker
    folds the two reads of one cut (:func:`resolve_reader_pair`). The tier is the pair's (agreement),
    not the stored tier of the winning row; a vote keeps its own."""
    line_reader, ocr_reader = pair_readers(profile)
    line = by_reader.get(LINE_READER)
    ocr = by_reader.get(OCR_READER)
    vote = by_reader.get(VOTE_READER)
    out = resolve_reader_pair(
        line=_verdict(line),
        line_reader=Reader(line.analyser_name, line.analyser_version) if line else line_reader,
        ocr=_verdict(ocr),
        ocr_reader=Reader(ocr.analyser_name, ocr.analyser_version) if ocr else ocr_reader,
        normalizer=rules.normalizer,
        confusables=profile.text_confusables,
        rules=rules,
        vote=_verdict(vote),
        vote_reader=Reader(vote.analyser_name, vote.analyser_version) if vote else None,
    )
    if not out:
        return None
    source = out.get('text_source')
    text = MachineText(
        text=out.get('text'),
        source=source,
        choice=out.get('text_choice'),
        disagreement=out.get('text_disagreement'),
        confidence=out.get('text_confidence'),
        fold=out.get('text_fold'),
    )
    winner = by_reader.get(source) if source else None
    if winner is None:
        return text
    text = _with_row(text, winner)
    return text if source == TEXT_SOURCE_VOTE else replace(text, tier=out['text_tier'])


def _no_profile_consensus(project_id: uuid.UUID) -> TextConsensus:
    """No active profile means no region stage ran, so no box has readings: an item without
    readings folds (``None``); readings without a profile are refused, as before."""

    def consensus(readings: Sequence[BoxReading]) -> MachineText | None:
        if readings:
            raise NoActiveRegionProfileError(project_id)
        return None

    return consensus


async def _is_library(session: AsyncSession, project_id: uuid.UUID) -> bool:
    # identity_text_mode imports this module's callers (apply -> the gate -> the mode), so it is read late
    from src.services.curation.identity_text_mode import project_is_library

    return await project_is_library(session, project_id)


async def fold_context(session: AsyncSession, project_id: uuid.UUID) -> FoldContext:
    """The context ``apply`` folds under for ``project_id``.

    A project with no active region profile gets settings without confusables and a consensus that
    refuses (``NoActiveRegionProfileError``) only if it is handed readings.

    Raises:
        UnreadableRegionProfileError: its active region profile no longer decodes.
        UnreadablePromptPackError: its active prompt pack no longer decodes.
    """
    profile = await active_region_profile(session, project_id)
    if profile is None and await _is_library(session, project_id):
        profile = LIBRARY_PLATE_PROFILE
    if profile is None:
        return FoldContext(
            FoldSettings(
                primary_detector_name=ingest_primary_name(), precedence=DEFAULT_PRECEDENCE
            ),
            _no_profile_consensus(project_id),
        )
    rules = await _text_rules(session, project_id, profile)
    settings = FoldSettings(
        primary_detector_name=ingest_primary_name(),
        precedence=DEFAULT_PRECEDENCE,
        confusables=tuple(sorted(profile.text_confusables.items())),
    )
    return FoldContext(settings, build_text_consensus(profile, rules))
