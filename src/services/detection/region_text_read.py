"""Read the text of one region from a cut of its object's photo.

Shared by the region worker and the text re-read job. Not pure (it loads a cut and calls the OCR
reader), so it is not part of :mod:`src.services.detection.region_text`.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from src.domain.region_boxes import expand_box
from src.domain.region_text import ocr_reading_row, text_tier
from src.domain.text_consensus import (
    TEXT_SOURCE_LINE_READER,
    resolve_reader_pair,
    resolve_region_text,
)
from src.services.detection.cascade_detect.ocr_recognizer import (
    OcrUnavailableError,
    PaddleOcrTextRecognizer,
)
from src.services.detection.region_text import (
    DominantTextConfig,
    DominantTextReading,
    ocr_reader,
    pair_readers,
    read_dominant_text,
)
from src.services.models.model_readiness import installed_models


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from src.config import DetectionProfile
    from src.services.curation.item_cuts import Box, ItemCuts
    from src.services.detection.region_text_rules import RegionTextRules


def text_region_box(profile: DetectionProfile, region_in_crop: Box) -> Box:
    """The box the text reader looks at for a region: the region grown by the profile's margin."""
    margin = max(0.0, profile.text_crop_margin)
    return expand_box(region_in_crop, 1.0 + 2.0 * margin) if margin else region_in_crop


@dataclass(frozen=True)
class PairReading:
    """The two readings of one cut under ``text_recognizer = pair``: the line reader's and PP-OCR's.

    ``line`` is ``None`` when the line reader was not asked (it is not installed) as well as when
    it found no text; a reading with no text is a ``DominantTextReading`` whose ``text`` is ``None``.
    """

    line: DominantTextReading | None
    ocr: DominantTextReading | None


#: What :func:`read_region_text` returns: one dominant reading, the two of a pair, or ``None`` when
#: the cut could not be made.
RegionReading = DominantTextReading | PairReading


async def read_region_text(
    ocr: PaddleOcrTextRecognizer,
    cuts: ItemCuts,
    region_in_crop: Box,
    profile: DetectionProfile,
    *,
    off: Collection[str] = (),
) -> RegionReading | None:
    """OCR the region (a cut of the object's photo) and pick its dominant text.

    ``None`` only when the cut could not be made. A reading with no text is a real "nothing
    legible" answer. An unavailable OCR engine raises
    :class:`~src.services.detection.cascade_detect.ocr_recognizer.OcrUnavailableError`, so a caller
    cannot mistake an outage for "no reading". A caller with several regions loads them with one
    ``cuts.load`` first, so each read here finds its file.

    A ``pair`` profile reads the same cut twice, with the line reader and with PP-OCR, and returns
    a :class:`PairReading`. While the line reader is not installed (the profile status says
    ``reader_missing``) or is turned off (``off``, read once per job) it is not called and PP-OCR
    reads alone.
    """
    box = text_region_box(profile, region_in_crop)
    await cuts.load([box])
    region_jpeg = cuts.jpeg(box)
    if region_jpeg is None:
        return None
    config = DominantTextConfig.from_profile(profile)
    height = profile.text_crop_min_height
    if profile.text_recognizer != 'pair':
        return read_dominant_text(
            await ocr.read_region_lines(region_jpeg, min_height=height), config
        )
    general = await _recognizer_of(ocr, 'ocr').read_region_lines(region_jpeg, min_height=height)
    line = None
    if await line_reader_runs(profile, off):
        lines = await _recognizer_of(ocr, 'line_reader').read_region_lines(
            region_jpeg, min_height=height
        )
        line = read_dominant_text(lines, config)
    return PairReading(line, read_dominant_text(general, config))


async def line_reader_runs(profile: DetectionProfile, off: Collection[str]) -> bool:
    """Whether the line reader of ``profile`` reads now: installed and not turned off."""
    model = profile.text_line_reader_model
    return model not in off and await model_installed(model)


_INSTALLED_TTL_S = 30.0


@dataclass
class _InstalledModels:
    """The models the frame engine had at ``at`` (a monotonic time): a read-only cache of one fact."""

    at: float = float('-inf')
    names: frozenset[str] = frozenset()


_installed = _InstalledModels()


async def model_installed(model: str) -> bool:
    """Whether the frame engine has ``model`` (the line reader of a profile, the plate detector). The repository
    index is read at most once in :data:`_INSTALLED_TTL_S` seconds in a process (it changes only when
    someone installs a model), not once per box. An unreachable frame engine is an outage, never "not installed".
    """
    now = time.monotonic()
    if now - _installed.at > _INSTALLED_TTL_S:
        from src.services.models.model_control import ModelControlService

        try:
            index = await ModelControlService().get_repository_index()
        except (httpx.HTTPError, OSError, TimeoutError, RuntimeError) as exc:
            raise OcrUnavailableError(f'Model repository index: {exc}') from exc
        _installed.at, _installed.names = now, installed_models(index)
    return model in _installed.names


def _recognizer_of(ocr: PaddleOcrTextRecognizer, recognizer: str) -> PaddleOcrTextRecognizer:
    """``ocr`` set to read with ``recognizer`` (``ocr`` or ``line_reader``) whatever its profile says."""
    return PaddleOcrTextRecognizer(
        dataclasses.replace(ocr.profile, text_recognizer=recognizer),
        rec_score_floor=ocr.rec_score_floor,
        det_score_floor=ocr.det_score_floor,
    )


def resolve_text_fields(
    profile: DetectionProfile,
    reading: RegionReading | None,
    *,
    rules: RegionTextRules,
    vlm_text: str | None = None,
    vlm_confidence: str | None = None,
    vlm_model: str | None = None,
) -> dict[str, Any]:
    """The region text fields the profile's text reader chooses for one region (keyed by ``RegionBox``
    attribute name), with the confidence tier of the chosen text: :func:`resolve_region_text` for
    the profile's mode and rules, then the tier from the profile's confident cut.

    ``vlm_model`` is the resolved model of the VLM that produced ``vlm_text`` (``None`` when no VLM
    ran). The region worker and the text re-read job both take their fields from here.

    A ``pair`` profile's fields are :func:`resolve_reader_pair`'s: the tier comes from the two
    readers' agreement, and ``text_confident_char_min`` and the VLM's reading play no part.
    """
    if isinstance(reading, PairReading):
        line_reader, ocr_reader_of = pair_readers(profile)
        return resolve_reader_pair(
            line=reading.line,
            line_reader=line_reader,
            ocr=reading.ocr,
            ocr_reader=ocr_reader_of,
            normalizer=DominantTextConfig.from_profile(profile).normalizer,
            confusables=profile.text_confusables,
            rules=rules,
        )
    fields = resolve_region_text(
        profile.text_reader,
        vlm_text=vlm_text,
        vlm_confidence=vlm_confidence,
        vlm_engine=vlm_model or '',
        ocr=reading,
        ocr_reader=ocr_reader(profile),
        normalizer=DominantTextConfig.from_profile(profile).normalizer,
        confusables=profile.text_confusables,
        rules=rules,
    )
    if fields.get('text'):
        fields['text_tier'] = text_tier(
            fields['text'], fields.get('text_conf_char_min'), profile.text_confident_char_min
        )
    return fields


def companion_ocr_row(
    profile: DetectionProfile, text: str, run_id: uuid.UUID | None
) -> dict[str, Any]:
    """The ``ocr`` row of PP-OCR's own reading beside the line reader's, in a ``pair`` profile: its
    text, the recogniser and its version. Carries no raw text, frame or probability (the
    reading shown is the line reader's), and no tier beyond partial."""
    _, general = pair_readers(profile)
    return ocr_reading_row(
        row_reader='ocr',
        text=text,
        text_raw=None,
        text_frame=None,
        confidence=None,
        conf_char_min=None,
        tier=text_tier(text, None, 0.0),
        reader=general.name,
        reader_version=general.version,
        run_id=run_id,
    )


def reading_rows(
    profile: DetectionProfile, fields: dict[str, Any], run_id: uuid.UUID | None
) -> list[dict[str, Any]]:
    """The ``box_texts`` rows of the readings :func:`resolve_text_fields` resolved (``fields`` holds
    a ``text``): the chosen reading's, under the reader that read it, and for a ``pair`` profile whose
    line reader won also PP-OCR's own reading when it read one. A single-reader profile gives one
    ``ocr`` row."""
    line_won = fields.get('text_source') == TEXT_SOURCE_LINE_READER
    rows = [
        ocr_reading_row(
            row_reader='line_reader' if line_won else 'ocr',
            text=fields['text'],
            text_raw=fields.get('text_raw'),
            text_frame=fields.get('text_frame'),
            confidence=fields.get('text_confidence'),
            conf_char_min=fields.get('text_conf_char_min'),
            tier=fields['text_tier'],
            reader=fields['text_reader'],
            reader_version=fields['text_reader_version'],
            run_id=run_id,
        )
    ]
    if line_won and fields.get('text_ocr'):
        rows.append(companion_ocr_row(profile, fields['text_ocr'], run_id))
    return rows
