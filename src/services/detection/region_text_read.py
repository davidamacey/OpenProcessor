"""Read the text of one region from a cut of its object's photo.

Shared by the region worker and the text re-read job. Not pure (it loads a cut and calls the OCR
reader), so it is not part of :mod:`src.services.detection.region_text`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.region_boxes import expand_box
from src.services.detection.region_text import DominantTextConfig, read_dominant_text


if TYPE_CHECKING:
    from src.config import DetectionProfile
    from src.services.curation.item_cuts import Box, ItemCuts
    from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
    from src.services.detection.region_text import DominantTextReading


def text_region_box(profile: DetectionProfile, region_in_crop: Box) -> Box:
    """The box the text reader looks at for a region: the region grown by the profile's margin."""
    margin = max(0.0, profile.text_crop_margin)
    return expand_box(region_in_crop, 1.0 + 2.0 * margin) if margin else region_in_crop


async def read_region_text(
    ocr: PaddleOcrTextRecognizer,
    cuts: ItemCuts,
    region_in_crop: Box,
    profile: DetectionProfile,
) -> DominantTextReading | None:
    """OCR the region (a cut of the object's photo) and pick its dominant text.

    ``None`` only when the cut could not be made. A reading with no text is a real "nothing
    legible" answer. An unavailable OCR engine raises
    :class:`~src.services.detection.cascade_detect.ocr_recognizer.OcrUnavailableError`, so a caller
    cannot mistake an outage for "no reading". A caller with several regions loads them with one
    ``cuts.load`` first, so each read here finds its file.
    """
    box = text_region_box(profile, region_in_crop)
    await cuts.load([box])
    region_jpeg = cuts.jpeg(box)
    if region_jpeg is None:
        return None
    lines = await ocr.read_region_lines(region_jpeg, min_height=profile.text_crop_min_height)
    return read_dominant_text(lines, DominantTextConfig.from_profile(profile))
