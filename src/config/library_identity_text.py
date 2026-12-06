"""What the library's plate pass reads and with which numbers (``library_identity_text``).

A library has no region stage and no stored region profile: it reads the plates of the vehicles of its photos
with this built-in profile (the detector's own serving numbers, ``models/identity_text_detector/config.pbtxt``,
and the text rules of a plate). The floors are the fitted values of research run R-DET
(``docs/research/identity_text_detector_eval.md``): the confidence floor fitted once on the validation cuts,
the plate height the readers read at their bars, and the vehicle width a plate of that height needs (a plate is
about 6% of a car's width). A new fit is a new value here, which is a new analyser, so the work is done again.
"""

from __future__ import annotations

from typing import Final

from src.config.detection_profile import DetectionProfile


IDENTITY_TEXT_DETECTOR: Final = 'identity_text_detector'
LINE_READER: Final = 'identity_text_reader'

IDENTITY_TEXT_READ_MIN_PX: Final = 32
"""A plate box at least this high, in native pixels, is read; a smaller one stays a box with no reading."""
IDENTITY_TEXT_VEHICLE_MIN_PX: Final = 534
"""A vehicle whose long side, in native pixels, is at least this is searched for plates: ``ceil(32 / 0.06)``."""
IDENTITY_TEXT_DETECTOR_FLOOR: Final = 0.5022

VEHICLE_CLASSES: Final = ('car', 'truck', 'bus', 'motorcycle')
"""The names the primary detector stores for a vehicle (the COCO names), compared in lower case."""
VEHICLES_PER_PHOTO: Final = 16
"""Largest first; a photo of a car park is not searched car by car without end."""
BOXES_PER_VEHICLE: Final = 2
"""By score; a vehicle has a front and a back plate."""
BOXES_READ_PER_PHOTO: Final = 16

LIBRARY_PLATE_PROFILE: Final = DetectionProfile(
    name='library_plates',
    detector_model=IDENTITY_TEXT_DETECTOR,
    detector_version='1',
    input_size=640,
    confidence_floor=IDENTITY_TEXT_DETECTOR_FLOOR,
    batch_limit=8,
    letterbox_fill=(114, 114, 114),
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model=LINE_READER,
    text_line_reader_version='1',
    text_crop_margin=0.0,
    text_crop_min_height=56,
    text_uppercase=True,
    text_charset='[A-Z0-9]',
    text_join='',
    text_len_min=2,
    text_len_max=10,
    text_min_confidence=0.6,
    text_reject_sequences=True,
    text_placeholders=frozenset({'NO PLATE', 'NOPLATE'}),
    identity_text=True,
    display_name='Plates',
    display_name_singular='Plate',
)
"""``ocr_rec_model`` keeps the profile's default (the PP-OCR recogniser the engine runs); ``pair`` reads each cut
with both readers and degrades to PP-OCR alone while the line reader is not installed."""
