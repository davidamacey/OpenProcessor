"""What the library's plate pass reads and with which numbers (``library_plate_text``).

A library has no region stage and no stored region profile: it reads the plates of the vehicles of its photos
with this built-in profile (the detector's own serving numbers, ``models/plate_detector/config.pbtxt``,
and the text rules of a plate). The floors are the fitted values of research run R-DET
(``docs/research/plate_detector_eval.md``): the confidence floor fitted once on the validation cuts,
the plate height the readers read at their bars, and the vehicle width a plate of that height needs (a plate is
about 6% of a car's width). A new fit is a new value here, which is a new analyser, so the work is done again.
"""

from __future__ import annotations

from typing import Final

from src.config.detection_profile import DetectionProfile
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL


PLATE_READ_MIN_PX: Final = 32
"""A plate box at least this high, in native pixels, is read; a smaller one stays a box with no reading."""
PLATE_VEHICLE_MIN_PX: Final = 534
"""A vehicle whose long side, in native pixels, is at least this is also cut out and searched on its own:
``ceil(32 / 0.06)``. Every photo with a vehicle is searched whole as well (the detector's measured use, research
run R-DET), so a smaller vehicle's plate, or one cut by the frame, is still found."""
PLATE_DUPLICATE_IOU: Final = 0.5
"""A plate the whole photo shows that overlaps one a vehicle cut found at least this much is the same plate (the
match overlap of the claims, ``LABEL_IOU_MATCH``); the cut's find is kept, seen at the higher resolution."""
PLATE_IN_VEHICLE_MIN: Final = 0.5
"""A plate found on the whole photo is stored on the smallest vehicle holding at least this share of its area,
clipped to that vehicle (the reader cuts inside the vehicle); one in no vehicle is counted, not stored."""
PLATE_DETECTOR_FLOOR: Final = 0.5022

VEHICLE_CLASSES: Final = ('car', 'truck', 'bus', 'motorcycle')
"""The names the primary detector stores for a vehicle (the COCO names), compared in lower case."""
REGION_PLATE_CLASS: Final = 'plate'
"""The class name of a plate box stored under a vehicle's box of a video's still (a ``region`` still box)."""
PLATE_LOOKALIKES: Final = {
    'O': '0',
    'Q': '0',
    'D': '0',
    'I': '1',
    'Z': '2',
    'S': '5',
    'G': '6',
    'B': '8',
}
"""The letters of a folded plate that read like a digit, each mapped to that digit. Only the search key uses it
(``lookalike_key``, ``txt.lookalike_key``): stored folds and entries never change, so two different real plates stay
two entries. Letters to digits, and no value is a key, so the map is idempotent."""
VEHICLES_PER_PHOTO: Final = 16
"""Largest first; a photo of a car park is not searched car by car without end."""
BOXES_PER_VEHICLE: Final = 2
"""By score; a vehicle has a front and a back plate."""
BOXES_READ_PER_PHOTO: Final = 16

LIBRARY_PLATE_PROFILE: Final = DetectionProfile(
    name='library_plates',
    detector_model=PLATE_DETECTOR_MODEL,
    detector_version='1',
    input_size=640,
    confidence_floor=PLATE_DETECTOR_FLOOR,
    batch_limit=8,
    letterbox_fill=(114, 114, 114),
    text_reader='ocr',
    text_recognizer='pair',
    text_line_reader_model=PLATE_READER_MODEL,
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
    plate_text=True,
    display_name='Plates',
    display_name_singular='Plate',
)
"""``ocr_rec_model`` keeps the profile's default (the PP-OCR recogniser the engine runs); ``pair`` reads each cut
with both readers and degrades to PP-OCR alone while the line reader is not installed."""
