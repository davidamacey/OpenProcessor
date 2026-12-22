"""The words of plate text, served once: the label and one line of help of every mode, match
kind, tier and vehicle clearness, and the two sentences of an empty screen. A screen renders these; it holds no word of
its own, and an id the answer lacks is shown as its humanised id."""

from __future__ import annotations

from typing import Final

from src.domain import privacy_words
from src.domain.text_consensus import (
    AGREEMENT_AGREE,
    AGREEMENT_DISAGREE,
    AGREEMENT_SINGLE,
    AGREEMENT_SINGLE_LINE_READER,
)
from src.schemas.curation.library_plate_text import PlateTextWord, PlateTextWords


def _wire(word: privacy_words.Word) -> PlateTextWord:
    return PlateTextWord(label=word.label, help=word.help)


MODE_WORDS: Final = {mode: _wire(word) for mode, word in privacy_words.MODE_WORDS.items()}
MATCH_WORDS: Final = {
    'exact': PlateTextWord(label='Exact', help='The whole text is the same.'),
    'fuzzy': PlateTextWord(
        label='Close', help='The text is nearly the same, one or two characters off.'
    ),
    'fragment': PlateTextWord(label='Part of the text', help='The text contains what you typed.'),
}
TIER_WORDS: Final = {
    'confident': PlateTextWord(
        label='Confident', help='Every character was read with high certainty.'
    ),
    'partial': PlateTextWord(
        label='Partial', help='The text was read, but not every character is certain.'
    ),
    'none': PlateTextWord(label='None', help='No text could be read.'),
}
AGREEMENT_WORDS: Final = {
    AGREEMENT_AGREE: PlateTextWord(
        label='Both readers agree', help='Two readers read the same text from the same cut.'
    ),
    AGREEMENT_DISAGREE: PlateTextWord(
        label='The readers disagree: check it',
        help='The two readers read different text from the same cut, and both are shown.',
    ),
    AGREEMENT_SINGLE: PlateTextWord(
        label='Read by PP-OCR alone',
        help=(
            'The line reader gave no usable text or is not installed. '
            'Install it with ./openprocessor models install --only plate_reader.'
        ),
    ),
    AGREEMENT_SINGLE_LINE_READER: PlateTextWord(
        label='Read by the line reader alone',
        help='PP-OCR gave no usable text from the cut.',
    ),
}
STATE_WORDS: Final = {
    'pending': PlateTextWord(
        label='The plates in this {kind} are not read yet',
        help='They are read in the background. Check back in a little while.',
    ),
    'none_found': PlateTextWord(
        label='No plate found in this {kind}',
        help='If a plate is there, draw a box round it to add it.',
    ),
}
UNAVAILABLE_WORDS: Final = {
    'model_not_built': PlateTextWord(
        label='The plate detector is not installed on this server',
        help='Ask whoever runs this server to install it.',
    ),
    'model_turned_off': PlateTextWord(
        label='Plate reading is turned off on the Models screen',
        help='Whoever runs this server can turn the plate models on.',
    ),
    'footprint_off': PlateTextWord(
        label='Plate reading is switched off for this server',
        help='The server was set up without it.',
    ),
    'gpu_too_small': PlateTextWord(
        label='The graphics card of this server is too small to read plates',
        help='Plate reading needs more graphics memory than this server has.',
    ),
    'tier_off': PlateTextWord(
        label="Plate reading is not part of this server's setup",
        help='The server was set up for a smaller feature set.',
    ),
    'ceiling_off': PlateTextWord(
        label='Plate reading is turned off for the whole server',
        help='Only whoever runs the server can turn it back on.',
    ),
}
CONTROL_WORDS: Final = {
    'switch': _wire(privacy_words.CONTROL_WORDS['switch']),
    'corrected': PlateTextWord(label='Corrected by you', help='A later reading never replaces it.'),
    'use_reading': PlateTextWord(
        label='Use this reading', help="Take this reader's text for the plate."
    ),
    'not_a_plate': PlateTextWord(
        label='Not a plate',
        help='The reading is removed, and no later pass reads this box again.',
    ),
    'add_plate': PlateTextWord(
        label='Add a plate',
        help='Draw a box round a plate that was not found, then type what it says.',
    ),
    'to_check': PlateTextWord(
        label='To check', help='Photos where the two readers read a plate differently.'
    ),
    'turn_off': _wire(privacy_words.CONTROL_WORDS['turn_off']),
    'remove_all': _wire(privacy_words.CONTROL_WORDS['remove_all']),
}
CLEARNESS_WORDS: Final = {
    'typed': CONTROL_WORDS['corrected'],
    'both_readers': AGREEMENT_WORDS[AGREEMENT_AGREE],
    'confident': TIER_WORDS['confident'],
    'partial': TIER_WORDS['partial'],
}
OFF_SENTENCE: Final = 'Plate text is not stored'
NO_PHOTOS_SENTENCE: Final = 'No photo has this text.'


def plate_text_words() -> PlateTextWords:
    return PlateTextWords(
        modes=dict(MODE_WORDS),
        matches=dict(MATCH_WORDS),
        tiers=dict(TIER_WORDS),
        agreements=dict(AGREEMENT_WORDS),
        clearnesses=dict(CLEARNESS_WORDS),
        states=dict(STATE_WORDS),
        unavailable=dict(UNAVAILABLE_WORDS),
        controls=dict(CONTROL_WORDS),
        off_sentence=OFF_SENTENCE,
        no_photos_sentence=NO_PHOTOS_SENTENCE,
    )
