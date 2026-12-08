"""The words of text on an object, served once: the label and one line of help of every mode, match
kind and tier, and the two sentences of an empty screen. A screen renders these; it holds no word of
its own, and an id the answer lacks is shown as its humanised id."""

from __future__ import annotations

from typing import Final

from src.domain.text_consensus import (
    AGREEMENT_AGREE,
    AGREEMENT_DISAGREE,
    AGREEMENT_SINGLE,
    AGREEMENT_SINGLE_LINE_READER,
)
from src.schemas.curation.library_identity_text import IdentityTextWord, IdentityTextWords


MODE_WORDS: Final = {
    'off': IdentityTextWord(
        label='Do not keep text',
        help='No text is read, stored, shown, searched or exported.',
    ),
    'raw': IdentityTextWord(
        label='Keep the text',
        help='Text is read and stored as written. It can be shown, searched and grouped.',
    ),
}
MATCH_WORDS: Final = {
    'exact': IdentityTextWord(label='Exact', help='The whole text is the same.'),
    'fuzzy': IdentityTextWord(
        label='Close', help='The text is nearly the same, one or two characters off.'
    ),
    'fragment': IdentityTextWord(
        label='Part of the text', help='The text contains what you typed.'
    ),
}
TIER_WORDS: Final = {
    'confident': IdentityTextWord(
        label='Confident', help='Every character was read with high certainty.'
    ),
    'partial': IdentityTextWord(
        label='Partial', help='The text was read, but not every character is certain.'
    ),
    'none': IdentityTextWord(label='None', help='No text could be read.'),
}
AGREEMENT_WORDS: Final = {
    AGREEMENT_AGREE: IdentityTextWord(
        label='Both readers agree', help='Two readers read the same text from the same cut.'
    ),
    AGREEMENT_DISAGREE: IdentityTextWord(
        label='The readers disagree: check it',
        help='The two readers read different text from the same cut, and both are shown.',
    ),
    AGREEMENT_SINGLE: IdentityTextWord(
        label='Read by PP-OCR alone',
        help=(
            'The line reader gave no usable text or is not installed. '
            'Install it with ./openprocessor models install --only identity_text.'
        ),
    ),
    AGREEMENT_SINGLE_LINE_READER: IdentityTextWord(
        label='Read by the line reader alone',
        help='PP-OCR gave no usable text from the cut.',
    ),
}
STATE_WORDS: Final = {
    'pending': IdentityTextWord(
        label='The plates in this {kind} are not read yet',
        help='They are read in the background. Check back in a little while.',
    ),
    'none_found': IdentityTextWord(
        label='No plate found in this {kind}',
        help='If a plate is there, draw a box round it to add it.',
    ),
}
UNAVAILABLE_WORDS: Final = {
    'model_not_built': IdentityTextWord(
        label='The plate detector is not installed on this server',
        help='Ask whoever runs this server to install it.',
    ),
    'footprint_off': IdentityTextWord(
        label='Plate reading is switched off for this server',
        help='The server was set up without it.',
    ),
    'gpu_too_small': IdentityTextWord(
        label='The graphics card of this server is too small to read plates',
        help='Plate reading needs more graphics memory than this server has.',
    ),
    'tier_off': IdentityTextWord(
        label="Plate reading is not part of this server's setup",
        help='The server was set up for a smaller feature set.',
    ),
    'ceiling_off': IdentityTextWord(
        label='Plate reading is turned off for the whole server',
        help='Only whoever runs the server can turn it back on.',
    ),
}
CONTROL_WORDS: Final = {
    'switch': IdentityTextWord(
        label='Plate text',
        help=(
            'The plates of vehicles in your photos are read and kept as text. You can search for them, '
            'see them in a photo and look up a vehicle. A share leaves them out unless you include them.'
        ),
    ),
    'corrected': IdentityTextWord(
        label='Corrected by you', help='A later reading never replaces it.'
    ),
    'use_reading': IdentityTextWord(
        label='Use this reading', help="Take this reader's text for the plate."
    ),
    'not_a_plate': IdentityTextWord(
        label='Not a plate',
        help='The reading is removed, and no later pass reads this box again.',
    ),
    'add_plate': IdentityTextWord(
        label='Add a plate',
        help='Draw a box round a plate that was not found, then type what it says.',
    ),
    'to_check': IdentityTextWord(
        label='To check', help='Photos where the two readers read a plate differently.'
    ),
    'turn_off': IdentityTextWord(
        label='Turn off and remove',
        help=(
            'Plates are no longer read, and the plate text already stored for your photos is '
            'removed. Your photos stay.'
        ),
    ),
    'remove_all': IdentityTextWord(
        label='Remove all plate text',
        help=(
            'Removes every plate reading stored for your photos, including the ones you typed. '
            'Your photos stay. Plate text must be off first.'
        ),
    ),
}
OFF_SENTENCE: Final = 'Text on objects is not stored'
NO_PHOTOS_SENTENCE: Final = 'No photo has this text.'


def identity_text_words() -> IdentityTextWords:
    return IdentityTextWords(
        modes=dict(MODE_WORDS),
        matches=dict(MATCH_WORDS),
        tiers=dict(TIER_WORDS),
        agreements=dict(AGREEMENT_WORDS),
        states=dict(STATE_WORDS),
        unavailable=dict(UNAVAILABLE_WORDS),
        controls=dict(CONTROL_WORDS),
        off_sentence=OFF_SENTENCE,
        no_photos_sentence=NO_PHOTOS_SENTENCE,
    )
