"""The words of text on an object, served once: the label and one line of help of every mode, match
kind and tier, and the two sentences of an empty screen. A screen renders these; it holds no word of
its own, and an id the answer lacks is shown as its humanised id."""

from __future__ import annotations

from typing import Final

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
OFF_SENTENCE: Final = 'Text on objects is not stored'
NO_PHOTOS_SENTENCE: Final = 'No photo has this text.'


def identity_text_words() -> IdentityTextWords:
    return IdentityTextWords(
        modes=dict(MODE_WORDS),
        matches=dict(MATCH_WORDS),
        tiers=dict(TIER_WORDS),
        off_sentence=OFF_SENTENCE,
        no_photos_sentence=NO_PHOTOS_SENTENCE,
    )
