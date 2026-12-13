"""The words of the plate switch: what each mode, and each control that turns plates off or removes their text, says.

Plates are read by default. ``off`` means plates are not read in new photos and videos and the plate feature (the
Vehicles screen, plate search and sort, the groups) is off; what was stored is removed by the purge. Text read from the
whole photo (copy text) is not plate text: no plate setting removes it or hides it from search (plan 15b). These
sentences are served by ``GET {P}/plate_text/words`` (:mod:`src.services.curation.plate_text_words`), and a screen
renders them; it holds no word of its own. Pure strings: the wire models are built by the service.
"""

from __future__ import annotations

from typing import Final, NamedTuple


class Word(NamedTuple):
    label: str
    help: str


MODE_WORDS: Final = {
    'off': Word(
        'Do not keep text',
        'Plates are not read in new photos and videos, and the Vehicles screen and plate search are off. '
        'Text read from the whole photo stays searchable.',
    ),
    'raw': Word(
        'Keep the text',
        'Text is read and stored as written. It can be shown, searched and grouped.',
    ),
}

CONTROL_WORDS: Final = {
    'switch': Word(
        'Plate text',
        'The plates of vehicles in your new photos and videos are read by default and kept as text. '
        'You can search for them, see them in a photo and look up a vehicle. A share leaves them out '
        'unless you include them. Turn this off to stop reading plates in new imports.',
    ),
    'turn_off': Word(
        'Turn off and remove',
        'Plates are no longer read in new photos and videos, and the plate text already stored for your '
        'photos and videos is removed. Text read from the whole photo stays. Your photos and videos stay.',
    ),
    'remove_all': Word(
        'Remove all plate text',
        'Removes every plate reading stored for your photos and videos, including the ones you typed. '
        'Text read from the whole photo stays. Your photos and videos stay. Plate text must be off first.',
    ),
}
