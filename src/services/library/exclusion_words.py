"""The words of the exclusion screens for the closed sets the wire names: a label and a sentence for
each level and each kind of subject, a label for each kind of evidence and each sweep result.

``GET {L}/exclusions`` serves them as ``ExclusionRules.options`` in the order the screens list them,
so a screen shows served words and never a list of its own (a code the backend adds reaches the
screens with its words). ``tests/library/test_exclusion_words.py`` checks that every code of the
wire's literals has its words.
"""

from __future__ import annotations

from typing import Final

from src.schemas.curation.library_curate import (
    EvidenceWord,
    ExclusionOptions,
    KindWord,
    LevelWord,
    SweepStateWord,
)


EXCLUSION_OPTIONS: Final = ExclusionOptions(
    levels=[
        LevelWord(
            value='show_less',
            label='Show less',
            help=(
                'Photos stay everywhere. They are chosen less often as the cover or key photo of '
                'a memory.'
            ),
        ),
        LevelWord(
            value='block',
            label='Block',
            help=(
                'Photos stay in your views, but never appear in memories, featured photos, '
                'slideshows or renders, and are left out of Send to project.'
            ),
        ),
        LevelWord(
            value='hide',
            label='Hide',
            help=(
                'Photos are removed from every view, from memories, and from Send to project. '
                'Your files are never touched.'
            ),
        ),
    ],
    subject_kinds=[
        KindWord(value='person', label='Person', help='Photos of one person.'),
        KindWord(value='class', label='Object', help='Photos where one kind of object was found.'),
        KindWord(
            value='text', label='Text', help='Photos where this text was read in the picture.'
        ),
        KindWord(value='date_range', label='Dates', help='Photos taken between two dates.'),
        KindWord(
            value='annual_date',
            label='Every year',
            help='Photos taken on a date or holiday of any year.',
        ),
        KindWord(value='place', label='Place', help='Photos taken in a country.'),
        KindWord(value='album', label='Album', help='Photos in one album.'),
    ],
    evidence=[
        EvidenceWord(
            value='face',
            label='A face matches',
            help=(
                'The face shown is the one found in this photo. The percentage is how alike it is '
                "to the person's confirmed faces: the higher, the more alike. Look at the face "
                'before you decide.'
            ),
        ),
        EvidenceWord(
            value='context',
            label='A face nearly matches, close in time to a confirmed one',
            help=(
                'The face is not clear enough to match on its own, but it was taken within minutes '
                'of a photo you confirmed. The percentage is how alike the face is.'
            ),
        ),
        EvidenceWord(
            value='body',
            label='The body matches a confirmed one nearby',
            help=(
                'No face is seen, but the person next to the camera looks like one in a nearby '
                'photo you confirmed.'
            ),
        ),
    ],
    sweep_states=[
        SweepStateWord(value='done', label='Finished'),
        SweepStateWord(value='failed', label='Failed'),
    ],
)
"""The served words, in the order the screens list them."""


__all__ = ['EXCLUSION_OPTIONS']
