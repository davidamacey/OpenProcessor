"""Caption truth for the scenic and setting meanings, as pure functions (the tool is ``library_eval_meaning_threshold.py``).

A COCO photo is a true match of a meaning when one of its five captions names the meaning (whole words,
R8's matcher ``scripts/research/title_model/memories.py:find_words``) or it holds a proof object (a COCO
category). The word lists below were written before any cosine was looked at; each meaning's definition is
the sentence a reader judges a match by. The truth is partial: a true photo that no caption names counts
as a miss, so the precision it gives is a floor.

Photos of the utility set are negatives for every meaning here (a screenshot is not a snowy mountain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from scripts.research.title_model.memories import SceneWord, photo_truth


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


@dataclass(frozen=True)
class Definition:
    """What makes a photo a true match: the sentence, and the words and proof categories that decide it."""

    meaning: str
    sentence: str
    words: SceneWord


def _word(word: str, synonyms: tuple[str, ...], proof: tuple[str, ...] = ()) -> SceneWord:
    return SceneWord(word, synonyms, (), proof)


DEFINITIONS: dict[str, Definition] = {
    d.meaning: d
    for d in (
        Definition(
            'snow',
            'snow, or a ski or snowboard slope, is a main element of the scene',
            _word(
                'snow',
                (
                    'snowy',
                    'snowing',
                    'snowfield',
                    'snowfall',
                    'snowboard',
                    'snowboarder',
                    'snowboarders',
                    'ski',
                    'skis',
                    'skier',
                    'skiers',
                    'skiing',
                    'slope',
                    'slopes',
                ),
                ('skis', 'snowboard'),
            ),
        ),
        Definition(
            'sunset',
            'the sun low on the horizon, or the sky of dusk or dawn, is a main element of the scene',
            _word('sunset', ('sunsets', 'sunrise', 'dusk', 'dawn', 'twilight')),
        ),
        Definition(
            'forest',
            'a forest or woods is a main element of the scene',
            _word('forest', ('woods', 'woodland', 'jungle', 'forested')),
        ),
        Definition(
            'mountains',
            'mountains, hills or cliffs are a main element of the scene',
            _word(
                'mountain',
                (
                    'mountains',
                    'hill',
                    'hills',
                    'peak',
                    'peaks',
                    'cliff',
                    'cliffs',
                    'summit',
                    'mountainous',
                    'mountainside',
                ),
            ),
        ),
        Definition(
            'water',
            'a sea, lake, river, pool or waterfall is a main element of the scene',
            _word(
                'lake',
                (
                    'lakes',
                    'pond',
                    'river',
                    'rivers',
                    'stream',
                    'creek',
                    'waterfall',
                    'waterfalls',
                    'sea',
                    'ocean',
                    'wave',
                    'waves',
                    'beach',
                    'shore',
                    'coast',
                    'harbor',
                    'swimming pool',
                    'surfing',
                    'surfer',
                    'surfers',
                ),
                ('surfboard',),
            ),
        ),
        Definition(
            'pets',
            'a pet dog or cat is in the photo',
            _word(
                'dog',
                ('dogs', 'puppy', 'puppies', 'cat', 'cats', 'kitten', 'kittens', 'pet', 'pets'),
                ('dog', 'cat'),
            ),
        ),
    )
}


def caption_truth(
    captions: Mapping[int, list[str]],
    categories: Mapping[int, Collection[str]],
    ids: Collection[int],
) -> dict[str, set[int]]:
    """Per meaning of ``DEFINITIONS`` the COCO ids (of ``ids``) whose captions or categories make it true."""
    truth: dict[str, set[int]] = {name: set() for name in DEFINITIONS}
    for coco_id in ids:
        for name, definition in DEFINITIONS.items():
            if photo_truth(
                captions.get(coco_id, []), set(categories.get(coco_id, ())), [definition.words]
            ):
                truth[name].add(coco_id)
    return truth
