"""Caption truth for the scenic and setting meanings, as pure functions (the tool is ``library_eval_meaning_threshold.py``).

A COCO photo is a true match of a meaning when one of its five captions names the meaning (whole words,
R8's matcher ``scripts/research/title_model/memories.py:find_words``) or it holds a proof object (a COCO
category). The word lists below were written before any cosine was looked at, except two changes made on
2026-11-27 after a visual judge read the served photos. Snow: ski, slope and snowboard words and the skis and
snowboard objects are no proof of snow (a ski jumper in the air or a ski rack on a car shows none). Pets:
a cat or dog counts only when its COCO box covers a share of the frame (``Prominent``); a caption that names
a cat does not make a hidden or tiny cat a pet photo. A meaning's definition is the sentence a reader judges
a match by. The truth is partial: a true photo that no caption names counts as a miss, so the precision it
gives is a floor.

Photos of the utility set are negatives for every meaning here (a screenshot is not a snowy mountain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.research.title_model.memories import SceneWord, photo_truth


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


@dataclass(frozen=True)
class Prominent:
    """Objects (COCO categories) that decide a meaning only when one of them covers ``min_share`` of the frame."""

    categories: tuple[str, ...]
    min_share: float


@dataclass(frozen=True)
class Definition:
    """What makes a photo a true match: the sentence, and the words and proof categories (or the objects that must
    be prominent) that decide it."""

    meaning: str
    sentence: str
    words: SceneWord | None
    prominent: Prominent | None = None


def _word(word: str, synonyms: tuple[str, ...], proof: tuple[str, ...] = ()) -> SceneWord:
    return SceneWord(word, synonyms, (), proof)


DEFINITIONS: dict[str, Definition] = {
    d.meaning: d
    for d in (
        Definition(
            'snow',
            'snow lies on the ground, trees or buildings in the scene',
            _word('snow', ('snowy', 'snowing', 'snowfield', 'snowfall', 'snowcapped', 'snowstorm')),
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
            'a pet dog or cat fills at least 2 % of the frame',
            None,
            Prominent(('cat', 'dog'), 0.02),
        ),
    )
}


def category_shares(instances: Mapping[str, Any]) -> dict[int, dict[str, float]]:
    """Per COCO image id the largest share of the frame (box area over image area) each category covers."""
    names = {c['id']: c['name'] for c in instances['categories']}
    areas = {i['id']: i['width'] * i['height'] for i in instances['images']}
    shares: dict[int, dict[str, float]] = {}
    for a in instances['annotations']:
        per_image = shares.setdefault(a['image_id'], {})
        name = names[a['category_id']]
        per_image[name] = max(per_image.get(name, 0.0), a['area'] / areas[a['image_id']])
    return shares


def caption_truth(
    captions: Mapping[int, list[str]],
    categories: Mapping[int, Collection[str]],
    ids: Collection[int],
    shares: Mapping[int, Mapping[str, float]],
) -> dict[str, set[int]]:
    """Per meaning of ``DEFINITIONS`` the COCO ids (of ``ids``) whose captions, categories or box shares make it true."""
    truth: dict[str, set[int]] = {name: set() for name in DEFINITIONS}
    for coco_id in ids:
        for name, d in DEFINITIONS.items():
            if (
                d.words is not None
                and photo_truth(
                    captions.get(coco_id, []), set(categories.get(coco_id, ())), [d.words]
                )
            ) or (
                d.prominent is not None
                and any(
                    shares.get(coco_id, {}).get(c, 0.0) >= d.prominent.min_share
                    for c in d.prominent.categories
                )
            ):
                truth[name].add(coco_id)
    return truth
