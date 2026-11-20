"""The 500 seeded caption queries and the 50 unknown-word queries of run R3.

Captions come from the pinned ``annotations_trainval2017.zip`` (``captions_val2017.json``).
"""

from __future__ import annotations

import json
import random
import re
import zipfile
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pathlib import Path

SEED = 20261119
N_CAPTION_QUERIES = 500
N_UNKNOWN_QUERIES = 50
_CAPTIONS_MEMBER = 'annotations/captions_val2017.json'
_TOKEN = re.compile(r"[a-z0-9']+")

# Real English words that COCO captions are unlikely to use; each is checked against the
# captions' own vocabulary, so a word that does occur is dropped, never guessed.
CANDIDATE_WORDS: tuple[str, ...] = (
    'quasar',
    'sonnet',
    'tectonic',
    'abacus',
    'zeppelin',
    'plankton',
    'hieroglyph',
    'obsidian',
    'catapult',
    'nebula',
    'isotope',
    'sarcophagus',
    'chandelier',
    'periscope',
    'monsoon',
    'mosaic',
    'gargoyle',
    'trilobite',
    'ammonite',
    'tarantula',
    'saxophone',
    'accordion',
    'harpsichord',
    'stalactite',
    'avalanche',
    'volcano',
    'lighthouse',
    'windmill',
    'minaret',
    'pagoda',
    'igloo',
    'gondola',
    'trebuchet',
    'astrolabe',
    'sextant',
    'telescope',
    'microscope',
    'stethoscope',
    'violin',
    'cello',
    'bagpipes',
    'xylophone',
    'tambourine',
    'dromedary',
    'armadillo',
    'porcupine',
    'flamingo',
    'pelican',
    'kingfisher',
    'hummingbird',
    'dragonfly',
    'scorpion',
    'jellyfish',
    'seahorse',
    'octopus',
    'narwhal',
    'platypus',
    'chameleon',
    'iguana',
    'cobra',
    'tortoise',
    'salamander',
    'orchid',
    'cactus',
    'bonsai',
    'sunflower',
    'mushroom',
    'lavender',
    'saffron',
    'turmeric',
    'cinnamon',
    'parmesan',
    'baguette',
    'croissant',
    'pretzel',
    'waffle',
    'pancake',
    'lasagna',
    'ravioli',
    'sushi',
    'tortilla',
    'kebab',
    'dumpling',
    'espresso',
    'cappuccino',
    'lemonade',
    'cathedral',
    'fortress',
    'drawbridge',
    'aqueduct',
    'obelisk',
    'pyramid',
    'colosseum',
    'amphitheatre',
    'kaleidoscope',
    'hourglass',
    'compass',
    'anvil',
    'blacksmith',
    'carpenter',
    'astronaut',
    'submarine',
    'helicopter',
    'parachute',
    'catamaran',
    'rickshaw',
    'tramway',
    'funicular',
    'locomotive',
    'bulldozer',
    'forklift',
    'excavator',
    'crossbow',
    'halberd',
    'scimitar',
)


def load_captions(zip_path: Path) -> dict[int, list[str]]:
    """Photo id -> its captions, in annotation-id order, whitespace collapsed."""
    with zipfile.ZipFile(zip_path) as zf:
        data = json.loads(zf.read(_CAPTIONS_MEMBER))
    by_photo: dict[int, list[tuple[int, str]]] = {}
    for ann in data['annotations']:
        by_photo.setdefault(ann['image_id'], []).append(
            (ann['id'], ' '.join(ann['caption'].split()))
        )
    return {pid: [c for _, c in sorted(rows)] for pid, rows in sorted(by_photo.items())}


def select_queries(
    captions: dict[int, list[str]], n: int = N_CAPTION_QUERIES, seed: int = SEED
) -> list[dict[str, Any]]:
    """n photos drawn with the seed; one caption of each is the query, the photo its one answer."""
    rng = random.Random(seed)
    picked = sorted(rng.sample(sorted(captions), n))
    return [
        {'coco_id': pid, 'caption_index': (i := rng.randrange(len(captions[pid]))),
         'text': captions[pid][i]}
        for pid in picked
    ]  # fmt: skip


def photo_documents(
    captions: dict[int, list[str]], queries: list[dict[str, Any]]
) -> dict[int, str]:
    """Searchable text per photo: all its captions, minus the one used as a query."""
    used = {int(q['coco_id']): int(q['caption_index']) for q in queries}
    return {
        pid: ' '.join(c for i, c in enumerate(caps) if used.get(pid) != i)
        for pid, caps in captions.items()
    }


def vocabulary(captions: dict[int, list[str]]) -> set[str]:
    """Every lower-cased token of every caption."""
    return {t for caps in captions.values() for c in caps for t in _TOKEN.findall(c.lower())}


def unknown_word_queries(
    vocab: set[str], n: int = N_UNKNOWN_QUERIES, seed: int = SEED
) -> list[str]:
    """n candidate words that no caption contains, even as a prefix of a longer word."""
    free = sorted(w for w in set(CANDIDATE_WORDS) if not any(t.startswith(w[:5]) for t in vocab))
    if len(free) < n:
        raise ValueError(f'only {len(free)} candidate words are absent from the captions, need {n}')
    return sorted(random.Random(seed).sample(free, n))
