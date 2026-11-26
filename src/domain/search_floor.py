"""The search floor of an image model: the cosine below which a text hit is not a match.

A text query is ranked against every photo of the library, so the nearest photos always exist even
when nothing matches ("dog" in a library with no dog). A model's floor is a measured cosine; a hit
below it is dropped. Two numbers per model, from per-word measurements of the
lowest cosine at which a scene word keeps a precision of at least 0.90, key ``thresholds``, words with a
value only: PE-Core from run R8 (``research/R8/arm_a_pe_core_l14_336.json``, 57 words) and MobileCLIP2-S2
version 2 from lane P5's measurement M1 through the product API (``research/P5/arm_b_mobileclip2_s2_bench.json``,
55 words, 26 Nov 2026; version 1 is retired and has no floor):

* the search floor is the lowest threshold of the model (typed words, used by the library search);
* the phrase floor is the 75th percentile of the model's thresholds, linear interpolation (a phrase
  with no measured threshold of its own, used by the meanings of chapter 5).

A model that is not in :data:`FLOORS` has no floor and nothing is cut. The key is
``<model_key>@<version>`` of the registered ``embedding_model_versions`` row of the searched space.
"""

from __future__ import annotations

from typing import Final, NamedTuple


class Floors(NamedTuple):
    """The two cosines of one model."""

    search: float
    phrase: float


FLOORS: Final[dict[str, Floors]] = {
    'pe_core_l14_336@1': Floors(search=0.1210, phrase=0.1795),
    'mobileclip2_s2@2': Floors(search=0.1452, phrase=0.2447),
}


def floor_key(model_key: str, version: int) -> str:
    """The key of a registered model version in :data:`FLOORS`."""
    return f'{model_key}@{version}'


def search_floor(key: str) -> float | None:
    """The cosine below which a typed-word hit of the model ``key`` is dropped; ``None``: no floor."""
    found = FLOORS.get(key)
    return None if found is None else found.search


def phrase_floor(key: str) -> float | None:
    """The cosine below which a phrase hit of the model ``key`` is dropped; ``None``: no floor."""
    found = FLOORS.get(key)
    return None if found is None else found.phrase


__all__ = ['FLOORS', 'Floors', 'floor_key', 'phrase_floor', 'search_floor']
