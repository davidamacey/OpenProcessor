"""The place a trip is titled with (``knowledge_graph_plan.md`` section 7.4). Pure: rows in, one label out.

Ente's naming rule (``rust/crates/photos/src/memories/trips``): the place that holds more than half of the trip's
located and estimated events, else the two places that together hold more than half, else no place (a neutral date
title). The events are the trip's events that are at a gazetteer place (an ``at`` relation of basis ``located`` or
``estimated``): an event with no place fact does not vote.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.country_names import country_name
from src.domain.place_keys import parse_place_key


if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class TripPlace:
    """A gazetteer place some of a trip's events are at."""

    key: str
    """The place key (``locality:<id>``, ``admin1:PT.14`` or ``country:PT``)."""
    name: str | None
    """The name the graph holds (a town's or a region's); a country is named from its code."""
    parent_key: str | None
    """The place key one step up (``within``), which names the country of a town."""
    events: int


def _country(place: TripPlace) -> str | None:
    """The country code of a place: its own key's, else its parent's (a town's key holds none)."""
    for key in (place.key, place.parent_key):
        if key is not None and (code := parse_place_key(key).country) is not None:
            return code
    return None


def _inner(place: TripPlace) -> str | None:
    """The town's or region's own name; ``None`` for a country (it is the country part of the label)."""
    return None if parse_place_key(place.key).level == 'country' else place.name


def _label(place: TripPlace) -> str | None:
    inner, code = _inner(place), _country(place)
    country = None if code is None else country_name(code)
    if inner and country:
        return f'{inner}, {country}'
    return inner or country


def _two(first: TripPlace, second: TripPlace) -> str | None:
    """``A and B, Country`` when both lie in one country, else ``A, X and B, Y``."""
    a, b = _label(first), _label(second)
    if a is None or b is None:
        return None
    code = _country(first)
    inner_a, inner_b = _inner(first), _inner(second)
    if code is not None and code == _country(second) and inner_a and inner_b:
        return f'{inner_a} and {inner_b}, {country_name(code)}'
    return f'{a} and {b}'


def title_place(places: Sequence[TripPlace]) -> str | None:
    """The label of the place or the two places that hold more than half of the trip's located and estimated
    events (``places`` are all the gazetteer places they are at); ``None`` when no one or two do. Ties are broken by
    the place key, so the same trip always gets the same title."""
    total = sum(p.events for p in places)
    ranked = sorted(places, key=lambda p: (-p.events, p.key))
    if not ranked:
        return None
    if 2 * ranked[0].events > total:
        return _label(ranked[0])
    if len(ranked) >= 2 and 2 * (ranked[0].events + ranked[1].events) > total:
        return _two(ranked[0], ranked[1])
    return None
