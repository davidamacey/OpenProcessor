"""Which names of where photos were taken may be said now, under the library's location policy.

Coordinates and computed places are brought within a tightened policy by the location purge. A name made before it
(the label of an event, a place of the graph, a title) is older than the policy, so whoever serves or uses one asks
here first. The stored label of an event or a trip is one string that may hold a town, so under a policy that keeps
less than a town it is named only once the events were cut again under that policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.location_policy import serves_places, serves_towns
from src.domain.place_keys import parse_place_key


@dataclass(frozen=True)
class PlaceNames:
    """What may be named. The default names nothing."""

    places: bool = False
    """A country or a region."""
    towns: bool = False
    """A town or a landmark."""
    event_labels: bool = False
    """The stored label of an event or a trip."""
    stored_titles: bool = False
    """A stored memory title, its chapters and a title draft, as they were written."""

    def names(self, place_key: str | None) -> bool:
        """Whether the place of ``place_key`` may be named; a place with no key only where a town may be."""
        if self.towns:
            return True
        return (
            self.places and place_key is not None and parse_place_key(place_key).level != 'locality'
        )


def place_names(policy: str, events_cut_policy: str | None) -> PlaceNames:
    """The names allowed under ``policy`` when the events were last cut under ``events_cut_policy``."""
    places, towns = serves_places(policy), serves_towns(policy)
    cut = events_cut_policy == policy
    return PlaceNames(places, towns, towns or (places and cut), towns or cut)


__all__ = ['PlaceNames', 'place_names']
