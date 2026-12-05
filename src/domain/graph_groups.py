"""Social groups of the memories knowledge graph (``docs/design/photo_library/knowledge_graph_plan.md`` section 7.6).
Pure: stored co-presence in, groups and their relation rows out. The community detection itself is one call in
:mod:`src.services.library.graph.groups`.

*The graph*: persons present on at least ``min_person_days`` days, joined by their ``with`` weight (co-presence,
already damped for large events and for time). A person under a ``block`` or ``hide`` rule is never a node.

*The clusters*: seeded hierarchical Leiden gives, for every node, the clusters it passed through and the final one;
only the final clusters of 2 to ``max_size`` members are candidates.

*Gathering*: an event where at least two thirds of the members are present, never fewer than two. A candidate is kept
when it gathered on ``min_days`` distinct days spanning ``min_span_days``.

*Identity*: a kept cluster continues the stored group whose members overlap it by a Jaccard of at least one half
(:data:`CARRY_JACCARD`), best first, each stored group once; a cluster nothing continues is a new group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NamedTuple

from src.domain.graph_model import Relation


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping, Sequence

MEMBER: Final = 'member'
GATHERED_AT: Final = 'gathered_at'
CARRY_JACCARD: Final = 0.5
"""The member overlap at which a cluster continues a stored group."""
_GATHER_NUMERATOR: Final = 2
_GATHER_DENOMINATOR: Final = 3
"""Two thirds of the members make a gathering."""


@dataclass(frozen=True)
class GroupRules:
    """The profile numbers that decide who is in the graph and which clusters are kept."""

    min_person_days: int
    min_days: int
    min_span_days: int
    max_size: int


class Presence(NamedTuple):
    """One ``present_at`` row: a person at an event, with the event's local span."""

    person: int
    event: int
    start: dt.datetime
    end: dt.datetime


@dataclass(frozen=True)
class Cluster:
    """A final Leiden cluster: its members and the hierarchy level it was cut at."""

    members: frozenset[int]
    level: int


@dataclass(frozen=True)
class Gathering:
    """An event where enough of a group's members were present."""

    event: int
    start: dt.datetime
    end: dt.datetime
    present: frozenset[int]


@dataclass(frozen=True)
class Group:
    """A candidate group with its gatherings."""

    members: tuple[int, ...]
    level: int
    gatherings: tuple[Gathering, ...]

    @property
    def n_days(self) -> int:
        return len({g.start.date() for g in self.gatherings})

    @property
    def first(self) -> dt.date | None:
        return min((g.start.date() for g in self.gatherings), default=None)

    @property
    def last(self) -> dt.date | None:
        return max((g.start.date() for g in self.gatherings), default=None)


def machine_name(size: int) -> str:
    """The neutral label of a group entity; a person's name for it is a claim that overrides it."""
    return f'Group of {size}'


def graph_edges(
    pairs: Iterable[tuple[int, int, float]],
    days: Mapping[int, int],
    *,
    excluded: frozenset[int],
    min_person_days: int,
) -> list[tuple[str, str, float]]:
    """The edges handed to Leiden: one per pair (lower key first), between persons present on at least
    ``min_person_days`` days and not excluded, in one fixed order so the seeded run is repeatable. Node ids are
    strings, as the Leiden call takes them."""

    def node(person: int) -> bool:
        return person not in excluded and days.get(person, 0) >= min_person_days

    best: dict[tuple[int, int], float] = {}
    for src, dst, weight in pairs:
        if src == dst or weight <= 0 or not (node(src) and node(dst)):
            continue
        key = (min(src, dst), max(src, dst))
        best[key] = max(weight, best.get(key, 0.0))
    return [(str(a), str(b), best[(a, b)]) for a, b in sorted(best)]


def final_clusters(rows: Iterable[tuple[str, int, int, bool]], *, max_size: int) -> list[Cluster]:
    """The candidate clusters of a hierarchical Leiden result, ``(node, cluster, level, is_final)`` per row: the
    final clusters of 2 to ``max_size`` members, ordered by their lowest member."""
    members: dict[int, set[int]] = {}
    levels: dict[int, int] = {}
    for node, cluster, level, final in rows:
        if final:
            members.setdefault(cluster, set()).add(int(node))
            levels[cluster] = level
    found = [
        Cluster(frozenset(m), levels[c]) for c, m in members.items() if 2 <= len(m) <= max_size
    ]
    return sorted(found, key=lambda c: min(c.members))


def assess(cluster: Cluster, presence_of: Mapping[int, Sequence[Presence]]) -> Group:
    """The gatherings of a cluster, from the ``present_at`` rows of its members (``presence_of`` maps a person to
    their rows): the events where at least two thirds of the members are present, never fewer than two, in time
    order."""
    size = len(cluster.members)
    needed = max(2, -(-_GATHER_NUMERATOR * size // _GATHER_DENOMINATOR))
    at: dict[int, list[Presence]] = {}
    for person in cluster.members:
        for row in presence_of.get(person, ()):
            at.setdefault(row.event, []).append(row)
    gatherings = [
        Gathering(event, rows[0].start, rows[0].end, frozenset(r.person for r in rows))
        for event, rows in at.items()
        if len(rows) >= needed
    ]
    gatherings.sort(key=lambda g: (g.start, g.event))
    return Group(tuple(sorted(cluster.members)), cluster.level, tuple(gatherings))


def keeps(group: Group, rules: GroupRules, *, excluded: frozenset[int]) -> bool:
    """Whether a candidate is a group: no excluded member, gathered on enough days over a long enough span."""
    first, last = group.first, group.last
    return (
        first is not None
        and last is not None
        and not excluded.intersection(group.members)
        and group.n_days >= rules.min_days
        and (last - first).days >= rules.min_span_days
    )


def carry_over(
    stored: Mapping[int, frozenset[int]], wanted: Sequence[frozenset[int]]
) -> dict[int, int]:
    """Which stored group each wanted cluster continues: the pairs with a member Jaccard of at least
    :data:`CARRY_JACCARD`, best first (a tie goes to the lower stored key, then the earlier cluster), each stored
    group and each cluster used once. Maps the index in ``wanted`` to the stored entity key."""
    pairs: list[tuple[float, int, int]] = []
    for i, members in enumerate(wanted):
        for key, old in stored.items():
            union = len(members | old)
            overlap = len(members & old) / union if union else 0.0
            if overlap >= CARRY_JACCARD:
                pairs.append((-overlap, key, i))
    pairs.sort()
    out: dict[int, int] = {}
    used: set[int] = set()
    for _neg, key, i in pairs:
        if i not in out and key not in used:
            out[i] = key
            used.add(key)
    return out


def member_relations(group_key: int, group: Group) -> list[Relation]:
    """The ``member`` rows of a group: the member's share of the group's gatherings, with the events and days it
    was at and their span."""
    total = len(group.gatherings)
    rows: list[Relation] = []
    for person in group.members:
        mine = [g for g in group.gatherings if person in g.present]
        rows.append(
            Relation(
                group_key,
                MEMBER,
                person,
                len(mine) / total if total else 0.0,
                n_events=len(mine),
                n_days=len({g.start.date() for g in mine}),
                first_at=min((g.start for g in mine), default=None),
                last_at=max((g.end for g in mine), default=None),
                support=tuple(sorted(g.event for g in mine)),
            )
        )
    return rows


def gathered_relations(group_key: int, group: Group) -> list[Relation]:
    """The ``gathered_at`` rows of a group: one per gathering, weighted by the share of members present. The photo
    count stays 0: the stored graph holds no photo of a gathering."""
    size = len(group.members)
    return [
        Relation(
            group_key,
            GATHERED_AT,
            g.event,
            len(g.present & set(group.members)) / size,
            n_events=1,
            n_days=1,
            first_at=g.start,
            last_at=g.end,
            support=(g.event,),
        )
        for g in sorted(group.gatherings, key=lambda g: g.event)
    ]
