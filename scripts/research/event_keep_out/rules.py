"""Run RQ11: the three rule sets and the leak set's series plan (pure; no database, no network).

A rule set is the list of identities whose persons the library excludes at ``block`` level:

* ``leak``: the 8 public identities of the Commons leak pin (``scripts/datasets/manifests/commons_leak.json``),
  whose events the leak set adds to the library as extra series;
* ``stress``: one rule per identity of the library's kit, as chapter 7 did (36 rules); reported, not barred;
* ``realistic``: ``REALISTIC_SIZE`` identities of the kit chosen by a seed, one set per seed of ``SEEDS``
  (a person excludes a few people, not dozens); the cost is averaged over the seeds.

``mark_excluded`` turns a rule set into the ``excluded`` flag of a manifest's photos, the form the harness
of chapter 7 (``library_eval_exclusion.exclude_identities``) applies; ``leak_plan`` lays the pin's groups out as
series with capture times of their own, one series per group, nine days apart (the memories evaluation's rule),
so the product's own event builder makes each group one event and no group meets a series of the kit.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

LEAK, STRESS, REALISTIC = 'leak', 'stress', 'realistic'
SEEDS = (11, 12, 13, 14, 15)
"""Registered before any score (note header): one realistic rule set per seed."""
REALISTIC_SIZE = 3


@dataclass(frozen=True)
class RuleSet:
    """The identities a library excludes in one measurement, and the seed that chose them (0: none)."""

    name: str
    identities: tuple[str, ...]
    seed: int = 0

    @property
    def label(self) -> str:
        return self.name if not self.seed else f'{self.name}_s{self.seed}'


def leak_rule_set(pin: Mapping[str, Any]) -> RuleSet:
    """Every identity of the leak pin."""
    return RuleSet(LEAK, tuple(sorted(pin['identities'])))


def stress_rule_set(pool: Sequence[str]) -> RuleSet:
    """Every identity of the kit."""
    return RuleSet(STRESS, tuple(sorted(set(pool))))


def realistic_rule_sets(
    pool: Sequence[str], seeds: Sequence[int] = SEEDS, size: int = REALISTIC_SIZE
) -> list[RuleSet]:
    """One set of ``size`` identities per seed, drawn from the sorted pool with ``random.Random(seed)``."""
    names = sorted(set(pool))
    if len(names) < size:
        msg = f'the kit has {len(names)} identities, a realistic rule set needs {size}'
        raise ValueError(msg)
    return [
        RuleSet(REALISTIC, tuple(sorted(random.Random(seed).sample(names, size))), seed)
        for seed in seeds
    ]


def mark_excluded(photos: Sequence[Mapping[str, Any]], rule_set: RuleSet) -> list[dict[str, Any]]:
    """The manifest photos with ``excluded`` true exactly for the identities of ``rule_set``."""
    ruled = set(rule_set.identities)
    return [{**p, 'excluded': p.get('identity') in ruled} for p in photos]


def leak_plan(
    pin: Mapping[str, Any],
    start_index: int,
    taken: Callable[[int, int], str],
) -> list[dict[str, Any]]:
    """The leak set as manifest photos: one series per group (in identity, then day order), capture times
    from ``taken(series, slot)``. A file that sits in two groups is planned once, in its first group."""
    photos: list[dict[str, Any]] = []
    seen: set[str] = set()
    series = start_index
    for identity in sorted(pin['identities']):
        for group in sorted(pin['identities'][identity]['groups'], key=lambda g: g['day']):
            slot = 0
            for entry in group['files']:
                if entry['file'] in seen:
                    continue
                seen.add(entry['file'])
                photos.append(
                    {
                        'file': entry['file'],
                        'identity': identity,
                        'excluded': True,
                        'kind': 'leak',
                        'series': series,
                        'group': f'{identity} {group["day"]}',
                        'taken': taken(series, slot),
                        'licence': entry['licence'],
                        'sha256': entry['sha256'],
                    }
                )
                slot += 1
            if slot:
                series += 1
    return photos


def leak_counts(pin: Mapping[str, Any]) -> dict[str, Any]:
    """The pin's counts: identities, groups, files, unique files, and the per identity numbers."""
    per: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    total = 0
    groups = 0
    for identity, body in sorted(pin['identities'].items()):
        files = [f['file'] for g in body['groups'] for f in g['files']]
        groups += len(body['groups'])
        total += len(files)
        per[identity] = {
            'groups': len(body['groups']),
            'files': len(files),
            'unique_in_set': len(set(files) - seen),
        }
        seen |= set(files)
    return {
        'identities': len(per),
        'groups': groups,
        'files': total,
        'unique_files': len(seen),
        'per_identity': per,
    }
