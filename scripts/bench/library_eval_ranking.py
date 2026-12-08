#!/usr/bin/env python3
"""Evaluation of the ranking that learns (lane L-M5): four scripted tastes decide memories, the library fits.

    python -I scripts/bench/library_eval_ranking.py --project <slug> [--api http://localhost:4603] [--seed 0]

Needs the memories test library of ``library_eval_memories.py`` with its catalogue built (at least
``MIN_MEMORIES`` memories). Each taste saves or dismisses ``DECISIONS`` memories through the product's own
``PATCH {L}/memories/{memory_id}``, then starts the fit (``POST {L}/memories_ranking/fit``) and reads the status
(``GET {L}/memories_ranking``). Every taste runs on a clean slate: the states it set are put back to ``suggested``
and the ranking is reset through its route before the next one.

The tastes read the terms the build stored (``Memory.score_terms``, numbers only), so they decide by what the ranking
learns from:

* ``trips_and_people``: saves the trips and person memories, dismisses every other kind.
* ``occasions``: saves a memory whose occasion term is above zero.
* ``quality``: saves the half with the best quality term.
* ``coin``: saves at random.

Each of the first three has 10 percent of its choices flipped. The product offers a fit from a gain of
``rules.MIN_GAIN`` (0.03); this gate asks for the stricter ``MIN_GAIN_GATE`` (0.05) on a scripted taste. They differ
on purpose. Prints one row per taste: the verdict, both AUCs, the gain and the Hanley-McNeil 95 percent interval of
the fitted AUC on the held-out choices. Exit 0 when every bar holds, 1 when one fails, 8 when a precondition is
missing (the library has fewer than ``MIN_MEMORIES`` memories, or the fit never ran).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _eval_api as ea
from scripts.lib import api_auth
from src.domain.memory_ranking import HELDOUT_SHARE


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DECISIONS: Final = 120
MIN_MEMORIES: Final = 150
FLIP: Final = 0.10
MIN_GAIN_GATE: Final = 0.05
"""The held-out gain a scripted taste must show. The product's own offer line is ``rules.MIN_GAIN``."""
FIT_TIMEOUT: Final = 600.0
Z95: Final = 1.96
BARS: Final = {
    'trips_and_people': 'offered, gain >= MIN_GAIN_GATE',
    'occasions': 'offered, gain >= MIN_GAIN_GATE',
    'quality': 'offered, gain >= MIN_GAIN_GATE',
    'coin': 'not offered',
}
"""The registered bars, by taste."""
TASTES: Final = tuple(BARS)
RANKING = '/library/memories_ranking'


@dataclass(frozen=True)
class Memory:
    """What a taste reads of a memory: its wire id, kind, revision and stored terms."""

    memory_id: str
    kind: str
    revision: int
    terms: dict[str, float]


def trips_and_people(m: Memory, _rnd: random.Random) -> bool:
    return m.kind in {'trip', 'person'}


def occasions(m: Memory, _rnd: random.Random) -> bool:
    return m.terms['occasion'] > 0


def coin(_m: Memory, rnd: random.Random) -> bool:
    return rnd.random() < 0.5


def choices(taste: str, memories: Sequence[Memory], seed: int) -> list[tuple[Memory, bool]]:
    """``DECISIONS`` memories drawn by ``seed`` and what the taste does with each (``True`` saves). The same
    taste and seed always give the same list; a taste other than ``coin`` flips :data:`FLIP` of its choices."""
    rnd = random.Random(f'{taste}:{seed}')
    drawn = rnd.sample(sorted(memories, key=lambda m: m.memory_id), min(DECISIONS, len(memories)))
    best = {
        m.memory_id
        for m in sorted(drawn, key=lambda m: (-m.terms['quality'], m.memory_id))[: len(drawn) // 2]
    }
    deciders: dict[str, Callable[[Memory, random.Random], bool]] = {
        'trips_and_people': trips_and_people,
        'occasions': occasions,
        'quality': lambda m, _r: m.memory_id in best,
        'coin': coin,
    }
    decide = deciders[taste]
    out = []
    for m in drawn:
        saved = decide(m, rnd)
        if taste != 'coin' and rnd.random() < FLIP:
            saved = not saved
        out.append((m, saved))
    return out


def hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """The 95 percent interval of an AUC from the class sizes (Hanley and McNeil, Radiology 1982), clipped to
    0..1; ``(0, 1)`` when a class is empty."""
    if n_pos == 0 or n_neg == 0:
        return (0.0, 1.0)
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    variance = (
        auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)
    ) / (n_pos * n_neg)
    half = Z95 * math.sqrt(max(variance, 0.0))
    return (max(0.0, auc - half), min(1.0, auc + half))


def held_out_classes(decided: Sequence[bool]) -> tuple[int, int]:
    """``(saved, dismissed)`` among the newest :data:`HELDOUT_SHARE` of the choices, in the order they were
    made (the product splits by the time of the decision)."""
    held = decided[len(decided) - round(len(decided) * HELDOUT_SHARE) :]
    return sum(held), len(held) - sum(held)


def verdict_row(taste: str, status: dict[str, Any], decided: Sequence[bool]) -> dict[str, Any]:
    """One taste against its bar."""
    state, fitted, default = status['state'], status['auc_fitted'], status['auc_default']
    gain = None if fitted is None or default is None else fitted - default
    if taste == 'coin':
        passed = state != 'offered'
    else:
        passed = state == 'offered' and gain is not None and gain >= MIN_GAIN_GATE
    pos, neg = held_out_classes(decided)
    return {
        'taste': taste,
        'bar': BARS[taste],
        'state': state,
        'auc_default': default,
        'auc_fitted': fitted,
        'gain': gain,
        'interval95': None if fitted is None else hanley_mcneil(fitted, pos, neg),
        'n_decisions': status['n_decisions'],
        'verdict': 'pass' if passed else 'fail',
    }


def memories_of(api: ea.Api) -> list[Memory]:
    """Every ready memory with its revision and stored terms."""
    found = []
    for card in ea.paged(api, '/library/memories', 'memories'):
        detail = api.get(f'/library/memories/{card["memory_id"]}')
        if detail.get('score_terms') is None:
            continue
        found.append(
            Memory(card['memory_id'], card['kind'], detail['revision'], detail['score_terms'])
        )
    return found


def set_state(api: Any, memory: Memory, state: str) -> int:
    """Save, dismiss or put back one memory; the memory's new revision."""
    done = api.patch(
        f'/library/memories/{memory.memory_id}',
        {'state': state, 'expected_revision': memory.revision},
    )
    return int(done['revision'])


def run_taste(api: Any, taste: str, memories: Sequence[Memory], seed: int) -> dict[str, Any]:
    """Decide, fit, read the status, put every state back and reset the ranking."""
    made = choices(taste, memories, seed)
    revisions: dict[str, int] = {}
    for m, saved in made:
        revisions[m.memory_id] = set_state(api, m, 'saved' if saved else 'dismissed')
    ref = ea.post_when_free(api, f'{RANKING}/fit', {}, FIT_TIMEOUT)
    ended = ea.wait_job(api, ref['id'], FIT_TIMEOUT)
    if ended != 'completed':
        ea.refuse(f'the fit of the taste {taste} ended {ended}')
    status = api.get(RANKING)
    row = verdict_row(taste, status, [saved for _m, saved in made])
    for m, _saved in made:
        set_state(api, Memory(m.memory_id, m.kind, revisions[m.memory_id], m.terms), 'suggested')
    api.patch(RANKING, {'state': 'off', 'reset': True})
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--project', required=True)
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    api = ea.HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    memories = memories_of(api)
    if len(memories) < MIN_MEMORIES:
        ea.refuse(f'{len(memories)} memories with stored terms; the tastes need {MIN_MEMORIES}')
    rows = [run_taste(api, taste, memories, args.seed) for taste in TASTES]
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    return ea.exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
