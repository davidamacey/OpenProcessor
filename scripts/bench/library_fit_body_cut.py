#!/usr/bin/env python3
"""Fit the cut of the body link (lane L-B5): the cosine two same-event body crops must reach to count as one person.

    .venv/bin/python -I scripts/bench/library_fit_body_cut.py --project <slug> [--max-events 5000]

Reads one library, writes nothing. The labels are the library's own faces: a person-class box that holds
exactly one face with an assigned or confirmed person is a labelled body, and in every event each pair of
labelled bodies is one pair, same person or different persons. The cut is the lowest cosine on the grid at
which different persons' pairs stay within :data:`PAIR_FALSE_MAX` (point estimate) and
:data:`PAIR_FALSE_UPPER` (one-sided 95 % Clopper-Pearson bound), both lower than the lane's bar (false
candidates at most 1 in 10) because a candidate takes the best of several anchors. Run it on a library
other than the one the lane is scored on, or on its real events, never on the seeded test identities (their
events hold one identity each, so they add no different-person pair). Only counts and rates are printed.

The printout's ``crop_model`` and ``cut`` become one line of ``BODY_CUTS`` in
``src/domain/exclusion_body_link.py``. Exit 0 fitted, 2 no cosine meets the bound, 3 too few pairs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_stats import rate
from src.config.project_context import current_project_id
from src.db.repos import exclusion_body_link as repo
from src.db.repos.vector_stream import read_vectors_by_keys
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces.resolve import embedding_space
from src.services.projects.script_binding import abind_script_project, add_project_argument


CUT_GRID = tuple(round(0.50 + 0.01 * i, 2) for i in range(50))
PAIR_FALSE_MAX = 0.02
PAIR_FALSE_UPPER = 0.04
MIN_DIFFERENT_PAIRS = 2_000
MIN_SAME_PAIRS = 200
BOXES_PER_EVENT = 200
"""The most labelled boxes of one event that are paired (the first by item key)."""
EVENTS_PER_PAGE = 50
EXIT_NO_FIT, EXIT_TOO_FEW = 2, 3


def pair_cosines(vectors: np.ndarray, persons: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """The cosines of every pair of the rows of unit ``vectors``: ``(same person, different persons)``."""
    cosine = vectors @ vectors.T
    who = np.asarray(persons)
    upper = np.triu(np.ones(cosine.shape, bool), k=1)
    same = who[:, None] == who[None, :]
    return cosine[upper & same], cosine[upper & ~same]


def fit_cut(same: np.ndarray, different: np.ndarray) -> tuple[dict[str, Any], int]:
    """The cut from the two pair lists, and the exit code."""
    result: dict[str, Any] = {'pairs_same': len(same), 'pairs_different': len(different)}
    if len(different) < MIN_DIFFERENT_PAIRS or len(same) < MIN_SAME_PAIRS:
        result['verdict'] = (
            f'too few pairs (need {MIN_DIFFERENT_PAIRS} of different persons and {MIN_SAME_PAIRS} of one)'
        )
        return result, EXIT_TOO_FEW
    for cut in CUT_GRID:
        false = rate(int((different >= cut).sum()), len(different))
        if false['rate'] <= PAIR_FALSE_MAX and false['upper95'] <= PAIR_FALSE_UPPER:
            result.update(
                {
                    'cut': cut,
                    'different_pairs_at_cut': false,
                    'same_pairs_at_cut': rate(int((same >= cut).sum()), len(same)),
                    'verdict': 'fitted',
                }
            )
            return result, 0
    result['verdict'] = 'no cosine on the grid keeps different persons within the bound'
    return result, EXIT_NO_FIT


async def collect(max_events: int) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Every event's pair cosines: ``(same, different, crop model, events read)``."""
    project = current_project_id()
    space = await embedding_space(Target.ITEM)
    same: list[np.ndarray] = []
    different: list[np.ndarray] = []
    after: int | None = 0
    events = 0
    while after is not None and events < max_events:
        async with async_session_factory()() as session, project_tx(session, project):
            rows, last = await repo.labelled_boxes(
                session, project, after=after, events=EVENTS_PER_PAGE
            )
            vectors = await read_vectors_by_keys(
                session,
                project,
                table=space.vector_table,
                dim=space.dim,
                keys=[item for _event, item, _person in rows],
            )
        for _event, group in groupby(rows, key=lambda r: r[0]):
            labelled = [r for r in group if r[1] in vectors][:BOXES_PER_EVENT]
            if len({person for _e, _i, person in labelled}) < 2:
                continue
            matrix = np.stack([vectors[item] for _e, item, _p in labelled]).astype(np.float32)
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
            s, d = pair_cosines(matrix, [person for _e, _i, person in labelled])
            same.append(s)
            different.append(d)
        events += EVENTS_PER_PAGE if last is not None else 0
        after = last
    empty = np.empty(0, np.float32)
    return (
        np.concatenate(same) if same else empty,
        np.concatenate(different) if different else empty,
        space.model_key,
        events,
    )


async def run(args: argparse.Namespace) -> int:
    await abind_script_project(args.project)
    same, different, model, events = await collect(args.max_events)
    result, code = fit_cut(same, different)
    print(
        json.dumps({'crop_model': model, 'events_paged': events, **result}, indent=1, default=float)
    )
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_project_argument(ap)
    ap.add_argument('--max-events', type=int, default=5_000)
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == '__main__':
    sys.exit(main())
