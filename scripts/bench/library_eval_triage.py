#!/usr/bin/env python3
"""Top-pick agreement of the library's stacks with a person's own choice (phase P2b, lane L-B3's bar).

    python -I scripts/bench/library_eval_triage.py --project <slug> --truth <truth.jsonl> \
        [--api http://localhost:4603] [--max-stacks 20000]

The truth file has one group per line: ``{"photos": [<file name>, ...], "best": <file name>}``. The
script finds the stack the product made of each group (``GET {L}/stacks``, ``GET {L}/stacks/{group_id}``),
compares the stack's ``top_image_id`` with the best photo and scores the groups the product stacked. A
group the product did not stack counts as a miss and is also counted apart. Counts and rates only.

Registered before any score (never moved). The rate and its one-sided 95 % Clopper-Pearson lower bound
must both pass, on at least ``MIN_SERIES`` series. No public set holds people's best picks, so the
registered size cannot be measured today: without ``--truth`` the bar prints "not measured (no truth
set)" and does not fail.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import HttpApi, Reader, exit_code
from scripts.bench._eval_stats import rate
from scripts.lib import api_auth


TOP_AGREEMENT = 0.60  # point estimate
TOP_AGREEMENT_LOWER = 0.56  # one-sided 95 % Clopper-Pearson lower bound
MIN_SERIES = 500  # groups scored; fewer stops the run (exit 3)
PAGE_LIMIT = 100


def read_truth(path: Path) -> list[dict[str, Any]]:
    groups = [
        json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()
    ]
    for g in groups:
        if g['best'] not in g['photos']:
            raise SystemExit('a truth group names a best photo that is not one of its photos')
    return groups


def stack_ids(api: Reader, max_stacks: int) -> list[str]:
    """Group ids of the product's stacks, paged by the served cursor, at most ``max_stacks``."""
    ids: list[str] = []
    cursor: str | None = None
    while len(ids) < max_stacks:
        params: dict[str, Any] = {'limit': PAGE_LIMIT}
        if cursor:
            params['cursor'] = cursor
        page = api.get('/library/stacks', **params)
        ids += [s['group_id'] for s in page['stacks']]
        cursor = page.get('next_cursor')
        if not cursor:
            break
    return ids[:max_stacks]


def index_stacks(api: Reader, max_stacks: int, wanted: set[str]) -> dict[str, tuple[str, str]]:
    """File name -> (group id, file name of the stack's top), for the wanted files the stacks hold."""
    names: dict[str, str] = {}

    def file_name(image_id: str) -> str:
        if image_id not in names:
            names[image_id] = api.get(f'/library/photos/{image_id}')['file_name']
        return names[image_id]

    found: dict[str, tuple[str, str]] = {}
    for group_id in stack_ids(api, max_stacks):
        stack = api.get(f'/library/stacks/{group_id}')
        top = file_name(stack['top_image_id'])
        for member in stack['members']:
            name = file_name(member['image_id'])
            if name in wanted:
                found[name] = (group_id, top)
    return found


def score(groups: list[dict[str, Any]], found: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """Agreement over the groups the product stacked; a group with none of its photos in a stack is a miss."""
    agree = unstacked = 0
    for g in groups:
        stacks = [found[p] for p in g['photos'] if p in found]
        if not stacks:
            unstacked += 1
            continue
        group_id = max({s[0] for s in stacks}, key=lambda x: sum(s[0] == x for s in stacks))
        top = next(s[1] for s in stacks if s[0] == group_id)
        agree += top == g['best']
    row = rate(agree, len(groups))
    ok = (
        len(groups) >= MIN_SERIES
        and row['rate'] >= TOP_AGREEMENT
        and row['lower95'] >= TOP_AGREEMENT_LOWER
    )
    row['verdict'] = 'too_few' if len(groups) < MIN_SERIES else ('pass' if ok else 'fail')
    row['bar'] = 'top_pick_agreement'
    row['groups_not_stacked'] = unstacked
    return row


def main(argv: list[str] | None = None, api: Reader | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--project', required=True)
    ap.add_argument('--truth', type=Path)
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--max-stacks', type=int, default=20_000)
    args = ap.parse_args(argv)
    if args.truth is None:
        print('top_pick_agreement: not measured (no truth set)')
        return 0
    groups = read_truth(args.truth)
    client = api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    wanted = {p for g in groups for p in g['photos']}
    row = score(groups, index_stacks(client, args.max_stacks, wanted))
    print(
        f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
        f'lower95 {row["lower95"]:.4f}, not stacked {row["groups_not_stacked"]})'
    )
    return exit_code([row])


if __name__ == '__main__':
    sys.exit(main())
