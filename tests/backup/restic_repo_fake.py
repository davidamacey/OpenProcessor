#!/usr/bin/env python3
"""A stand-in for restic that keeps a repository's snapshots, for retention: what ``fake_restic.py`` cannot do.

``RESTIC_REPOSITORY`` is a folder with ``state.json`` (``snapshots``, each with ``data``, and the stored ``blobs``).
It follows https://restic.readthedocs.io/en/stable/060_forget.html for what the client asks: ``--group-by``,
``--tag``, the daily, weekly and monthly keep rules (the newest snapshot of each period, per group), removal by
id, and ``prune`` dropping the data no snapshot holds. It reads only the standard library.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path


PERIODS = {
    '--keep-daily': lambda t: t.date(),
    '--keep-weekly': lambda t: tuple(t.isocalendar())[:2],
    '--keep-monthly': lambda t: (t.year, t.month),
}
VALUED = {'--host', '--tag', '--group-by', '--max-unused', *PERIODS}


def parse(argv: list[str]) -> tuple[dict[str, str], set[str], list[str]]:
    values: dict[str, str] = {}
    flags: set[str] = set()
    ids: list[str] = []
    rest = iter(argv)
    for arg in rest:
        if arg in VALUED:
            values[arg] = next(rest)
        elif arg.startswith('--'):
            flags.add(arg)
        else:
            ids.append(arg)
    return values, flags, ids


def prune(state: dict) -> None:
    state['blobs'] = sorted({b for s in state['snapshots'] for b in s['data']})


def removed_by_policy(snapshots: list[dict], values: dict[str, str]) -> list[dict]:
    wanted = set(values['--tag'].split(',')) if '--tag' in values else set()
    fields = [f for f in values.get('--group-by', 'host,paths').split(',') if f]
    groups: dict[str, list[dict]] = {}
    for snapshot in snapshots:
        if wanted <= set(snapshot['tags']):
            key = json.dumps([snapshot['hostname' if f == 'host' else f] for f in fields])
            groups.setdefault(key, []).append(snapshot)
    removed: list[dict] = []
    for group in groups.values():
        newest = sorted(group, key=lambda s: s['time'], reverse=True)
        kept: set[str] = set()
        for flag, period in PERIODS.items():
            seen: list[object] = []
            for snapshot in newest:
                found = period(dt.datetime.fromisoformat(snapshot['time']))
                if found not in seen and len(seen) < int(values.get(flag, 0)):
                    seen.append(found)
                    kept.add(snapshot['id'])
        removed += [s for s in newest if s['id'] not in kept]
    return removed


def main() -> int:
    repo = Path(os.environ['RESTIC_REPOSITORY'])
    path = repo / 'state.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    command, argv = sys.argv[1], sys.argv[2:]
    values, flags, ids = parse(argv)
    with (repo / 'calls.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps({'argv': sys.argv[1:]}) + '\n')
    if command == 'snapshots':
        print(json.dumps(state['snapshots']))
    elif command == 'forget':
        if ids:
            if set(ids) - {s['id'] for s in state['snapshots']}:
                return 1
            gone = [s for s in state['snapshots'] if s['id'] in ids]
        else:
            gone = removed_by_policy(state['snapshots'], values)
            print(json.dumps([{'keep': [], 'remove': [{'id': s['id']} for s in gone]}]))
        state['snapshots'] = [s for s in state['snapshots'] if s not in gone]
        if '--prune' in flags and gone:
            prune(state)
    elif command == 'prune':
        prune(state)
    elif command != 'unlock':
        return 1
    path.write_text(json.dumps(state), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
