"""Turn hold summaries into the comparison tables, split into publishable and private (plan 05 sections 5.4 to 5.6).

Input: one or more ``hold_summary_<hold id>.json`` files of ``run_hold`` (every hold is one stack bring-up, so the
holds are the restarts of Kalibera and Jones's multi-level design) and one accuracy file per group
(``--accuracy GROUP=FILE``; a row names its group, default ``photo``).

Per row and stack: the median of the pooled valid passes with its distribution-free interval and the quietness
spread of each hold (``stats``). Per pair of stacks: the paired block ratio with a bootstrap interval, only with at
least three blocks. A comparison exists only when the accuracy file has the PAIR and says it is equal work; a missing
file or pair is "accuracy missing", never a ratio (fail closed).

Privacy is an allowlist recomputed here from each row's labels (``rules.is_private``); the file's own ``private``
mark is not trusted. The publishable file holds only rows every one of whose facts is public, carries a whitelist of
the evidence, refuses any string that looks like a host name or a path, and holds no stack-B figure until the
licence record BL-1 is named (``--bl1-record``). Both files go under ``artifacts_local/`` only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import socket
from pathlib import Path
from typing import Any

from scripts.research.bench3 import paths, rules, stats


#: Evidence keys the publishable file keeps. Everything else (commands, hosts, paths, tool rows) stays private.
PUBLIC_EVIDENCE = (
    'driver',
    'cuda',
    'gpu_name',
    'gpu_sm',
    'image_digests',
    'commits',
    'models_manifest_sha256',
    'ptx_manifest_sha256',
    'trt_versions',
    'tuning',
)
_PATHLIKE = re.compile(
    r'(^|[\s"\'=:(])/[\w.-]+/|artifacts_local|\.claude|\.(?:arpa|lan|local|internal)\b'
)
DEFAULT_GROUP = 'photo'


class PrivacyLeakError(ValueError):
    """A publishable value that names a host or a path."""


def _scan(value: Any, where: str, host: str) -> None:
    if isinstance(value, str):
        if _PATHLIKE.search(value) or (host and host in value):
            raise PrivacyLeakError(
                f'{where}: a host name or path in a publishable value: {value[:60]!r}'
            )
    elif isinstance(value, dict):
        for k, v in value.items():
            _scan(k, f'{where}.{k}', host)
            _scan(v, f'{where}.{k}', host)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _scan(v, f'{where}[{i}]', host)


def public_evidence(evidence: dict[str, Any], host: str | None = None) -> dict[str, Any]:
    """The whitelisted evidence, checked for host names and paths (raises :class:`PrivacyLeakError`)."""
    kept = {k: evidence[k] for k in PUBLIC_EVIDENCE if k in evidence}
    _scan(kept, 'evidence', socket.gethostname() if host is None else host)
    return kept


def load_holds(files: list[Path]) -> dict[str, dict[str, Any]]:
    """Rows keyed by id, each with its labels and its holds; a row whose holds disagree on a label is an error."""
    rows: dict[str, dict[str, Any]] = {}
    for file in files:
        summary = json.loads(file.read_text())
        for row_id, row in summary['rows'].items():
            meta = {
                k: row.get(k, '')
                for k in ('kind', 'level', 'unit', 'set_name', 'reference', 'accuracy_group')
            }
            entry = rows.setdefault(row_id, {'meta': meta, 'holds': []})
            if entry['meta'] != meta:
                raise ValueError(
                    f'row {row_id}: the holds disagree on its labels: {entry["meta"]} and {meta}'
                )
            entry['holds'].append(
                {
                    'hold_id': summary['hold_id'],
                    'restart_id': summary.get('restart_id', summary['hold_id']),
                    'stacks': row['stacks'],
                }
            )
    return rows


def _pooled(
    holds: list[dict[str, Any]], stack: str
) -> tuple[list[float], dict[tuple[str, int], list[float]], list[str]]:
    values: list[float] = []
    blocks: dict[tuple[str, int], list[float]] = {}
    voids: list[str] = []
    for hold in holds:
        s = hold['stacks'].get(stack)
        if s is None:
            continue
        if s['void']:
            voids.append(f'{hold["hold_id"]}: {s["void"]}')
            continue
        for index, value in s['passes']:
            values.append(value)
            blocks.setdefault((hold['hold_id'], index // 6), []).append(value)
    return values, blocks, voids


def _stack_view(holds: list[dict[str, Any]], stack: str, private: bool) -> dict[str, Any] | None:
    values, _, voids = _pooled(holds, stack)
    if not any(stack in h['stacks'] for h in holds):
        return None
    view: dict[str, Any] = {
        'private': private,
        'holds': len([h for h in holds if stack in h['stacks']]),
        'restarts': len({h['restart_id'] for h in holds if stack in h['stacks']}),
        'void_holds': voids,
        'spreads': [
            h['stacks'][stack]['spread']
            for h in holds
            if stack in h['stacks'] and h['stacks'][stack]['spread'] is not None
        ],
    }
    if values:
        view.update(stats.median_interval(values))
    return view


def _accuracy_state(
    accuracy: dict[str, dict[str, Any]], group: str, x: str, y: str
) -> tuple[str, bool]:
    """('ok' | 'accuracy missing' | 'not equal work', pair is private) for the pair x over y."""
    pair = accuracy.get(group, {}).get('pairs', {}).get('-'.join(sorted((x, y))))
    if pair is None:
        return 'accuracy missing', True
    if not pair.get('equal_work'):
        return 'not equal work', bool(pair.get('private', True))
    return 'ok', bool(pair.get('private', True))


def _compare(
    x: str,
    y: str,
    row: dict[str, Any],
    accuracy: dict[str, dict[str, Any]],
    views: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    meta = row['meta']
    state, private = (
        ('ok', False)
        if meta['kind'] == 'accuracy'
        else _accuracy_state(accuracy, meta['accuracy_group'] or DEFAULT_GROUP, x, y)
    )
    if state != 'ok':
        return {'status': state, 'private': private}
    if any('median' not in views[s] for s in (x, y)):
        return {'status': 'void', 'private': private}
    _, bx, _ = _pooled(row['holds'], x)
    _, by, _ = _pooled(row['holds'], y)
    out = stats.paired_ratio(bx, by)
    out['private'] = private
    out['beyond_noise_rule'] = rules.differs(
        [v for vs in bx.values() for v in vs], [v for vs in by.values() for v in vs]
    )
    return out


def _row_view(row: dict[str, Any], accuracy: dict[str, dict[str, Any]]) -> dict[str, Any]:
    meta = row['meta']
    letters = sorted({s for h in row['holds'] for s in h['stacks']})
    private = {
        s: rules.is_private(
            kind=meta['kind'],
            level=meta['level'],
            stack=s,
            set_name=meta['set_name'],
            reference=meta['reference'],
        )
        for s in letters
    }
    views = {s: v for s in letters if (v := _stack_view(row['holds'], s, private[s])) is not None}
    comparisons = {}
    for y, x in itertools.combinations(letters, 2):
        c = _compare(x, y, row, accuracy, views)
        c['private'] = bool(c['private'] or private[x] or private[y])
        comparisons[f'{x}-{y}'] = c
    return {
        **{k: meta[k] for k in ('kind', 'level', 'unit', 'set_name')},
        'direction': 'higher_is_better'
        if stats.higher_is_better(meta['unit'])
        else 'lower_is_better',
        'stacks': views,
        'comparisons': comparisons,
    }


def _public_row(view: dict[str, Any], bl1: str | None) -> dict[str, Any]:
    """The publishable part of a row: nothing private, and no stack-B figure before BL-1."""
    stacks = {}
    withheld = 0
    for s, v in view['stacks'].items():
        if v['private'] or (s == 'B' and not bl1):
            withheld += 1
        else:
            stacks[s] = v
    comparisons = {}
    for key, c in view['comparisons'].items():
        x, y = key.split('-')
        if c['private'] or x not in stacks or y not in stacks:
            continue
        comparisons[key] = c
    return {**view, 'stacks': stacks, 'comparisons': comparisons, 'withheld': withheld}


def split(
    rows: dict[str, dict[str, Any]],
    accuracy: dict[str, dict[str, Any]],
    evidence: dict[str, Any],
    date: str,
    bl1: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(publishable, private) views of the pooled holds."""
    views = {row_id: _row_view(row, accuracy) for row_id, row in rows.items()}
    private = {'date': date, 'evidence': evidence, 'rows': views}
    public_rows = {k: _public_row(v, bl1) for k, v in views.items()}
    # only now is the evidence scanned: a leak refuses the publishable file, never silently drops it
    publishable = {
        'date': date,
        'evidence': public_evidence(evidence),
        'bl1_record': bl1 or 'pending: stack-B figures withheld',
        'rows': public_rows,
    }
    return publishable, private


def write_outputs(
    files: list[Path],
    accuracy: dict[str, dict[str, Any]],
    out: Path,
    bl1: str | None = None,
) -> None:
    out = paths.require_private_dir(out)
    first = json.loads(files[0].read_text())
    rows = load_holds(files)
    pub, priv = split(rows, accuracy, first.get('evidence', {}), first['date'], bl1)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'publishable.json').write_text(json.dumps(pub, indent=2) + '\n')
    (out / 'private.json').write_text(json.dumps(priv, indent=2) + '\n')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        '--summary', type=Path, nargs='+', required=True, help='hold_summary_<id>.json files'
    )
    ap.add_argument(
        '--accuracy',
        action='append',
        default=[],
        metavar='GROUP=FILE',
        help='accuracy_equal pair output',
    )
    ap.add_argument(
        '--bl1-record',
        default=None,
        help='the 02_sources section H anchor of the licence record BL-1',
    )
    ap.add_argument(
        '--out', type=Path, default=None, help='default: the folder of the first --summary'
    )
    args = ap.parse_args(argv)
    accuracy = {}
    for item in args.accuracy:
        group, _, file = item.partition('=')
        accuracy[group] = json.loads(Path(file).read_text())
    write_outputs(args.summary, accuracy, args.out or args.summary[0].parent, args.bl1_record)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
