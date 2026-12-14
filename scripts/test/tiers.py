#!/usr/bin/env python3
"""The one reader of the tier list (`tiers.toml` in this folder): every runner and checker asks this module.

`tiers.toml` has one `[[tier]]` table per tier (schema: plan 20, section 3, G6):

    name, kind, select, paths, round, ci, needs, junit, covers_hooks

`round` names the `round.sh` track that runs the tier, `ci` the `workflow#job` that does, and either may be
`"none: <reason>"`, but not both. `select = "pyproject"` means the `-m` expression of the pytest `addopts`
in `pyproject.toml`, so no runner copies that expression.

    tiers.py list [--round] [--kind KIND]      tier names, one per line
    tiers.py get NAME FIELD                    one field (lists are one item per line)
    tiers.py marker NAME                       the pytest `-m` expression of a pytest tier

Library use: `load(path)` returns `Tier` objects, `marker_expression(tier)` resolves `select`.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final


ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_TIERS: Final = ROOT / 'scripts' / 'test' / 'tiers.toml'
KINDS: Final = frozenset(
    {'pytest', 'nextest', 'ctest', 'vitest', 'playwright', 'xcode', 'gradle', 'script'}
)
REQUIRED: Final = ('name', 'kind', 'select', 'round', 'ci', 'junit')


class TiersError(ValueError):
    """The file is not a valid tier list."""


@dataclass(frozen=True)
class Tier:
    name: str
    kind: str
    select: str
    round: str
    ci: str
    junit: str
    paths: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    covers_hooks: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def in_round(self) -> bool:
        return not self.round.startswith('none')


def _none_has_reason(tier: str, key: str, value: str) -> None:
    if value.startswith('none') and not (
        value.startswith('none:') and value.removeprefix('none:').strip()
    ):
        raise TiersError(f'tier {tier}: `{key}` must be "none: <reason>" with a reason')


def _tier(raw: dict[str, Any], position: int) -> Tier:
    name = raw.get('name', f'#{position}')
    missing = [key for key in REQUIRED if not isinstance(raw.get(key), str) or not raw[key].strip()]
    if missing:
        raise TiersError(f'tier {name}: missing {", ".join(missing)}')
    if raw['kind'] not in KINDS:
        raise TiersError(f'tier {name}: kind {raw["kind"]!r} is none of {sorted(KINDS)}')
    for key in ('round', 'ci'):
        _none_has_reason(name, key, raw[key])
    if raw['round'].startswith('none') and raw['ci'].startswith('none'):
        raise TiersError(f'tier {name}: neither a round track nor a CI job runs it')
    lists: dict[str, tuple[str, ...]] = {}
    for key in ('paths', 'needs', 'covers_hooks'):
        value = raw.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise TiersError(f'tier {name}: `{key}` must be a list of strings')
        lists[key] = tuple(value)
    known = {*REQUIRED, *lists}
    return Tier(
        name=raw['name'],
        kind=raw['kind'],
        select=raw['select'],
        round=raw['round'],
        ci=raw['ci'],
        junit=raw['junit'],
        paths=lists['paths'],
        needs=lists['needs'],
        covers_hooks=lists['covers_hooks'],
        extra={k: v for k, v in raw.items() if k not in known},
    )


def load(path: Path = DEFAULT_TIERS) -> list[Tier]:
    """Every tier of the file, validated; names are unique."""
    with path.open('rb') as handle:
        data = tomllib.load(handle)
    tiers = [_tier(raw, i) for i, raw in enumerate(data.get('tier', []), 1)]
    if not tiers:
        raise TiersError(f'{path}: no [[tier]] table')
    names = [t.name for t in tiers]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise TiersError(f'{path}: tier names used twice: {duplicates}')
    return tiers


def pyproject_marker_expression(pyproject: Path = ROOT / 'pyproject.toml') -> str:
    """The `-m` expression of the pytest `addopts` in `pyproject.toml`."""
    with pyproject.open('rb') as handle:
        addopts = tomllib.load(handle)['tool']['pytest']['ini_options']['addopts']
    if '-m' not in addopts or addopts.index('-m') + 1 >= len(addopts):
        raise TiersError(f'{pyproject}: pytest addopts carry no -m expression')
    return str(addopts[addopts.index('-m') + 1])


def marker_expression(tier: Tier, pyproject: Path = ROOT / 'pyproject.toml') -> str:
    """The `-m` expression a pytest tier runs with."""
    if tier.kind != 'pytest':
        raise TiersError(f'tier {tier.name}: only a pytest tier has a -m expression')
    return pyproject_marker_expression(pyproject) if tier.select == 'pyproject' else tier.select


def _find(tiers: list[Tier], name: str) -> Tier:
    for tier in tiers:
        if tier.name == name:
            return tier
    raise TiersError(f'no tier named {name}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--tiers', type=Path, default=DEFAULT_TIERS)
    parser.add_argument('--pyproject', type=Path, default=ROOT / 'pyproject.toml')
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list')
    listing.add_argument('--round', action='store_true', help='only tiers a round track runs')
    listing.add_argument('--kind')
    getting = sub.add_parser('get')
    getting.add_argument('name')
    getting.add_argument('field')
    marker = sub.add_parser('marker')
    marker.add_argument('name')
    args = parser.parse_args(argv)
    try:
        tiers = load(args.tiers)
        if args.command == 'list':
            chosen = [
                t for t in tiers if (t.in_round or not args.round) and (args.kind in (None, t.kind))
            ]
            sys.stdout.write(''.join(f'{t.name}\n' for t in chosen))
        elif args.command == 'get':
            value = getattr(_find(tiers, args.name), args.field, None)
            if value is None:
                raise TiersError(f'no field {args.field}')
            for item in value if isinstance(value, tuple) else [value]:
                sys.stdout.write(f'{item}\n')
        else:
            sys.stdout.write(marker_expression(_find(tiers, args.name), args.pyproject) + '\n')
    except (OSError, TiersError, tomllib.TOMLDecodeError) as exc:
        sys.stderr.write(f'tiers: {exc}\n')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
