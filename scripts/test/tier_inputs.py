"""The one reader of `tier_inputs.toml`: which tracked files each tier of `tiers.toml` depends on.

A tier depends on every tracked file but the areas its view ignores, so what the map does not know is an input: a path
in no area, or a tier without a row, never makes a run smaller. The file's header has the rules and the format.
"""

from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final


DEFAULT_INPUTS: Final = Path(__file__).resolve().parent / 'tier_inputs.toml'
DEFAULT_MAX_AGE_DAYS: Final = 14
_TIER_KEYS: Final = frozenset({'view', 'never', 'max_age_days'})


class InputsError(ValueError):
    """The file is not a valid input map."""


@dataclass(frozen=True)
class Area:
    name: str
    patterns: tuple[str, ...]

    def owns(self, path: str) -> bool:
        return any(
            path.startswith(p)
            if p.endswith('/')
            else fnmatch.fnmatchcase(path, p)
            if '*' in p
            else path == p
            for p in self.patterns
        )


@dataclass(frozen=True)
class TierRow:
    view: str = ''
    never: str = ''
    max_age_days: int = DEFAULT_MAX_AGE_DAYS


@dataclass
class InputMap:
    areas: list[Area]
    views: dict[str, frozenset[str]]
    tiers: dict[str, TierRow]
    _owners: dict[str, str | None] = field(default_factory=dict, repr=False)

    def area_of(self, path: str) -> str | None:
        """The first area that matches the path; None when it is unclassified."""
        if path not in self._owners:
            self._owners[path] = next((a.name for a in self.areas if a.owns(path)), None)
        return self._owners[path]

    def ignored(self, tier: str) -> frozenset[str]:
        row = self.tiers.get(tier)
        return self.views[row.view] if row and row.view else frozenset()

    def reads(self, tier: str, path: str) -> bool:
        area = self.area_of(path)
        return area is None or area not in self.ignored(tier)

    def never(self, tier: str) -> str:
        """Why no result of the tier is reused, or ''."""
        row = self.tiers.get(tier)
        return row.never if row else 'it has no row in tier_inputs.toml'

    def max_age_days(self, tier: str) -> int:
        return self.tiers[tier].max_age_days


def _strings(where: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise InputsError(f'{where}: must be a list of strings')
    return tuple(value)


def _row(name: str, raw: dict[str, Any], views: dict[str, frozenset[str]]) -> TierRow:
    if unknown := raw.keys() - _TIER_KEYS:
        raise InputsError(f'tier {name}: unknown keys {sorted(unknown)}')
    row = TierRow(**raw)
    if row.view and row.view not in views:
        raise InputsError(f'tier {name}: no view {row.view!r}')
    if 'never' in raw and not (isinstance(row.never, str) and row.never.strip()):
        raise InputsError(f'tier {name}: `never` needs its reason')
    if type(row.max_age_days) is not int or row.max_age_days < 1:
        raise InputsError(f'tier {name}: `max_age_days` is a number of days, 1 or more')
    return row


def load(path: Path = DEFAULT_INPUTS) -> InputMap:
    with path.open('rb') as handle:
        data = tomllib.load(handle)
    areas = [Area(n, _strings(f'area {n}', p)) for n, p in data.get('areas', {}).items()]
    if empty := [a.name for a in areas if not a.patterns]:
        raise InputsError(f'areas without a path: {empty}')
    names = {a.name for a in areas}
    views = {
        n: frozenset(_strings(f'view {n}', v.get('ignores'))) for n, v in data['views'].items()
    }
    for name, ignored in views.items():
        if unknown := ignored - names:
            raise InputsError(f'view {name}: no area {sorted(unknown)}')
    return InputMap(areas, views, {n: _row(n, raw, views) for n, raw in data['tiers'].items()})
