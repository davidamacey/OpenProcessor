#!/usr/bin/env python3
"""One-off: move the sets' place keys to the keys the product serves now.

The sets (``sets/``) name a town by its place key, ``locality:<GeoNames id>``
(``src/domain/place_keys.py``). The snapshot behind ``vocabulary.json`` took its town keys from an older place
index; the product's gazetteer is GeoNames, so those keys match nothing the library serves. This script asks a
running stack, with read-only GETs, for the current key of every town in the vocabulary, by its name:

* ``GET /library/places?level=locality``: every town the library holds; the name (case and accents folded)
  must be listed under exactly one key (a name held twice is ambiguous, a name not held is missing);
* ``GET /library/search/understand?q=<name>``, the cross-check: where it reads the name as a town
  (the chip, or an alternative of it) it must give that same key. It reads some names as the region of the same
  name first ("Berlin" is the state, the town is its alternative).

A region or country of the vocabulary (``admin1:XX.code``, ``country:XX``) is checked the same way: the key
``understand`` serves for its exact name must be of the same level and country, and replaces the vocabulary's
(``Hokkaido`` was ``admin1:JP.01``, the ISO number; GeoNames' code, the product's, is ``admin1:JP.12``). A name
the product does not read as a place does not resolve.

A name that is ambiguous, missing or answered differently by the two routes stops the script (exit 2) before it
writes; ``--skip-unresolved`` goes on without those names and leaves their keys as they are. With
``--region-fallback`` a name that the library holds as no town takes instead the one region or country key the
understand route serves for it ("Prague" is ``admin1:CZ.52``: the library's photos of the city sit in
neighbourhood towns); the vocabulary entry's key and kind change to that level.

    OP_API_KEY=... rekey_places.py --project c10-und-w13               # print the old -> new table
    OP_API_KEY=... rekey_places.py --project c10-und-w13 --apply       # rewrite the keys in the set files

``--apply`` rewrites the place keys in the vocabulary and the four sentence and question set files; only the
key changes (and, for a region fallback, the vocabulary entry's kind). A locality key in those files that the vocabulary does not list stops it (exit 2). The key is read from
``OP_API_KEY`` and never printed. Exit codes: 0 done, 2 a name did not resolve, 3 the stack answered badly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.curation._project_worker_utils import curation_api_prefix, scoped_url


if TYPE_CHECKING:
    from collections.abc import Iterable


SETS = Path(__file__).parent / 'sets'
SET_FILES = (
    'vocabulary.json',
    'sentences_heldout.jsonl',
    'sentences_tune.jsonl',
    'questions_expected_heldout.jsonl',
    'questions_expected_tune.jsonl',
)
_PLACE_KEY = re.compile(
    r'(?:locality:\d+|admin1:[A-Z]{2}\.[A-Za-z0-9_-]+|country:[A-Z]{2})(?![\w.-])'
)
_CHIP_PREFIX = 'place:'
_REGION_LEVELS = ('admin1', 'country')
_TIMEOUT_SECONDS = 60
_PAGE = 100


class UnknownKeyError(Exception):
    """A set file holds a locality key the vocabulary does not list."""


class StackError(Exception):
    """The stack did not answer as the product's contract says."""


class Stack:
    """Read-only GETs on one project of a running stack."""

    def __init__(self, base: str, project: str, key: str) -> None:
        if not base.startswith(('http://', 'https://')):
            msg = f'--base must be an http or https URL, not {base!r}'
            raise ValueError(msg)
        self._root = scoped_url(
            base.rstrip('/'), curation_api_prefix(), urllib.parse.quote(project), ''
        )
        self._key = key

    def get(self, path: str, **query: str | int) -> dict[str, Any]:
        url = f'{self._root}{path}?{urllib.parse.urlencode(query)}'
        request = urllib.request.Request(
            url, headers={'Authorization': f'Bearer {self._key}'}, method='GET'
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as reply:  # nosec B310  scheme checked in __init__
                answer: dict[str, Any] = json.load(reply)
                return answer
        except (OSError, json.JSONDecodeError) as exc:
            msg = f'GET {path} failed: {type(exc).__name__}'
            raise StackError(msg) from exc


def held_towns(stack: Stack) -> dict[str, list[str]]:
    """Every town the library holds: name -> its keys (more than one key means the name is ambiguous)."""
    towns: dict[str, list[str]] = {}
    cursor: str | None = None
    while True:
        query: dict[str, str | int] = {'level': 'locality', 'limit': _PAGE}
        if cursor:
            query['cursor'] = cursor
        page = stack.get('/library/places', **query)
        for place in page['places']:
            towns.setdefault(place['name'], []).append(place['key'])
        cursor = page.get('next_cursor')
        if not cursor:
            return towns


def understood_keys(stack: Stack, name: str) -> set[str]:
    """The town keys the understand route gives the name typed alone: the chip's own when it is a town, and the
    towns it lists as other readings (it reads some names as the region of the same name first)."""
    chips = stack.get('/library/search/understand', q=name)['chips']
    found: set[str] = set()
    for chip in chips if len(chips) == 1 and chips[0]['kind'] == 'place' else []:
        for chip_id in (chip['chip_id'], *(alt['chip_id'] for alt in chip['alternatives'])):
            if chip_id.startswith(f'{_CHIP_PREFIX}locality:'):
                found.add(chip_id.removeprefix(_CHIP_PREFIX))
    return found


def served_region_key(stack: Stack, name: str) -> str | None:
    """The one region or country key the understand route serves for the name typed alone, ``None`` when it
    serves anything else (a town, a person, nothing) or lists another reading."""
    chips = stack.get('/library/search/understand', q=name)['chips']
    if len(chips) != 1 or chips[0]['kind'] != 'place' or chips[0]['alternatives']:
        return None
    key = chips[0]['chip_id'].removeprefix(_CHIP_PREFIX)
    return key if key.partition(':')[0] in _REGION_LEVELS else None


def served_region_keys(stack: Stack, name: str) -> list[str]:
    """Every region or country key the understand route offers for the name typed alone: its place chip and
    the chip's alternatives (a region whose name is also a held town comes second, town-first ranking)."""
    chips = stack.get('/library/search/understand', q=name)['chips']
    if len(chips) != 1 or chips[0]['kind'] != 'place':
        return []
    ids = [chips[0]['chip_id'], *(a['chip_id'] for a in chips[0]['alternatives'])]
    keys = [i.removeprefix(_CHIP_PREFIX) for i in ids]
    return [k for k in keys if k.partition(':')[0] in _REGION_LEVELS]


def fold(name: str) -> str:
    """A name without case and accents, so "Reykjavik" finds "Reykjavík"."""
    decomposed = unicodedata.normalize('NFKD', name)
    return ''.join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def resolve(
    stack: Stack, names: list[str], *, region_fallback: bool = False
) -> tuple[dict[str, str], list[str]]:
    """(name -> current key, one line per name that has none).

    The library's town list is the source: the name must be listed under exactly one key. The understand route
    is the cross-check: where it reads the name as a town, in the chip or in its alternatives, that key must be
    the listed one. With ``region_fallback``, a name the library lists under no town takes the one region or
    country key that the understand route serves for it (a region key tells the caller the name is no town)."""
    held: dict[str, list[str]] = {}
    for listed_name, listed_keys in held_towns(stack).items():
        held.setdefault(fold(listed_name), []).extend(listed_keys)
    keys: dict[str, str] = {}
    problems: list[str] = []
    for name in names:
        listed = held.get(fold(name), [])
        asked = understood_keys(stack, name)
        regional = served_region_key(stack, name) if region_fallback and not listed else None
        if regional:
            keys[name] = regional
        elif len(listed) != 1:
            problems.append(
                f'{name!r}: the library lists it under {len(listed)} keys {listed}; understand: {sorted(asked)}'
            )
        elif asked and listed[0] not in asked:
            problems.append(
                f'{name!r}: understand says {sorted(asked)}, the library lists {listed[0]}'
            )
        else:
            keys[name] = listed[0]
    return keys, problems


def vocabulary_places(sets: Path) -> list[dict[str, Any]]:
    """The places of the vocabulary: ``key``, ``kind`` (locality, admin1 or country), ``name``."""
    vocabulary = json.loads((sets / 'vocabulary.json').read_text(encoding='utf-8'))
    places: list[dict[str, Any]] = vocabulary['places']
    return places


def resolve_regions(
    stack: Stack, regions: Iterable[dict[str, Any]]
) -> tuple[dict[str, str], list[str]]:
    """(old key -> served key, one line per place that has none) for the vocabulary's regions and countries.

    The key the understand route offers for the exact name (its chip or an alternative) is the product's: exactly
    one must be of the same level and the same country as the vocabulary's (a stale code of the same region is the case this repairs; another
    country's region is a different reading and stops the script)."""
    keys: dict[str, str] = {}
    problems: list[str] = []
    for place in regions:
        old = place['key']
        served = served_region_keys(stack, place['name'])
        same = [k for k in served if k.partition('.')[0] == old.partition('.')[0]]
        if not served:
            problems.append(
                f'{place["name"]!r} ({old}): understand serves no {place["kind"]} for the name'
            )
        elif len(same) != 1:
            problems.append(
                f"{place['name']!r}: understand serves {served}, not one key of {old}'s level and country"
            )
        else:
            keys[old] = same[0]
    return keys, problems


def _as_regions(vocabulary: str, new_keys: Iterable[str]) -> str:
    """The vocabulary text with the ``kind`` of each region or country key (not a town) set to its level."""
    for key in new_keys:
        level = key.partition(':')[0]
        if level != 'locality':
            vocabulary = re.sub(
                rf'("key": "{re.escape(key)}",\s*"kind": ")locality(")',
                rf'\g<1>{level}\g<2>',
                vocabulary,
            )
    return vocabulary


def rewrite(sets: Path, mapping: dict[str, str], known: set[str]) -> dict[str, int]:
    """Replace each old key by its new key in the set files, in one pass (so a new key equal to another old key
    is not rewritten twice); a key in ``known`` but not in ``mapping`` is left as it is. A town the mapping gives
    a region or country key has its ``kind`` in the vocabulary changed to that level. Returns the number of
    replacements per file."""
    done: dict[str, int] = {}
    for name in SET_FILES:
        path = sets / name
        text = path.read_text(encoding='utf-8')
        unknown = sorted(set(_PLACE_KEY.findall(text)) - known)
        if unknown:
            msg = f'{name}: place keys the vocabulary does not list: {unknown}'
            raise UnknownKeyError(msg)
        changed, count = _PLACE_KEY.subn(lambda m: mapping.get(m.group(0), m.group(0)), text)
        if name == 'vocabulary.json':
            changed = _as_regions(changed, mapping.values())
        if changed != text:
            path.write_text(changed, encoding='utf-8')
        done[name] = count
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--project', required=True, help='the project of the stack whose library holds the towns'
    )
    parser.add_argument(
        '--base', default='http://127.0.0.1:5403', help='the API root (default: %(default)s)'
    )
    parser.add_argument(
        '--sets', type=Path, default=SETS, help='the sets folder (default: %(default)s)'
    )
    parser.add_argument(
        '--skip-unresolved',
        action='store_true',
        help='go on without the names that did not resolve (their keys stay)',
    )
    parser.add_argument(
        '--region-fallback',
        action='store_true',
        help='a name with no town of that name in the library takes the one region or country key the '
        'understand route serves for it (its key and kind change in the sets)',
    )
    parser.add_argument('--apply', action='store_true', help='rewrite the keys in the set files')
    args = parser.parse_args(argv)
    key = os.environ.get('OP_API_KEY', '')
    if not key:
        print('OP_API_KEY is not set', file=sys.stderr)
        return 3
    places = vocabulary_places(args.sets)
    towns = {p['name']: p['key'] for p in places if p['kind'] == 'locality'}
    regions = [p for p in places if p['kind'] != 'locality']
    try:
        stack = Stack(args.base, args.project, key)
        current, problems = resolve(stack, sorted(towns), region_fallback=args.region_fallback)
        moved = {towns[name]: new for name, new in current.items()}
        region_keys, region_problems = resolve_regions(stack, regions)
    except StackError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    moved.update(region_keys)
    problems += region_problems
    print('old key\tnew key\tname')
    for place in sorted(places, key=lambda p: p['key']):
        print(f'{place["key"]}\t{moved.get(place["key"], "UNRESOLVED")}\t{place["name"]}')
    if problems:
        print('not resolved:\n' + '\n'.join(problems), file=sys.stderr)
        if not args.skip_unresolved:
            return 2
    if args.apply:
        try:
            counts = rewrite(args.sets, moved, {p['key'] for p in places})
        except UnknownKeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f'rewrote {sum(counts.values())} keys: {counts}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
