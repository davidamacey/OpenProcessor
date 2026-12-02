"""Terms of the public sets chapter 10 uses, and the guards built on them.

``manifests/ch10_terms.json`` is the record RQ0 writes after reading each source's terms page. A set whose
terms allow research use but not a shipped weight or threshold ("numbers only") is refused by
:func:`fitting_sets`; a set whose terms could not be read is not listed at all.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


TERMS_PATH = Path(__file__).resolve().parent / 'manifests' / 'ch10_terms.json'
MAY_FIT = 'may_fit'


class TermsError(RuntimeError):
    """A set was asked for a use its recorded terms do not allow."""


def load_terms(path: Path = TERMS_PATH) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    return {row['name']: row for row in data['sets']}


def fitting_sets(terms: dict[str, dict[str, Any]]) -> list[str]:
    """The sets a shipped weight or threshold may be fitted on, sorted by name."""
    return sorted(name for name, row in terms.items() if row.get('use') == MAY_FIT)


def require_fitting(terms: dict[str, dict[str, Any]], name: str) -> None:
    row = terms.get(name)
    if row is None:
        raise TermsError(f'{name}: no recorded terms, the set is not used')
    if row.get('use') != MAY_FIT:
        raise TermsError(f'{name}: terms allow numbers only, never a shipped weight or threshold')


def group_events(
    files: list[dict[str, Any]], *, min_photos: int
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Files keyed by (uploader, day): the event groups with at least ``min_photos`` files.

    A file with no uploader or no EXIF day belongs to no group. Two uploaders or two days are two groups."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        user, day = f.get('user') or '', f.get('day') or ''
        if user and day:
            groups[(user, day)].append(f)
    return {
        k: sorted(v, key=lambda f: f['title'])
        for k, v in sorted(groups.items())
        if len(v) >= min_photos
    }


def main() -> int:
    """``ch10_sets.py`` lists the sets a shipped value may be fitted on; ``--require NAME`` exits 1 for any other."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument('--require', metavar='NAME')
    a = ap.parse_args()
    terms = load_terms()
    if a.require:
        require_fitting(terms, a.require)
        return 0
    print('\n'.join(fitting_sets(terms)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
