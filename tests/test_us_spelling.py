"""User-visible text is US English; identifiers, wire names and stored values keep their spelling."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'codegen'))
import check_us_spelling as scan  # reason: the script is not a package

from src.db.queries.library_filter import FAMILIES


@pytest.mark.parametrize(
    ('path', 'before', 'after'),
    [
        ('a.ts', "const t = 'Add to Favourites';", "const t = 'Add to Favorites';"),
        ('a.ts', 'const t = `${n} labelled`;', 'const t = `${n} labeled`;'),
        ('a.svelte', '<p>Nothing recognised</p>', '<p>Nothing recognized</p>'),
        (
            'a.svelte',
            '<Button aria-label="Colour legend">x</Button>',
            '<Button aria-label="Color legend">x</Button>',
        ),
        ('a.py', "msg = 'the colours are shown'", "msg = 'the colors are shown'"),
        ('a.py', "msg = f'{n} photos were cancelled'", "msg = f'{n} photos were canceled'"),
        (
            'a.md',
            'Organise your photos; see `photo_colours`.',
            'Organize your photos; see `photo_colours`.',
        ),
        (
            'a.md',
            'Set `colour`, read [the analyse route](/analyse).',
            'Set `colour`, read [the analyze route](/analyse).',
        ),
        (
            'Localizable.xcstrings',
            '{"Favourites": {"stringUnit": {"value": "No favourites yet"}}}',
            '{"Favorites": {"stringUnit": {"value": "No favorites yet"}}}',
        ),
        (
            'strings.xml',
            '<string name="favourite_badge">Favourite</string><!-- favourite -->',
            '<string name="favourite_badge">Favorite</string><!-- favourite -->',
        ),
    ],
)
def test_prose_is_rewritten(path: str, before: str, after: str) -> None:
    assert scan.fixed_text(path, before) == after


@pytest.mark.parametrize(
    ('path', 'text'),
    [
        ('a.ts', "const kind = 'colour';"),
        ('a.ts', "params.append('favourite', 'cancelled');"),
        ('a.ts', 'const url = `/library/albums/favourites`;'),
        ('a.ts', 'const colourStore = neighbourId(analyseRoute);'),
        ('a.ts', "const q = 'colour:red';"),
        ('a.svelte', '<div data-testid="colour-chip" class="grey favourite"></div>'),
        ('a.svelte', '<script>let cancelling = $state(false);</script>'),
        ('a.py', "STATE = 'CANCELLED'"),
        ('a.py', "sql = 'SELECT colour FROM photo_colours WHERE x'"),
        ('a.py', "msg = 'licence is one of own'  # uk-ok: names the field"),
        ('a.md', '```\nOP_ACCEPT_DEEPSTREAM_LICENCE=1\n```'),
    ],
)
def test_identifiers_are_kept(path: str, text: str) -> None:
    assert scan.fixed_text(path, text) == text


@pytest.mark.parametrize(
    ('path', 'before', 'after'),
    [
        (
            'a.py',
            "# colours\nm = f'''\nthe colours\n'''\n",
            "# colours\nm = f'''\nthe colors\n'''\n",
        ),
        ('a.py', "m = 'shown: \\\nthe colours'\n", "m = 'shown: \\\nthe colors'\n"),
        ('a.py', "m = f(colour, 'it\\'s grey')\n", "m = f(colour, 'it\\'s gray')\n"),
        ('a.py', "m = f'{d['a']} is grey'\n", "m = f'{d['a']} is gray'\n"),
        ('src/routers/a.py', '"""A.\n\nThe colours.\n"""\n', '"""A.\n\nThe colors.\n"""\n'),
        ('a.md', 'A\u0130 machine-labelled crop.', 'A\u0130 machine-labeled crop.'),
    ],
)
def test_a_word_the_quick_check_could_miss_is_rewritten(path: str, before: str, after: str) -> None:
    """A string over several lines, one after a name or an escaped quote, one in an f-string that holds its own
    quotes, a docstring that is read, a text whose lower case is longer, a compound."""
    assert scan.fixed_text(path, before) == after


PARTS = 4  # one scan of the whole tree is 25 s of CPU, too near the unit budget on a loaded host


@pytest.mark.parametrize('part', range(PARTS))
def test_the_tree_has_no_uk_spelling_in_user_visible_text(part: int) -> None:
    files = scan.tracked_files()[part::PARTS]
    assert files
    assert scan.findings(files) == []


def test_the_phone_apps_string_catalogs_are_scanned() -> None:
    files = scan.tracked_files()
    assert 'phone/ios/Cropwright/Localizable.xcstrings' in files
    assert 'phone/android/app/src/main/res/values/strings.xml' in files


def test_the_label_of_a_library_rule_field_is_us_english() -> None:
    """The scan skips ``src/db``, where these served labels are written."""
    labels = [f'{r.label!r}' for fam in FAMILIES.values() for r in fam.rule_fields]
    assert [text for text in labels if scan.fixed_text('a.py', text) != text] == []
