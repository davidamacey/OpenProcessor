"""Where the blue/purple border of the ``lch3`` naming model belongs, measured on named colours.

Two published lists of colour names, each a colour a person (or the CSS working group) calls blue or
purple, are named by the model and the confusions counted:

* the CSS Color 4 named colours (https://www.w3.org/TR/css-color-4/#named-colors, as ``PIL.ImageColor``
  ships them): the blue family and the purple family, listed below by name;
* the xkcd colour survey (Randall Munroe, 2010, CC0, https://xkcd.com/color/rgb.txt): the names of 140,000
  participants' answers to "what do you call this colour" for 949 colours. Only the clear terms are kept: a
  name whose words are lightness or intensity modifiers and exactly one of ``blue`` or ``purple``
  ("dark blue", "royal blue", "bright purple"; not "blue/purple", "greyish blue", "purple pink").

A colour is named the way the engine names a pixel: the 8-bit sRGB value falls in its cell of the 64-level
table (``frame_engine_colour_goldens.lch3_classes``). The tool prints, for a range of borders (``purple_from``)
and of the dark-violet rule (``purple_min_l``, ``violet_split``), how many blue terms are named purple and how
many purple terms are named blue.

Usage:
    .venv/bin/python scripts/research/colour_names/border_evidence.py XKCD_RGB_TXT [--list]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts' / 'codegen'))
sys.path.insert(1, str(ROOT))

from frame_engine_colour_goldens import cell_lch, centre_box, lch3_classes

from src.domain import colours


#: CSS named colours a person calls blue, and purple, with no second hue in the name's meaning (no teal, no
#: slate, no cadet; ``blueviolet`` and ``indigo`` are the purples the border has to keep apart from blue).
CSS_BLUE = (
    'blue', 'mediumblue', 'darkblue', 'navy', 'midnightblue', 'royalblue', 'dodgerblue',
    'cornflowerblue', 'steelblue', 'deepskyblue', 'skyblue', 'lightskyblue', 'lightblue', 'powderblue',
)  # fmt: skip
CSS_PURPLE = (
    'purple', 'rebeccapurple', 'indigo', 'blueviolet', 'darkviolet', 'mediumpurple', 'darkorchid',
)  # fmt: skip

_MODIFIERS = frozenset(
    [
        'dark',
        'light',
        'bright',
        'pale',
        'deep',
        'electric',
        'royal',
        'baby',
        'sky',
        'navy',
        'medium',
        'vivid',
        'vibrant',
        'very',
        'dull',
        'muted',
        'pastel',
        'dusty',
        'true',
        'rich',
        'soft',
        'strong',
        'primary',
        'cool',
        'neon',
        'faded',
        'really',
        'lightish',
        'darkish',
        'lighter',
        'mid',
        'pure',
        'clear',
        'flat',
        'nice',
        'ugly',
        'dirty',
        'dusky',
        'easter',
        'hot',
        'warm',
        'midnight',
        'cobalt',
        'ultramarine',
    ]
)


def xkcd_terms(path: Path) -> dict[str, list[tuple[str, tuple[int, int, int]]]]:
    """The clear blue and purple terms of the survey, ``{'blue': [(name, rgb)], 'purple': [...]}``."""
    out: dict[str, list[tuple[str, tuple[int, int, int]]]] = {'blue': [], 'purple': []}
    for line in path.read_text().splitlines():
        if line.startswith('#') or '\t' not in line:
            continue
        name, hexa = line.split('\t')[:2]
        words = name.split()
        hues = [w for w in words if w in ('blue', 'purple')]
        if len(hues) != 1 or not all(w in _MODIFIERS or w == hues[0] for w in words):
            continue
        rgb = (int(hexa[1:3], 16), int(hexa[3:5], 16), int(hexa[5:7], 16))
        out[hues[0]].append((name, rgb))
    return out


def classify(table: np.ndarray, rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    index = int(table[((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)])
    return 'unnamed' if index == colours.UNNAMED else colours.NAMES[index]


def lch_of(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    lum, chroma, hue = cell_lch()
    r, g, b = rgb
    cell = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)
    return float(lum[cell]), float(chroma[cell]), float(hue[cell])


Terms = dict[str, list[tuple[str, tuple[int, int, int]]]]


def confusions(table: np.ndarray, terms: Terms) -> tuple[list[str], list[str]]:
    """``(blue terms named purple, purple terms named blue)``."""
    blue_as_purple = [n for n, rgb in terms['blue'] if classify(table, rgb) == 'purple']
    purple_as_blue = [n for n, rgb in terms['purple'] if classify(table, rgb) == 'blue']
    return blue_as_purple, purple_as_blue


def photo_names(path: Path, tables: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """The colours the engine's pick rule keeps for the photo under each named table: decoded as the engine
    reads it (a long edge of at most 2,048 px, Lanczos), counted whole and in the centre box."""
    with Image.open(path) as opened:
        img = opened.convert('RGB')
    img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    rgb = np.asarray(img)
    shift = 8 - colours.TABLE_BITS
    cells = rgb.astype(np.int64) >> shift
    index = (
        (cells[..., 0] << (2 * colours.TABLE_BITS))
        | (cells[..., 1] << colours.TABLE_BITS)
        | cells[..., 2]
    )
    x0, x1, y0, y1 = centre_box(rgb.shape[1], rgb.shape[0])
    out = {}
    for name, table in tables.items():
        classes = table[index]
        rows = [
            np.bincount(part.ravel(), minlength=colours.CLASSES).tolist()
            for part in (classes, classes[y0:y1, x0:x1])
        ]
        out[name] = tuple(colours.NAMES[h.index] for h in colours.pick_colours(*rows))
    return out


def photo_changes(
    folders: list[Path], shipped: colours.Lch3Params, candidate: colours.Lch3Params
) -> None:
    """The photos of the judge folders whose kept colours differ between two parameter sets."""
    tables = {'shipped': lch3_classes(shipped), 'candidate': lch3_classes(candidate)}
    files = sorted(p for f in folders for p in f.rglob('*.jpg'))
    seen: set[str] = set()
    changed = []
    for path in files:
        stem = path.stem.split('_', 1)[-1]
        if stem in seen:
            continue
        seen.add(stem)
        names = photo_names(path, tables)
        if names['shipped'] != names['candidate']:
            changed.append((path.parent.name, stem, names['shipped'], names['candidate']))
    print(
        f'\n{len(seen)} distinct photos read from {len(folders)} folders; {len(changed)} change their colours under the shipped rule:'
    )
    for kind, test in (
        ('lose a colour', lambda o, n: set(o) - set(n)),
        ('gain a colour', lambda o, n: set(n) - set(o)),
        ('only change the order of their colours', lambda o, n: set(o) == set(n)),
    ):
        print(f'- {sum(1 for c in changed if test(c[2], c[3]))} {kind}')
    print('| folder | photo | judged rule | shipped rule |')
    print('|---|---|---|---|')
    for folder, stem, old, new in changed:
        print(f'| {folder} | {stem} | {", ".join(old) or "none"} | {", ".join(new) or "none"} |')


#: The parameters the rule was judged blind with (docs/design/colour_naming_v2_plan.md sections 2.1 to 2.4): the
#: dark-violet rule, L below 25 and hue below 315, before the border of this study.
JUDGED = replace(colours.LCH3, purple_min_l=25.0, violet_split=315.0)


def _row(label: str, params: colours.Lch3Params, xkcd: Terms, css: Terms) -> str:
    table = lch3_classes(params)
    (xb, xp), (cb, cp) = confusions(table, xkcd), confusions(table, css)
    return f'| {label} | {len(xb)} | {len(xp)} | {len(cb)} {", ".join(cb)} | {len(cp)} {", ".join(cp)} |'


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('xkcd', type=Path, help='the survey file, https://xkcd.com/color/rgb.txt')
    ap.add_argument('--list', action='store_true', help='list every term with its LCh and name')
    ap.add_argument(
        '--photos',
        type=Path,
        nargs='*',
        default=[],
        help='judge folders to compare the judged dark-violet rule (L 25, hue 315) with the shipped one on',
    )
    args = ap.parse_args()

    xkcd = xkcd_terms(args.xkcd)
    css = {
        'blue': [(n, ImageColor.getrgb(n)[:3]) for n in CSS_BLUE],
        'purple': [(n, ImageColor.getrgb(n)[:3]) for n in CSS_PURPLE],
    }
    print(f'xkcd clear terms: {len(xkcd["blue"])} blue, {len(xkcd["purple"])} purple')
    print(f'CSS terms: {len(css["blue"])} blue, {len(css["purple"])} purple\n')

    head = '| {} | xkcd blue named purple | xkcd purple named blue | CSS blue named purple | CSS purple named blue |'
    print('Start of the purple sector, the dark-violet rule as judged (L 25, hue 315):\n')
    print(head.format('purple_from'))
    print('|---|---|---|---|---|')
    for start in (300, 301, 302, 303, 304, 305, 306, 308, 310):
        print(_row(str(start), replace(JUDGED, purple_from=float(start)), xkcd, css))

    print(
        '\nDark-violet rule (L below purple_min_l and hue below violet_split is blue), sector start 300:\n'
    )
    print(head.format('purple_min_l / violet_split'))
    print('|---|---|---|---|---|')
    for floor, split in (
        (0, 315),
        (25, 315),
        (25, 310),
        (30, 306),
        (32, 306),
        (32, 308),
        (35, 306),
        (40, 306),
        (55, 306),
    ):
        params = replace(JUDGED, purple_min_l=float(floor), violet_split=float(split))
        print(_row(f'{floor} / {split}', params, xkcd, css))

    if args.photos:
        photo_changes(args.photos, JUDGED, colours.LCH3)
    if args.list:
        table = lch3_classes(colours.LCH3)
        for label, terms in (('xkcd', xkcd), ('CSS', css)):
            for hue_term, kept in terms.items():
                for name, rgb in kept:
                    lum, chroma, hue = lch_of(rgb)
                    print(
                        f'{label}\t{hue_term}\t{name}\t#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'
                        f'\tL{lum:.0f} C{chroma:.0f} h{hue:.0f}\t{classify(table, rgb)}'
                    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
