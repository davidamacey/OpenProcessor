"""Contact sheets and verdict files for the UI acceptance run (`test_ui_label_train.py`).

A hosted model stands in for the person who names clusters. The run writes the crops of a cluster on
as many sheets as they need, in the layout of the research judge's file exchange (`scripts/research/judge_backends.py`,
`SheetFileBackend`): `pending/<sheet_id>.png` and `pending/<sheet_id>.prompt.txt`; the judge writes
`verdicts/<sheet_id>.json`. This module cannot import that code (the e2e venv has none of the
product's packages), so the folder layout and file names are the contract. The map from a sheet's
cell numbers back to crop ids goes in `manifests/<sheet_id>.json`, which the judge never sees.

The served crop is pasted pixel for pixel: this module never resizes one, and a full sheet stays under
the size at which the judge's model would resize it (`JUDGE_MAX_EDGE_PX`, `JUDGE_MAX_TOKENS`). A cluster
with more crops gets more sheets, never smaller cells; `combine_verdicts` makes one verdict of them.

Pillow draws the sheet (https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html).
"""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_LEVEL = 'object type'
DEFAULT_SUBJECT = 'object'
# The standard tier of https://platform.claude.com/docs/en/build-with-claude/vision-coordinates: an image
# above either limit is downscaled; a token is one 28 x 28 px patch. The high-resolution tier allows more.
JUDGE_MAX_EDGE_PX = 1568
JUDGE_MAX_TOKENS = 1568
JUDGE_PATCH_PX = 28
CELL_PX = 512
# A crop shorter than this on its long side is enlarged by the server, not here ("very small images under
# 200 pixels" are misread, https://platform.claude.com/docs/en/build-with-claude/vision#limitations).
MIN_CROP_PX = 256
COLUMNS = 2
MAX_CELLS = 4
# The number sits in a strip above the crop, so it hides none of it.
LABEL_PX = 24
_BACKGROUND = (32, 32, 32)
_NON_SLUG = re.compile(r'[^a-z0-9]+')
_FENCE = re.compile(r'^```(?:json)?\s*|\s*```$')


class VerdictError(ValueError):
    """A judge's reply is not a usable verdict for its sheet."""


@dataclass(frozen=True)
class Sheet:
    sheet_id: str
    png: bytes
    prompt: str
    manifest: dict[str, Any]


@dataclass(frozen=True)
class Verdict:
    class_name: str
    class_slug: str
    outlier_crop_ids: tuple[str, ...]
    split: bool


def class_slug(text: str) -> str:
    """The registry's name rule (`contracts/ts/classNames.ts`): lower case, other runs to `_`."""
    return _NON_SLUG.sub('_', text.strip().lower()).strip('_')


def _grid(n: int) -> tuple[int, int]:
    cols = min(COLUMNS, n)
    return cols, math.ceil(n / cols)


def _crop(crop_id: str, data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as src:
            img = src.convert('RGB')
    except OSError as exc:
        raise ValueError(f'crop {crop_id}: the bytes are not an image ({exc})') from exc
    if not MIN_CROP_PX <= max(img.size) <= CELL_PX:
        raise ValueError(
            f'crop {crop_id}: the long side is {max(img.size)} px, not {MIN_CROP_PX} to {CELL_PX}'
        )
    return img


def _number(draw: ImageDraw.ImageDraw, font: Any, n: int, x: int, y: int) -> None:
    draw.rectangle((x, y, x + CELL_PX - 1, y + LABEL_PX - 1), fill=(0, 0, 0))
    draw.text((x + 4, y + 2), f'Cell {n}', fill=(255, 255, 255), font=font)


def _prompt(n: int, cols: int, rows: int, level: str, subject: str, page: int, pages: int) -> str:
    several = (
        f'It is sheet {page} of {pages} of one cluster: use the same name for the same {level} on '
        f'every sheet of it, and judge this sheet by its own cells. '
        if pages > 1
        else ''
    )
    return (
        f'This image is a contact sheet of {n} numbered cells ({cols} x {rows}). Each cell is a '
        f'crop of one {subject}. {several}Name the {level} that most cells show, list the outliers '
        f'(the cells that do not show it), and say whether the cluster splits into more than one '
        f'{level}. Judge only what is visible. Reply with only this JSON object and '
        f'nothing else: {{"class_name": "<{level}>", "outliers": [cell numbers], '
        f'"split": true | false}}. outliers is [] when every cell shows the same {level}; when '
        f'split is true, outliers lists every cell that does not show the {level} you named.'
    )


def build_sheet(
    sheet_id: str,
    crops: Sequence[tuple[str, bytes]],
    meta: Mapping[str, Any] | None = None,
    *,
    level: str = DEFAULT_LEVEL,
    subject: str = DEFAULT_SUBJECT,
    page: int = 1,
    pages: int = 1,
) -> Sheet:
    """A numbered grid of the crops (`(crop_id, image bytes)`, cell 1 first) and its prompt.

    `level` is what the judge names (a noun phrase such as "species") and `subject` what one
    crop shows; the defaults name no image domain.
    """
    if not crops:
        raise ValueError(f'sheet {sheet_id}: no crops')
    if len(crops) > MAX_CELLS:
        raise ValueError(f'sheet {sheet_id}: at most {MAX_CELLS} crops, got {len(crops)}')
    cols, rows = _grid(len(crops))
    cell_height = LABEL_PX + CELL_PX
    canvas = Image.new('RGB', (cols * CELL_PX, rows * cell_height), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for index, (crop_id, data) in enumerate(crops):
        x, y = (index % cols) * CELL_PX, (index // cols) * cell_height
        crop = _crop(crop_id, data)
        left, top = (CELL_PX - crop.width) // 2, (CELL_PX - crop.height) // 2
        canvas.paste(crop, (x + left, y + LABEL_PX + top))
        _number(draw, font, index + 1, x, y)
    out = io.BytesIO()
    canvas.save(out, format='PNG')
    manifest: dict[str, Any] = {
        **(meta or {}),
        'sheet_id': sheet_id,
        'subject': subject,
        'grid': [cols, rows],
        'cells': [{'cell': i + 1, 'crop_id': cid} for i, (cid, _) in enumerate(crops)],
    }
    prompt = _prompt(len(crops), cols, rows, level, subject, page, pages)
    return Sheet(sheet_id, out.getvalue(), prompt, manifest)


def build_sheets(
    cluster_id: str,
    crops: Sequence[tuple[str, bytes]],
    meta: Mapping[str, Any] | None = None,
    *,
    level: str = DEFAULT_LEVEL,
    subject: str = DEFAULT_SUBJECT,
) -> list[Sheet]:
    """Every crop of a cluster on as many sheets as they need, in order: `<cluster_id>-p01` and on.
    The sheets differ by at most one crop, so none is left with a single cell beside full ones."""
    if not crops:
        raise ValueError(f'cluster {cluster_id}: no crops')
    pages = math.ceil(len(crops) / MAX_CELLS)
    cuts = [len(crops) * p // pages for p in range(pages + 1)]
    return [
        build_sheet(
            f'{cluster_id}-p{p:02d}',
            crops[start:end],
            meta,
            level=level,
            subject=subject,
            page=p,
            pages=pages,
        )
        for p, (start, end) in enumerate(pairwise(cuts), start=1)
    ]


def write_sheet(run_dir: Path, sheet: Sheet) -> None:
    """The exchange files for the judge, and the manifest beside them, not inside `pending/`."""
    pending, manifests = run_dir / 'pending', run_dir / 'manifests'
    pending.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    (pending / f'{sheet.sheet_id}.png').write_bytes(sheet.png)
    (pending / f'{sheet.sheet_id}.prompt.txt').write_text(sheet.prompt + '\n')
    (manifests / f'{sheet.sheet_id}.json').write_text(json.dumps(sheet.manifest, indent=1) + '\n')


def _load_json(text: str) -> Any:
    body = _FENCE.sub('', text.strip())
    start, end = body.find('{'), body.rfind('}')
    if start < 0 or end < start:
        raise VerdictError('the reply holds no JSON object')
    try:
        return json.loads(body[start : end + 1])
    except json.JSONDecodeError as exc:
        raise VerdictError(f'the reply is not valid JSON: {exc.msg}') from exc


def _outlier_cells(doc: Mapping[str, Any], valid: set[int]) -> list[int]:
    cells = doc.get('outliers')
    ok = isinstance(cells, list) and all(
        isinstance(c, int) and not isinstance(c, bool) and c in valid for c in cells
    )
    if not ok:
        raise VerdictError('outliers must be a list of cell numbers on the sheet')
    return sorted(set(cells))


def parse_verdict(manifest: Mapping[str, Any], text: str) -> Verdict:
    """The verdict of a reply, with outlier cells mapped to crop ids through the manifest."""
    doc = _load_json(text)
    if not isinstance(doc, dict):
        raise VerdictError('the reply is not a JSON object')
    name = doc.get('class_name')
    if not isinstance(name, str) or not class_slug(name):
        raise VerdictError('class_name must be a non-empty name')
    if not isinstance(doc.get('split'), bool):
        raise VerdictError('split must be true or false')
    crop_of = {c['cell']: c['crop_id'] for c in manifest['cells']}
    cells = _outlier_cells(doc, set(crop_of))
    if len(cells) == len(crop_of):
        raise VerdictError('every cell is an outlier: the named class fits no crop')
    return Verdict(name.strip(), class_slug(name), tuple(crop_of[c] for c in cells), doc['split'])


def combine_verdicts(pages: Sequence[tuple[Verdict, Sequence[str]]]) -> Verdict:
    """One verdict for a cluster from its sheets', each with the crop ids it shows.

    The class is the one most crops were seen to show, over all sheets (the first sheet's on a tie). A
    crop nobody saw to show it is an outlier: the outliers of the sheets that name the class, and every
    crop of a sheet that names another, whose own outliers were judged against that other class. The
    cluster is split when a sheet says so or when the sheets name different classes.
    """
    if not pages:
        raise ValueError('no verdicts to combine')
    fits: dict[str, int] = {}
    for verdict, crop_ids in pages:
        shown = len(crop_ids) - len(verdict.outlier_crop_ids)
        fits[verdict.class_slug] = fits.get(verdict.class_slug, 0) + shown
    slug = max(fits, key=lambda s: fits[s])
    outliers = [
        crop_id
        for verdict, crop_ids in pages
        for crop_id in (verdict.outlier_crop_ids if verdict.class_slug == slug else crop_ids)
    ]
    name = next(v.class_name for v, _ in pages if v.class_slug == slug)
    return Verdict(name, slug, tuple(outliers), len(fits) > 1 or any(v.split for v, _ in pages))


def read_verdict(run_dir: Path, sheet_ids: Sequence[str]) -> Verdict | None:
    """The verdict of a cluster from `verdicts/<sheet_id>.json` of each of its sheets; None while none is
    there. A cluster judged in part is refused: its unseen crops would be labelled with the rest."""
    answers = {s: run_dir / 'verdicts' / f'{s}.json' for s in sheet_ids}
    missing = [s for s, path in answers.items() if not path.is_file()]
    if len(missing) == len(answers):
        return None
    if missing:
        raise VerdictError(
            f'no verdict for {", ".join(missing)}, but for other sheets of the cluster'
        )
    pages = []
    for sheet_id, path in answers.items():
        manifest = json.loads((run_dir / 'manifests' / f'{sheet_id}.json').read_text())
        try:
            verdict = parse_verdict(manifest, path.read_text())
        except VerdictError as exc:
            raise VerdictError(f'sheet {sheet_id}: {exc}') from exc
        pages.append((verdict, [c['crop_id'] for c in manifest['cells']]))
    return combine_verdicts(pages)
