"""Contact sheets and verdict files for the UI acceptance run (`test_ui_label_train.py`).

A hosted model stands in for the person who names clusters. The run writes one sheet per cluster in
the layout of the research judge's file exchange (`scripts/research/judge_backends.py`,
`SheetFileBackend`): `pending/<sheet_id>.png` and `pending/<sheet_id>.prompt.txt`; the judge writes
`verdicts/<sheet_id>.json`. This module cannot import that code (the e2e venv has none of the
product's packages), so the folder layout and file names are the contract. The map from a sheet's
cell numbers back to crop ids goes in `manifests/<sheet_id>.json`, which the judge never sees.

Pillow draws the sheet (https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html).
"""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_LEVEL = 'object type'
DEFAULT_SUBJECT = 'object'
THUMB_PX = 192
COLUMNS = 6
MAX_CELLS = 24
_LABEL_PX = 20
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


def _thumb(crop_id: str, data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as src:
            img = src.convert('RGB')
    except OSError as exc:
        raise ValueError(f'crop {crop_id}: the bytes are not an image ({exc})') from exc
    # A crop of a few dozen pixels is enlarged to fill its cell so the judge can read it.
    scale = THUMB_PX / max(img.size)
    img = img.resize(
        (max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS
    )
    cell = Image.new('RGB', (THUMB_PX, THUMB_PX), _BACKGROUND)
    cell.paste(img, ((THUMB_PX - img.width) // 2, (THUMB_PX - img.height) // 2))
    return cell


def _number(draw: ImageDraw.ImageDraw, font: Any, n: int, x: int, y: int) -> None:
    draw.rectangle((x, y, x + _LABEL_PX + 10, y + _LABEL_PX), fill=(0, 0, 0))
    draw.text((x + 4, y + 2), str(n), fill=(255, 255, 255), font=font)


def _prompt(n: int, cols: int, rows: int, level: str, subject: str) -> str:
    return (
        f'This image is a contact sheet of {n} numbered cells ({cols} x {rows}). Each cell is a '
        f'crop of one {subject}. Name the {level} that most cells show, list the outliers '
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
    canvas = Image.new('RGB', (cols * THUMB_PX, rows * THUMB_PX), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for index, (crop_id, data) in enumerate(crops):
        x, y = (index % cols) * THUMB_PX, (index // cols) * THUMB_PX
        canvas.paste(_thumb(crop_id, data), (x, y))
        _number(draw, font, index + 1, x, y)
    out = io.BytesIO()
    canvas.save(out, format='PNG')
    manifest: dict[str, Any] = {
        **(meta or {}),
        'sheet_id': sheet_id,
        'grid': [cols, rows],
        'cells': [{'cell': i + 1, 'crop_id': cid} for i, (cid, _) in enumerate(crops)],
    }
    return Sheet(
        sheet_id, out.getvalue(), _prompt(len(crops), cols, rows, level, subject), manifest
    )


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


def read_verdict(run_dir: Path, sheet_id: str) -> Verdict | None:
    """The judge's verdict for a sheet, None while `verdicts/<sheet_id>.json` is not there."""
    answer = run_dir / 'verdicts' / f'{sheet_id}.json'
    if not answer.is_file():
        return None
    manifest = json.loads((run_dir / 'manifests' / f'{sheet_id}.json').read_text())
    try:
        return parse_verdict(manifest, answer.read_text())
    except VerdictError as exc:
        raise VerdictError(f'sheet {sheet_id}: {exc}') from exc
