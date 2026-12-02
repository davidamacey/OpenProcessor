"""The vision check of the rendered pages: the rubric, the page renders, the mechanical slot check and the scoring.

The rubric is fixed here and shown to the judge verbatim; the judge (a vision model started by the coordinator) answers
yes or no to each question for every page and rates the page ``good``, ``fair`` or ``poor`` in ``judgements.json``.
``score`` refuses a file with a missing page or an unanswered question. The mechanical check compares each slot's
rendered region with its crop file by the structural similarity index of Wang, Bovik, Sheikh and Simoncelli, "Image quality
assessment: from error visibility to structural similarity", IEEE Transactions on Image Processing 13(4), 2004
(an 11 x 11 Gaussian window of sigma 1.5, K1 0.01, K2 0.03, on grey values 0 to 255; scikit-image is not pinned).
Pages are rendered with pypdfium2 (https://pypdfium2.readthedocs.io/en/stable/, ``PdfPage.render``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from scipy.ndimage import gaussian_filter

from scripts.bench._eval_api import refuse
from scripts.bench._print_eval_kit import Case, Kit, not_measured, verdict


if TYPE_CHECKING:
    from collections.abc import Sequence

DPI = 100
MM_PER_INCH = 25.4
SSIM_MIN = 0.95
SSIM_SIGMA = 1.5
SSIM_K1, SSIM_K2 = 0.01, 0.03
RATINGS = ('good', 'fair', 'poor')
SHEET_COLUMNS = 4
SHEET_CELL_PX = 260
VISION_ROWS = ('book', 'calendar', 'sheets')  # the rows whose documents the judge reads
# (key, question): yes is a defect. The first seven count in the bar "0 defect pages"; the last two are reported.
RUBRIC = (
    ('face_cut', 'A face is cut by an edge of its picture or of the page.'),
    ('text_over_face', 'Text lies over a face.'),
    ('stretched', 'A photo looks stretched or squashed.'),
    ('empty_slot', 'A slot is empty or shows a broken image.'),
    ('text_cut', 'Text is cut, overflows its box or runs off the page.'),
    ('caption_unreadable', "A caption cannot be read at arm's length."),
    ('tofu', 'A missing-glyph box ("tofu") or a blank stands where text should be.'),
    ('out_of_time_order', 'Photos are out of time order on the page.'),
    ('unbalanced', 'The page looks unbalanced (one corner crowded, another empty).'),
)
DEFECT_KEYS = tuple(key for key, _ in RUBRIC[:7])
RUBRIC_TEXT = (
    'For each page answer yes or no to every question below (yes means the fault is there). Then rate the page '
    '"good", "fair" or "poor" and give one sentence.\n'
    + '\n'.join(f'- {key}: {text}' for key, text in RUBRIC)
)


def render_pages(pdf: Path, folder: Path, dpi: int = DPI) -> list[Path]:
    """Every page of ``pdf`` as ``folder/p001.png``, rendered at ``dpi``."""
    folder.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf))
    try:
        paths = []
        for index in range(len(document)):
            path = folder / f'p{index + 1:03d}.png'
            document[index].render(scale=dpi / 72).to_pil().save(path)
            paths.append(path)
        return paths
    finally:
        document.close()


def overview(pages: Sequence[Path], out: Path) -> None:
    """One contact sheet of a document's pages, for the judge's overview."""
    rows = -(-len(pages) // SHEET_COLUMNS)
    sheet = Image.new('RGB', (SHEET_COLUMNS * SHEET_CELL_PX, rows * SHEET_CELL_PX), 'white')
    for i, page in enumerate(pages):
        with Image.open(page) as picture:
            picture.thumbnail((SHEET_CELL_PX - 8, SHEET_CELL_PX - 8))
            sheet.paste(
                picture,
                ((i % SHEET_COLUMNS) * SHEET_CELL_PX + 4, (i // SHEET_COLUMNS) * SHEET_CELL_PX + 4),
            )
    sheet.save(out)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """The mean structural similarity of two grey images of one shape (values 0 to 255)."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (SSIM_K1 * 255) ** 2, (SSIM_K2 * 255) ** 2

    def blur(v: np.ndarray) -> np.ndarray:
        return np.asarray(
            gaussian_filter(v, SSIM_SIGMA, truncate=3.5, mode='reflect'), dtype=np.float64
        )

    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    score = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(score.mean())


def slot_region(
    page_png: Path, slot: dict[str, Any], page: dict[str, Any], dpi: int = DPI
) -> np.ndarray | None:
    """The grey pixels of the slot's visible box on the rendered page (the media box starts at the bleed)."""
    scale = dpi / MM_PER_INCH
    bleed = float(page['bleed_mm'])
    x0, y0, x1, y1 = slot['box_mm']
    width, height = page['trim_mm']
    vx0, vy0, vx1, vy1 = max(x0, 0.0), max(y0, 0.0), min(x1, width), min(y1, height)
    with Image.open(page_png) as picture:
        region = picture.convert('L').crop(
            tuple(round((v + bleed) * scale) for v in (vx0, vy0, vx1, vy1))
        )
    return np.asarray(region)


def slot_similarity(
    page_png: Path, slot: dict[str, Any], page: dict[str, Any], crop: Path, dpi: int = DPI
) -> float:
    """SSIM of the rendered visible box against the crop file stretched over the whole slot box and cut to the visible part."""
    scale = dpi / MM_PER_INCH
    x0, y0, x1, y1 = slot['box_mm']
    width, height = page['trim_mm']
    full = (round((x1 - x0) * scale), round((y1 - y0) * scale))
    vx0, vy0, vx1, vy1 = max(x0, 0.0), max(y0, 0.0), min(x1, width), min(y1, height)
    with Image.open(crop) as picture:
        stretched = picture.convert('L').resize(full)
    expected = stretched.crop(
        tuple(round((v - o) * scale) for v, o in ((vx0, x0), (vy0, y0), (vx1, x0), (vy1, y0)))
    )
    region = slot_region(page_png, slot, page, dpi)
    if region is None or region.shape != (expected.height, expected.width):
        region = (
            np.asarray(Image.fromarray(region).resize(expected.size))
            if region is not None
            else np.zeros(expected.size[::-1])
        )
    return ssim(region, np.asarray(expected))


def vision_cases(kit: Kit) -> list[Case]:
    found = [c for c in kit.cases.all() if c.row in VISION_ROWS and c.media == 'pdf']
    if not found:
        refuse(
            'no book, calendar, collage or contact sheet recorded for this library: run those rows first'
        )
    return found


def page_key(case: Case, number: int) -> str:
    return f'{case.print_id}/p{number:03d}'


def vision_prepare(kit: Kit) -> int:
    """Render every page, write the overviews, the judge's ``judgements.json`` template and the mechanical SSIM result."""
    root = kit.work / 'vision' / kit.project
    entries: dict[str, Any] = {}
    similarities: list[float] = []
    measured = True
    render_seconds = 0.0
    for case in vision_cases(kit):
        started = time.monotonic()
        pages = render_pages(Path(case.file), root / case.print_id)
        render_seconds += time.monotonic() - started
        overview(pages, root / case.print_id / 'overview.png')
        document = kit.api.get(f'/library/prints/{case.print_id}')
        for number, png in enumerate(pages, start=1):
            entries[page_key(case, number)] = {
                'file': str(png.relative_to(root)),
                'answers': dict.fromkeys((k for k, _ in RUBRIC)),
                'rating': None,
                'sentence': '',
            }
            page = document['pages'][number - 1]
            for slot in (s for s in page['slots'] if s.get('image_id') and s['fit'] == 'fill'):
                crop = (
                    None
                    if kit.crops is None
                    else kit.crops / case.print_id / f'{page["page_id"]}_{slot["slot_id"]}.jpg'
                )
                if crop is None or not crop.is_file():
                    measured = False
                else:
                    similarities.append(slot_similarity(png, slot, page, crop))
    (root / 'judgements.json').write_text(
        json.dumps({'rubric': RUBRIC_TEXT, 'ratings': RATINGS, 'pages': entries}, indent=1)
    )
    (root / 'mechanical.json').write_text(
        json.dumps(
            {
                'measured': measured and bool(similarities),
                'ssim': similarities,
                'pages_per_minute': len(entries) / max(render_seconds, 1e-9) * 60,
            }
        )
    )
    print(
        f'vision: {len(entries)} pages rendered at {DPI} dpi in {root}; fill {root / "judgements.json"}'
    )
    return 0


def unanswered(entry: dict[str, Any]) -> bool:
    answers = entry.get('answers') or {}
    return entry.get('rating') not in RATINGS or any(
        not isinstance(answers.get(key), bool) for key, _ in RUBRIC
    )


def vision_score(kit: Kit) -> list[dict[str, Any]]:
    """Apply the bars to the judge's answers and the mechanical result; a missing or unanswered page refuses the run."""
    root = kit.work / 'vision' / kit.project
    pages = json.loads((root / 'judgements.json').read_text())['pages']
    missing = [key for key, entry in pages.items() if unanswered(entry)]
    if missing:
        refuse(
            f'{len(missing)} of {len(pages)} pages are not judged (first: {missing[0]}): the judge fills every page'
        )
    defect = sum(any(e['answers'][k] for k in DEFECT_KEYS) for e in pages.values())
    good = sum(e['rating'] == 'good' for e in pages.values())
    print(
        f'vision: {len(pages)} pages, {defect} with a defect, {good} good; out of time order '
        f'{sum(e["answers"]["out_of_time_order"] for e in pages.values())}, unbalanced '
        f'{sum(e["answers"]["unbalanced"] for e in pages.values())}'
    )
    mechanical = json.loads((root / 'mechanical.json').read_text())
    rows = [
        verdict('vision_defect_pages', defect, len(pages)),
        verdict('vision_pages_good', good, len(pages)),
    ]
    if mechanical['measured']:
        rows.append(
            verdict(
                'vision_ssim_below_95',
                sum(s < SSIM_MIN for s in mechanical['ssim']),
                len(mechanical['ssim']),
            )
        )
    else:
        rows.append(not_measured('vision_ssim_below_95', 'no crop files (--crops) for the slots'))
    return rows


def row_vision(kit: Kit) -> list[dict[str, Any]]:
    """``--row vision --prepare`` renders the pages; ``--row vision --score`` scores the judge's answers."""
    if kit.vision == 'prepare':
        vision_prepare(kit)
        return []
    if kit.vision == 'score':
        return vision_score(kit)
    refuse("--row vision needs --prepare (render the pages) or --score (score the judge's answers)")
    return None
