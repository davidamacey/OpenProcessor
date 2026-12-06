"""The vision check of the rendered pages: the rubric, the page renders, the mechanical slot check and the scoring.

The rubric is fixed here and shown to the judge verbatim; the judge (a vision model started by the coordinator) answers
yes or no to each question for every page and rates the page ``good``, ``fair`` or ``poor`` in ``judgements.json``.
``score`` refuses a file with a missing page or an unanswered question. The mechanical check reads the delivered PDF
itself: the picture each placed image holds (pikepdf ``PdfImage``, ``_print_rules.placed_pictures``) is compared with
the cut the served document asked for, that is the slot's ``crop`` rectangle of the oriented original photo (read
through the API, turned by its Exif orientation), by the structural similarity index of Wang, Bovik, Sheikh and
Simoncelli, "Image quality assessment: from error visibility to structural similarity", IEEE Transactions on Image
Processing 13(4), 2004 (an 11 x 11 Gaussian window of sigma 1.5, K1 0.01, K2 0.03, on grey values 0 to 255; scikit-image
is not pinned). The engine cuts the crop on whole pixels of the original, which can differ from the kit's rounding by a
pixel in place or in size; for a photo placed at its own pixels that one pixel drops SSIM on fine texture from 0.99 to
0.4 though the photo is right. So the cut is registered first: its box in the original is moved by up to
``REGISTER_SHIFT_PX`` pixels each way and, when the picture holds the crop's own pixels (within that many), takes the
picture's exact pixel size; the best box counts. Both are then brought to at most ``SSIM_SIDE`` on the long side, so the
engine's resampler is not what is measured. A wrong photo, a turned one or a cut moved by more than the search still
fails. Pages are rendered with pypdfium2
(https://pypdfium2.readthedocs.io/en/stable/, ``PdfPage.render``).
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageCms, ImageOps
from scipy.ndimage import gaussian_filter

from scripts.bench import _print_rules as rules
from scripts.bench._eval_api import refuse
from scripts.bench._print_eval_kit import Case, Kit, not_measured, placed_slots, verdict
from scripts.bench.icc_srgb import profile_kind


if TYPE_CHECKING:
    from collections.abc import Sequence

DPI = 100
SSIM_MIN = 0.95
SSIM_SIDE = (
    256  # the long side both images are brought to: on the gate set (97 slots) the engine-resampled
)
# picture of a bare tree reads 0.913 at 400 against Lanczos and 0.964 at 256, while a wrong photo reads at most 0.49 and
# a turned one 0.55 at 256: the scale where the resampler stops being measured and a wrong cut still fails
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
REGISTER_SHIFT_PX = 2  # the largest move of the cut's box each way, in pixels of the original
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


def oriented_grey(original: bytes) -> Image.Image:
    """The stored original turned by its Exif orientation and brought to sRGB, in grey (the cut is taken from this).

    The print engine writes sRGB pixels: a photo tagged with another RGB profile (Adobe RGB from a camera, Display P3 from
    a phone) is converted by the decode rule of ``icc_srgb`` (``profile_kind`` ``convert``; littleCMS through Pillow,
    perceptual intent, https://pillow.readthedocs.io/en/stable/reference/ImageCms.html). The reference follows the same
    rule, so the tone of a tagged photo is not read as a different picture.
    """
    with Image.open(io.BytesIO(original)) as stored:
        icc = stored.info.get('icc_profile')
        image = ImageOps.exif_transpose(stored)
        if icc and profile_kind(icc) == 'convert':
            converted = ImageCms.profileToProfile(
                image.convert('RGB'),
                ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                SRGB,
                outputMode='RGB',
            )
            image = converted if converted is not None else image
        return image.convert('L')


def bounded(picture: Image.Image, side: int) -> tuple[int, int]:
    """``picture``'s pixel size scaled down to at most ``side`` on the long side (never up)."""
    scale = min(1.0, side / max(picture.size))
    return max(1, round(picture.width * scale)), max(1, round(picture.height * scale))


def cut_boxes(
    width: int, height: int, crop: Sequence[float], picture: tuple[int, int]
) -> list[tuple[int, int, int, int]]:
    """The boxes of the original (``width`` x ``height``) the engine may have cut for ``crop``: the kit's rounding moved
    by up to ``REGISTER_SHIFT_PX`` each way, at the picture's own size when it holds the crop's own pixels."""
    m = REGISTER_SHIFT_PX
    crop_w, crop_h = (crop[2] - crop[0]) * width, (crop[3] - crop[1]) * height
    own = abs(picture[0] - crop_w) <= m and abs(picture[1] - crop_h) <= m
    box_w, box_h = picture if own else (round(crop_w), round(crop_h))
    x, y = round(crop[0] * width), round(crop[1] * height)
    return [
        (x + dx, y + dy, x + dx + box_w, y + dy + box_h)
        for dy in range(-m, m + 1)
        for dx in range(-m, m + 1)
        if x + dx >= 0 and y + dy >= 0 and x + dx + box_w <= width and y + dy + box_h <= height
    ] or [(x, y, x + box_w, y + box_h)]


def picture_similarity(picture: Image.Image, original: bytes, crop: Sequence[float]) -> float:
    """SSIM of the picture a slot draws against the cut of the original the layout asked for, at the registered box."""
    size = bounded(picture, SSIM_SIDE)
    drawn = np.asarray(picture.convert('L').resize(size, Image.Resampling.LANCZOS))
    grey = oriented_grey(original)
    return max(
        ssim(drawn, np.asarray(grey.crop(box).resize(size, Image.Resampling.LANCZOS)))
        for box in cut_boxes(grey.width, grey.height, crop, picture.size)
    )


def case_similarities(
    kit: Kit, case: Case, document: dict[str, Any]
) -> tuple[list[float], str | None]:
    """``(SSIM of every fill slot's picture, None)`` for one PDF, or ``([], why)`` when the PDF's pictures and the
    document's photo slots cannot be paired (rule 7 reports the same count)."""
    slots = placed_slots(document)
    pictures = list(rules.placed_pictures(Path(case.file)))
    if len(pictures) != len(slots):
        return [], f'{case.print_id}: {len(pictures)} pictures in the PDF, {len(slots)} photo slots'
    return [
        picture_similarity(
            picture, kit.api.get_bytes(f'/images/{slot["image_id"]}/file'), slot['crop']
        )
        for picture, (_page, slot) in zip(pictures, slots, strict=True)
        if slot['fit'] == 'fill'
    ], None


def ssim_verdict(similarities: Sequence[float], why: str | None) -> dict[str, Any]:
    """The bar ``vision_ssim_below_95`` over the placed pictures' SSIM, or "not measured" with the reason."""
    if why is None and similarities:
        return verdict(
            'vision_ssim_below_95', sum(s < SSIM_MIN for s in similarities), len(similarities)
        )
    return not_measured('vision_ssim_below_95', why or 'no photo slot')


def row_crops(kit: Kit) -> list[dict[str, Any]]:
    """The crop check alone, no render and no judge: each placed picture of the recorded PDFs against its served cut."""
    similarities: list[float] = []
    why: str | None = None
    for case in vision_cases(kit):
        found, unpaired = case_similarities(
            kit, case, kit.api.get(f'/library/prints/{case.print_id}')
        )
        similarities += found
        why = why or unpaired
    return [ssim_verdict(similarities, why)]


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
    unpaired: str | None = None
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
        found, why = case_similarities(kit, case, document)
        similarities += found
        unpaired = unpaired or why
    (root / 'judgements.json').write_text(
        json.dumps({'rubric': RUBRIC_TEXT, 'ratings': RATINGS, 'pages': entries}, indent=1)
    )
    (root / 'mechanical.json').write_text(
        json.dumps(
            {
                'measured': unpaired is None and bool(similarities),
                'reason': unpaired or ('no photo slot' if not similarities else None),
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
    rows.append(ssim_verdict(mechanical['ssim'], mechanical['reason']))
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
