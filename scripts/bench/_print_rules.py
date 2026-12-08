"""The PDF rule list of chapter 12 (``INTERFACE.md`` section 8), one function per rule over a PDF path.

No open-source tool certifies PDF/X-4 (veraPDF checks PDF/A and PDF/UA, krilla and printpdf are writers), so a
print PDF is "identified and checked by this list", never "certified". Every rule returns its findings, each
with the page and the object; an empty list is a pass. The list is imported by the evaluation kit
(``library_eval_prints.py``) and by the tests of the Rust writer's golden files.

Libraries and the pages read (pinned in ``requirements-test.txt``, test only, never in the API image):

* pikepdf 10.18.3 (MPL-2.0), https://pikepdf.readthedocs.io/en/latest/: ``Pdf.check_pdf_syntax`` is qpdf's
  ``--check`` (pikepdf 10 renamed ``Pdf.check``; the installed ``_core/_qpdf.pyi`` lists its steps), ``open_metadata``
  reads the XMP packet, ``parse_content_stream`` and ``Matrix`` give the placement of each image.
* pypdfium2 5.15.2 (Apache-2.0 or BSD-3-Clause), https://pypdfium2.readthedocs.io/en/stable/: the text page of
  each page (``PdfTextPage.get_text_range``) for rule 8.

The rules read the PDF's dictionaries and stream bytes only; ``placed_pictures`` is the one function that decodes a
picture (pikepdf's ``PdfImage``, https://pikepdf.readthedocs.io/en/latest/topics/images.html), for the vision check.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pikepdf
import pypdfium2 as pdfium
from pikepdf import Matrix, Pdf, PdfImage


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from PIL import Image

PDF_X4 = 'pdf_x4'
PDF_PLAIN = 'pdf_plain'
MAX_HEADER_VERSION = (1, 6)
PT_PER_INCH = 72.0
MM_PER_INCH = 25.4
PPI_TOLERANCE = 0.01  # rule 7: the ppi the report lists, within 1 percent
BOX_EPS_PT = 1e-3
ICC_CLASS_OFFSET = 12
ICC_SPACE_OFFSET = 16
OUTPUT_PROFILE_CLASS = b'prtr'
XMP_REQUIRED = (
    'pdfxid:GTS_PDFXVersion',
    'dc:title',
    'xmp:CreateDate',
    'xmp:ModifyDate',
    'xmp:MetadataDate',
    'xmpMM:DocumentID',
    'xmpMM:InstanceID',
    'xmpMM:VersionID',
    'xmpMM:RenditionClass',
    'pdf:Trapped',
)
FONT_FILES = ('/FontFile', '/FontFile2', '/FontFile3')
DEVICE_SPACES = ('/DeviceRGB', '/DeviceCMYK', '/DeviceGray')
DEVICE_COLOUR_OPERATORS = frozenset({'g', 'G', 'rg', 'RG', 'k', 'K'})
NORMAL_BLEND = ('/Normal', '/Compatible')
DATE_INFO = re.compile(
    r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(Z|[+-]\d{2}'?\d{0,2}'?)?"
)


@dataclass(frozen=True)
class Finding:
    """One rule broken: its number, the 1-based page (``None`` for the document), the object and what is wrong."""

    rule: int
    page: int | None
    obj: str
    message: str


@dataclass(frozen=True)
class ExpectedImage:
    """An image the export placed, in drawing order: the ppi the document served for its slot and, when the caller
    has the file, the crop whose bytes the image's stream must equal (``None``: the ppi only)."""

    crop: Path | None
    ppi: float


def _key(page: int | None, obj: Any) -> str:
    gen = getattr(obj, 'objgen', (0, 0))
    where = f'page {page}' if page else 'document'
    return f'{where}, object {gen[0]} {gen[1]}' if gen != (0, 0) else where


def _open(path: Path) -> Pdf | Finding:
    try:
        return Pdf.open(path)
    except pikepdf.PdfError as exc:
        return Finding(1, None, str(path), f'the file cannot be opened: {exc}')


def _is(obj: Any, key: str, value: str) -> bool:
    return key in obj and str(obj[key]) == value


def _filters(stream: Any) -> list[str]:
    value = stream.get('/Filter')
    if value is None:
        return []
    return [str(f) for f in value] if isinstance(value, pikepdf.Array) else [str(value)]


def _resource_dicts(resources: Any, seen: set[tuple[int, int]]) -> Iterator[tuple[str, Any]]:
    """``(kind, object)`` for every font, XObject, graphics state and colour space of a resource dictionary,
    forms followed once."""
    for kind, key in (
        ('font', '/Font'),
        ('xobject', '/XObject'),
        ('gstate', '/ExtGState'),
        ('colourspace', '/ColorSpace'),
    ):
        group = resources.get(key)
        if group is None:
            continue
        for obj in group.values():
            gen = obj.objgen
            if gen != (0, 0):
                if gen in seen:
                    continue
                seen.add(gen)
            yield kind, obj
            if kind == 'xobject' and _is(obj, '/Subtype', '/Form') and '/Resources' in obj:
                yield from _resource_dicts(obj['/Resources'], seen)


def _page_resources(page: Any) -> Iterator[tuple[str, Any]]:
    resources = page.obj.get('/Resources') or page.get('/Resources')
    if resources is not None:
        yield from _resource_dicts(resources, set())


def rule_1_structure(path: Path) -> list[Finding]:
    """qpdf's check finds 0 problems; the file is not encrypted."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return [opened]
    with opened as pdf:
        found = [Finding(1, None, 'qpdf', problem) for problem in pdf.check_pdf_syntax()]
        if pdf.is_encrypted:
            found.append(Finding(1, None, 'trailer', 'the file is encrypted'))
        return found


def _info_date(text: str) -> datetime | None:
    match = DATE_INFO.fullmatch(text.strip())
    if match is None:
        return None
    year, month, day, hour, minute, second, zone = match.groups()
    zone = (zone or 'Z').replace("'", '')
    offset = 0
    if zone != 'Z':
        digits = zone[1:].ljust(4, '0')
        offset = (int(digits[:2]) * 60 + int(digits[2:4])) * (1 if zone[0] == '+' else -1)
    moment = datetime(
        int(year), int(month or 1), int(day or 1), int(hour or 0), int(minute or 0), int(second or 0),
        tzinfo=UTC,
    )  # fmt: skip
    return moment - timedelta(minutes=offset)


def _xmp_date(text: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    return (
        (moment if moment.tzinfo else moment.replace(tzinfo=UTC))
        .astimezone(UTC)
        .replace(microsecond=0)
    )


def rule_2_identification(path: Path) -> list[Finding]:
    """The XMP packet and the Info dictionary identify PDF/X-4 and agree; the trailer has an ``ID``; the header is at most 1.6."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        found: list[Finding] = []
        major, minor = (int(p) for p in str(pdf.pdf_version).split('.')[:2])
        if (major, minor) > MAX_HEADER_VERSION:
            found.append(
                Finding(2, None, 'header', f'the header version is {major}.{minor}, above 1.6')
            )
        if '/ID' not in pdf.trailer:
            found.append(Finding(2, None, 'trailer', 'the trailer has no ID'))
        try:
            meta = pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False)
            xmp = {key: meta[key] for key in XMP_REQUIRED if key in meta}
        except ValueError as exc:
            return [*found, Finding(2, None, 'XMP packet', f'the XMP packet cannot be read: {exc}')]
        found += [
            Finding(2, None, 'XMP packet', f'the key {key} is missing')
            for key in XMP_REQUIRED
            if key not in xmp
        ]
        for key, want in (
            ('pdfxid:GTS_PDFXVersion', 'PDF/X-4'),
            ('xmpMM:RenditionClass', 'default'),
            ('pdf:Trapped', 'False'),
        ):
            if key in xmp and xmp[key] != want:
                found.append(Finding(2, None, 'XMP packet', f'{key} is {xmp[key]!r}, not {want!r}'))
        found += _info_findings(pdf, xmp)
        return found


def _info_findings(pdf: Pdf, xmp: dict[str, Any]) -> list[Finding]:
    info = pdf.docinfo
    found: list[Finding] = []
    if str(info.get('/GTS_PDFXVersion', '')) != 'PDF/X-4':
        found.append(Finding(2, None, 'Info', 'GTS_PDFXVersion is not "PDF/X-4"'))
    if str(info.get('/Trapped', '')) != '/False':
        found.append(Finding(2, None, 'Info', 'Trapped is not /False'))
    if '/Title' not in info:
        found.append(Finding(2, None, 'Info', 'Title is missing'))
    elif 'dc:title' in xmp and str(info['/Title']) != xmp['dc:title']:
        found.append(Finding(2, None, 'Info', 'Title differs from dc:title'))
    for info_key, xmp_key in (('/CreationDate', 'xmp:CreateDate'), ('/ModDate', 'xmp:ModifyDate')):
        if info_key not in info:
            found.append(Finding(2, None, 'Info', f'{info_key[1:]} is missing'))
        elif xmp_key in xmp:
            a, b = _info_date(str(info[info_key])), _xmp_date(str(xmp[xmp_key]))
            if a is None or b is None or a != b:
                found.append(Finding(2, None, 'Info', f'{info_key[1:]} differs from {xmp_key}'))
    return found


def rule_3_output_intent(path: Path) -> list[Finding]:
    """Exactly one output intent with ``S /GTS_PDFX``, an identifier and an embedded profile of class ``prtr``."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        intents = pdf.Root.get('/OutputIntents')
        count = len(intents) if intents is not None else 0
        if count != 1 or intents is None:
            return [Finding(3, None, 'catalog', f'{count} output intents, exactly 1 wanted')]
        intent = intents[0]
        found: list[Finding] = []
        if not _is(intent, '/S', '/GTS_PDFX'):
            found.append(
                Finding(3, None, _key(None, intent), 'the output intent is not /S /GTS_PDFX')
            )
        if not str(intent.get('/OutputConditionIdentifier', '')).strip():
            found.append(
                Finding(3, None, _key(None, intent), 'OutputConditionIdentifier is missing')
            )
        profile = intent.get('/DestOutputProfile')
        if profile is None:
            found.append(Finding(3, None, _key(None, intent), 'DestOutputProfile is missing'))
        elif (
            bytes(profile.read_bytes())[ICC_CLASS_OFFSET : ICC_CLASS_OFFSET + 4]
            != OUTPUT_PROFILE_CLASS
        ):
            found.append(
                Finding(3, None, _key(None, profile), 'the output profile is not of class prtr')
            )
        return found


def _box(page: Any, key: str) -> list[float] | None:
    value = page.obj.get(key)
    return None if value is None else [float(v) for v in value]


def _inside(inner: Sequence[float], outer: Sequence[float]) -> bool:
    return (
        inner[0] >= outer[0] - BOX_EPS_PT
        and inner[1] >= outer[1] - BOX_EPS_PT
        and inner[2] <= outer[2] + BOX_EPS_PT
        and inner[3] <= outer[3] + BOX_EPS_PT
    )


def rule_4_boxes(path: Path, *, bleed: bool = True) -> list[Finding]:
    """Every page has a ``TrimBox``; ``BleedBox`` holds it and lies inside the ``MediaBox``; with no bleed all three are equal."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        found: list[Finding] = []
        for number, page in enumerate(pdf.pages, start=1):
            media = [float(v) for v in page.mediabox]
            trim, bleed_box = _box(page, '/TrimBox'), _box(page, '/BleedBox')
            if trim is None:
                found.append(Finding(4, number, _key(number, page.obj), 'the page has no TrimBox'))
                continue
            if bleed_box is None:
                found.append(Finding(4, number, _key(number, page.obj), 'the page has no BleedBox'))
                continue
            if not _inside(trim, bleed_box) or not _inside(bleed_box, media):
                found.append(
                    Finding(
                        4,
                        number,
                        _key(number, page.obj),
                        'TrimBox, BleedBox and MediaBox do not nest',
                    )
                )
            if not bleed and not (_same(trim, bleed_box) and _same(bleed_box, media)):
                found.append(
                    Finding(4, number, _key(number, page.obj), 'a no-bleed page has unequal boxes')
                )
        return found


def _same(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(abs(x - y) <= BOX_EPS_PT for x, y in zip(a, b, strict=True))


def _icc_is_srgb(space: Any) -> bool:
    if not isinstance(space, pikepdf.Array) or len(space) < 2 or str(space[0]) != '/ICCBased':
        return False
    data = bytes(space[1].read_bytes())
    return data[ICC_SPACE_OFFSET : ICC_SPACE_OFFSET + 4] == b'RGB ' and b'sRGB' in data


def _device_space_used(space: Any) -> bool:
    if isinstance(space, pikepdf.Name):
        return str(space) in DEVICE_SPACES
    if isinstance(space, pikepdf.Array) and len(space) > 0:
        return str(space[0]) in DEVICE_SPACES
    return False


def rule_5_fonts_and_colour(path: Path) -> list[Finding]:
    """Every font is embedded; every image is ``DCTDecode`` ``ICCBased`` sRGB; no Device colour space is used anywhere."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        found: list[Finding] = []
        for number, page in enumerate(pdf.pages, start=1):
            for kind, obj in _page_resources(page):
                if kind == 'font':
                    found += _font_findings(number, obj)
                elif kind == 'colourspace' and _device_space_used(obj):
                    found.append(
                        Finding(5, number, _key(number, obj), 'a Device colour space is a resource')
                    )
                elif kind == 'xobject' and _is(obj, '/Subtype', '/Image'):
                    found += _image_colour_findings(number, obj)
            found += _operator_findings(number, page)
        return found


def _font_findings(number: int, font: Any) -> list[Finding]:
    subtype = str(font.get('/Subtype', ''))
    if subtype in ('/Type0', '/Type3'):
        descendants = font.get('/DescendantFonts')
        if subtype == '/Type3' or descendants is None:
            return []
        return [f for d in descendants for f in _font_findings(number, d)]
    descriptor = font.get('/FontDescriptor')
    if descriptor is None or not any(k in descriptor for k in FONT_FILES):
        return [Finding(5, number, _key(number, font), 'a font is not embedded')]
    return []


def _image_colour_findings(number: int, image: Any) -> list[Finding]:
    found: list[Finding] = []
    if '/DCTDecode' not in _filters(image):
        found.append(Finding(5, number, _key(number, image), 'an image is not DCTDecode'))
    space = image.get('/ColorSpace')
    if space is None:
        found.append(Finding(5, number, _key(number, image), 'an image has no colour space'))
    elif _device_space_used(space):
        found.append(Finding(5, number, _key(number, image), 'an image uses a Device colour space'))
    elif not _icc_is_srgb(space):
        found.append(Finding(5, number, _key(number, image), 'an image is not ICCBased sRGB'))
    return found


def _operator_findings(number: int, page: Any) -> list[Finding]:
    found: list[Finding] = []
    for instruction in pikepdf.parse_content_stream(page):
        operator = str(instruction.operator)
        if operator in DEVICE_COLOUR_OPERATORS:
            found.append(
                Finding(
                    5, number, operator, f'the content uses the Device colour operator {operator}'
                )
            )
        elif operator in ('cs', 'CS') and _device_space_used(instruction.operands[0]):
            found.append(Finding(5, number, operator, 'the content selects a Device colour space'))
    return found


def rule_6_no_transparency(path: Path) -> list[Finding]:
    """No transparency, annotation, JavaScript, embedded file or optional content."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        found = _catalog_findings(pdf)
        for number, page in enumerate(pdf.pages, start=1):
            if '/Group' in page.obj:
                found.append(
                    Finding(6, number, _key(number, page.obj), 'the page has a transparency group')
                )
            if '/Annots' in page.obj and len(page.obj['/Annots']) > 0:
                found.append(
                    Finding(6, number, _key(number, page.obj), 'the page has an annotation')
                )
            for kind, obj in _page_resources(page):
                found += _transparency_findings(number, kind, obj)
        return found


def _catalog_findings(pdf: Pdf) -> list[Finding]:
    found: list[Finding] = []
    names = pdf.Root.get('/Names')
    for key, what in (('/JavaScript', 'JavaScript'), ('/EmbeddedFiles', 'an embedded file')):
        if names is not None and key in names:
            found.append(Finding(6, None, 'catalog', f'the file holds {what}'))
    if '/OCProperties' in pdf.Root:
        found.append(Finding(6, None, 'catalog', 'the file has optional content'))
    action = pdf.Root.get('/OpenAction')
    if isinstance(action, pikepdf.Dictionary) and _is(action, '/S', '/JavaScript'):
        found.append(Finding(6, None, 'catalog', 'the open action is JavaScript'))
    return found


def _transparency_findings(number: int, kind: str, obj: Any) -> list[Finding]:
    where = _key(number, obj)
    found: list[Finding] = []
    if kind == 'gstate':
        found += [
            Finding(6, number, where, f'{key[1:]} is below 1')
            for key in ('/CA', '/ca')
            if key in obj and float(obj[key]) < 1.0
        ]
        if '/SMask' in obj and str(obj['/SMask']) != '/None':
            found.append(Finding(6, number, where, 'a soft mask is set'))
        if '/BM' in obj and str(obj['/BM']) not in NORMAL_BLEND:
            found.append(Finding(6, number, where, f'the blend mode is {obj["/BM"]}'))
    elif kind == 'xobject':
        if '/SMask' in obj or '/Mask' in obj:
            found.append(Finding(6, number, where, 'an image has a mask'))
        if '/Group' in obj:
            found.append(Finding(6, number, where, 'a form has a transparency group'))
    return found


def _placed_images(
    stream_owner: Any, resources: Any, start: Matrix, seen: set[tuple[int, int]]
) -> Iterator[tuple[Any, float, float]]:
    """``(image, width_pt, height_pt)`` in drawing order from the content of a page or form (forms followed)."""
    xobjects = resources.get('/XObject') if resources is not None else None
    stack: list[Matrix] = []
    ctm = start
    for instruction in pikepdf.parse_content_stream(stream_owner):
        operator = str(instruction.operator)
        if operator == 'q':
            stack.append(ctm)
        elif operator == 'Q' and stack:
            ctm = stack.pop()
        elif operator == 'cm':
            ctm = Matrix(*(float(v) for v in instruction.operands)) @ ctm
        elif operator == 'Do' and xobjects is not None:
            target = xobjects.get(str(instruction.operands[0]))
            if target is None:
                continue
            if _is(target, '/Subtype', '/Image'):
                yield target, math.hypot(ctm.a, ctm.b), math.hypot(ctm.c, ctm.d)
            elif _is(target, '/Subtype', '/Form') and target.objgen not in seen:
                inner = Matrix(*(float(v) for v in target.get('/Matrix', [1, 0, 0, 1, 0, 0]))) @ ctm
                yield from _placed_images(
                    target, target.get('/Resources', resources), inner, seen | {target.objgen}
                )


def rule_7_images(path: Path, expected: Sequence[ExpectedImage]) -> list[Finding]:
    """Every image's stream bytes equal its crop file's (when given), and its placed size gives the ppi the document
    served within 1 percent.

    ``expected`` lists the placed images in drawing order (pages in order, items in list order); the count must
    match. What an image shows is the vision check's (``placed_pictures``): a delivered PDF has no crop files.
    """
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        found: list[Finding] = []
        placed: list[tuple[int, Any, float, float]] = []
        for number, page in enumerate(pdf.pages, start=1):
            resources = page.obj.get('/Resources')
            placed += [
                (number, image, w, h)
                for image, w, h in _placed_images(page, resources, Matrix(), set())
            ]
        if len(placed) != len(expected):
            return [
                Finding(7, None, 'images', f'{len(placed)} images placed, {len(expected)} expected')
            ]
        for (number, image, width_pt, height_pt), want in zip(placed, expected, strict=True):
            where = _key(number, image)
            if (
                want.crop is not None
                and hashlib.sha256(bytes(image.read_raw_bytes())).digest()
                != hashlib.sha256(want.crop.read_bytes()).digest()
            ):
                found.append(Finding(7, number, where, f'the stream differs from {want.crop.name}'))
            ppi = _measured_ppi(image, width_pt, height_pt)
            if ppi is None or abs(ppi - want.ppi) > PPI_TOLERANCE * want.ppi:
                found.append(Finding(7, number, where, f'ppi {ppi} against the served {want.ppi}'))
        return found


def placed_pictures(path: Path) -> Iterator[Image.Image]:
    """The picture every placed image holds, decoded, in drawing order (nothing when the file cannot be opened)."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return
    with opened as pdf:
        for page in pdf.pages:
            for image, _w, _h in _placed_images(page, page.obj.get('/Resources'), Matrix(), set()):
                yield PdfImage(image).as_pil_image()


def _measured_ppi(image: Any, width_pt: float, height_pt: float) -> float | None:
    """Pixels over placed inches on the long side of the placement."""
    if width_pt <= 0 or height_pt <= 0:
        return None
    pixels, inches = (
        (int(image['/Width']), width_pt / PT_PER_INCH)
        if width_pt >= height_pt
        else (int(image['/Height']), height_pt / PT_PER_INCH)
    )
    return pixels / inches


def measured_ppis(path: Path) -> list[float | None]:
    """The ppi of every placed image in drawing order (the kit's ``resolution`` row compares them to the served ppi)."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        return [
            _measured_ppi(image, w, h)
            for page in pdf.pages
            for image, w, h in _placed_images(page, page.obj.get('/Resources'), Matrix(), set())
        ]


def image_pixels(path: Path) -> list[tuple[int, int]]:
    """``(width, height)`` in pixels of every placed image in drawing order (the dictionary's ``Width`` and ``Height``)."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    with opened as pdf:
        return [
            (int(image['/Width']), int(image['/Height']))
            for page in pdf.pages
            for image, _w, _h in _placed_images(page, page.obj.get('/Resources'), Matrix(), set())
        ]


def page_boxes_mm(path: Path) -> list[dict[str, tuple[float, float, float, float]]]:
    """The ``media``, ``trim`` and ``bleed`` boxes of every page in millimetres (a missing box is the media box)."""
    opened = _open(path)
    if isinstance(opened, Finding):
        return []
    scale = MM_PER_INCH / PT_PER_INCH
    with opened as pdf:
        boxes = []
        for page in pdf.pages:
            media = [float(v) for v in page.mediabox]
            found = {
                'media': media,
                'trim': _box(page, '/TrimBox') or media,
                'bleed': _box(page, '/BleedBox') or media,
            }
            boxes.append(
                {
                    k: (box[0] * scale, box[1] * scale, box[2] * scale, box[3] * scale)
                    for k, box in found.items()
                }
            )
        return boxes


def _squash(text: str) -> str:
    return ''.join(text.split())


def rule_8_text(path: Path, expected: Sequence[Sequence[str]]) -> list[Finding]:
    """The text of each page equals the layout's texts of that page, in order (white space ignored)."""
    document = pdfium.PdfDocument(str(path))
    try:
        if len(document) != len(expected):
            return [Finding(8, None, 'pages', f'{len(document)} pages, {len(expected)} expected')]
        found: list[Finding] = []
        for number, texts in enumerate(expected, start=1):
            textpage = document[number - 1].get_textpage()
            got = _squash(textpage.get_text_range())
            want = _squash(''.join(texts))
            if got != want:
                found.append(
                    Finding(
                        8, number, f'page {number}', f'the text is {got!r}, the layout has {want!r}'
                    )
                )
            textpage.close()
        return found
    finally:
        document.close()


def check_all(
    path: Path,
    *,
    standard: str = PDF_X4,
    bleed: bool = True,
    images: Sequence[ExpectedImage] | None = None,
    texts: Sequence[Sequence[str]] | None = None,
) -> list[Finding]:
    """Rules 1 to 8 on one PDF. Rules 2 and 3 apply to ``pdf_x4`` only; rules 7 and 8 run when their expectations are given."""
    if standard not in (PDF_X4, PDF_PLAIN):
        raise ValueError(f'standard is {PDF_X4} or {PDF_PLAIN}, got {standard!r}')
    found = rule_1_structure(path)
    if standard == PDF_X4:
        found += rule_2_identification(path) + rule_3_output_intent(path)
    found += (
        rule_4_boxes(path, bleed=bleed)
        + rule_5_fonts_and_colour(path)
        + rule_6_no_transparency(path)
    )
    if images is not None:
        found += rule_7_images(path, images)
    if texts is not None:
        found += rule_8_text(path, texts)
    return found


__all__ = [
    'PDF_PLAIN',
    'PDF_X4',
    'ExpectedImage',
    'Finding',
    'check_all',
    'image_pixels',
    'measured_ppis',
    'page_boxes_mm',
    'placed_pictures',
]
