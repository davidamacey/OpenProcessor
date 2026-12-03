"""The PDF rule list of chapter 12 (``scripts/bench/_print_rules.py``): each rule red on a crafted bad PDF, green on a good one.

The PDFs are built with pikepdf from dictionaries and stream bytes; the one JPEG is made here (the rules
themselves never decode a picture). Rule 8 needs a real TrueType font on the host (its text is extracted by
pdfium); the other rules take a stand-in font stream, which is all they read.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name, Pdf, String
from PIL import Image

from scripts.bench import _print_rules as pr


FONT_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
)
TRIM = (3.0, 3.0, 213.0, 219.0)  # pt, inside a 216 x 222 pt media box
MEDIA = (0.0, 0.0, 216.0, 222.0)
WHEN = '2026-12-04T10:15:00+00:00'
INFO_WHEN = "D:20261204101500+00'00'"
IMAGE_PX = (600, 300)
IMAGE_PT = (144.0, 72.0)  # 2 in wide: 300 ppi
OPERANDS = {'rg': '0.1 0.2 0.3', 'RG': '0.1 0.2 0.3', 'g': '0.5', 'k': '0 0 0 1'}


def _icc(profile_class: bytes, space: bytes, description: bytes) -> bytes:
    header = struct.pack('>I', 128 + 4 + len(description)) + b'\0' * 4 + b'\x04\x30\0\0'
    header += profile_class + space + b'XYZ ' + b'\0' * 12 + b'acsp'
    return header.ljust(128, b'\0') + b'\0\0\0\0' + description


SRGB = _icc(b'mntr', b'RGB ', b'sRGB IEC61966-2.1')
NOT_SRGB = _icc(b'mntr', b'RGB ', b'Adobe RGB')
FOGRA = _icc(b'prtr', b'CMYK', b'Coated FOGRA39')
NOT_OUTPUT = _icc(b'mntr', b'CMYK', b'Coated FOGRA39')


def _jpeg(colour: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', IMAGE_PX, colour).save(out, 'JPEG')
    return out.getvalue()


def _real_font() -> bytes | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return Path(candidate).read_bytes()
    return None


@dataclass
class Plan:
    """What a built PDF holds; a field set to a fault plants it."""

    standard: str = 'pdf_x4'
    boxes: bool = True
    bleed: bool = True
    texts: tuple[str, ...] = ('Alfama, June 14',)
    pages: tuple[tuple[str, ...], ...] | None = (
        None  # the texts of each page, when the file has several
    )
    image: bytes = field(default_factory=_jpeg)
    pictures: tuple[tuple[bytes, ...], ...] | None = (
        None  # the JPEGs drawn on each page, one per image
    )
    real_font: bytes | None = None
    omit_xmp: str | None = None
    xmp_override: dict[str, str] = field(default_factory=dict)
    info: bool = True
    info_override: dict[str, Any] = field(default_factory=dict)
    version: str = '1.6'
    intents: tuple[tuple[bytes, str, str], ...] = ((FOGRA, 'GTS_PDFX', 'FOGRA39'),)
    trim_box: bool = True
    bleed_box: tuple[float, ...] | None = None
    embed_font: bool = True
    image_filter: Name = Name.DCTDecode
    image_space: str = 'icc'
    colour_operator: str | None = None
    extgstate: dict[str, Any] | None = None
    image_smask: bool = False
    page_group: bool = False
    annotation: bool = False
    javascript: bool = False
    optional_content: bool = False
    place_pt: tuple[float, float] = IMAGE_PT


def _xmp(plan: Plan) -> dict[str, str]:
    keys = {
        'pdfxid:GTS_PDFXVersion': 'PDF/X-4',
        'dc:title': 'Summer in Lisbon',
        'xmp:CreateDate': WHEN,
        'xmp:ModifyDate': WHEN,
        'xmp:MetadataDate': WHEN,
        'xmpMM:DocumentID': 'uuid:6f1b1f3e-0000-4000-8000-000000000001',
        'xmpMM:InstanceID': 'uuid:6f1b1f3e-0000-4000-8000-000000000002',
        'xmpMM:VersionID': '1',
        'xmpMM:RenditionClass': 'default',
        'pdf:Trapped': 'False',
    }
    keys.update(plan.xmp_override)
    keys.pop(plan.omit_xmp or '', None)
    return keys


def _font(pdf: Pdf, plan: Plan) -> pikepdf.Object:
    descriptor = Dictionary(
        Type=Name.FontDescriptor, FontName=Name.DejaVuSans, Flags=32, FontBBox=[0, -200, 1000, 900],
        ItalicAngle=0, Ascent=900, Descent=-200, CapHeight=700, StemV=80,
    )  # fmt: skip
    if plan.embed_font:
        data = plan.real_font or b'stand-in font program'
        stream = pikepdf.Stream(pdf, data)
        stream.Length1 = len(data)
        descriptor.FontFile2 = stream
    return pdf.make_indirect(
        Dictionary(
            Type=Name.Font, Subtype=Name.TrueType, BaseFont=Name.DejaVuSans, FirstChar=32,
            LastChar=126, Widths=[600] * 95, FontDescriptor=pdf.make_indirect(descriptor),
            Encoding=Name.WinAnsiEncoding,
        )
    )  # fmt: skip


def _image(pdf: Pdf, plan: Plan, icc: pikepdf.Object, data: bytes) -> pikepdf.Object:
    space: Any = Array([Name.ICCBased, icc])
    if plan.image_space == 'device':
        space = Name.DeviceRGB
    elif plan.image_space == 'adobe':
        stream = pikepdf.Stream(pdf, NOT_SRGB)
        stream.N = 3
        space = Array([Name.ICCBased, stream])
    image = pikepdf.Stream(pdf, b'')
    image.write(data, filter=plan.image_filter)
    image.Type, image.Subtype = Name.XObject, Name.Image
    image.Width, image.Height = IMAGE_PX
    image.BitsPerComponent = 8
    image.ColorSpace = space
    if plan.image_smask:
        mask = pikepdf.Stream(pdf, b'\xff')
        mask.Type, mask.Subtype, mask.Width, mask.Height = Name.XObject, Name.Image, 1, 1
        mask.ColorSpace, mask.BitsPerComponent = Name.DeviceGray, 8
        image.SMask = mask
    return pdf.make_indirect(image)


def _content(plan: Plan, texts: tuple[str, ...], images: int = 1) -> bytes:
    w, h = plan.place_pt
    lines = ['/CS0 cs 0.9 0.9 0.9 sc 0 0 216 222 re f']
    if plan.colour_operator:
        lines.append(f'{OPERANDS[plan.colour_operator]} {plan.colour_operator}')
    lines += [f'q {w} 0 0 {h} 36 {100 - k * 2} cm /Im{k} Do Q' for k in range(images)]
    if plan.extgstate is not None:
        lines.append('/GS0 gs')
    for i, text in enumerate(texts):
        escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        lines.append(f'BT /F1 4 Tf 10 {215 - i * 3.5} Td ({escaped}) Tj ET')
    return '\n'.join(lines).encode()


def build(tmp_path: Path, plan: Plan | None = None, name: str = 'doc.pdf') -> Path:
    """Pages with a background, one 300 ppi image and their texts, with the metadata of ``plan``."""
    plan = plan or Plan()
    pdf = pikepdf.new()
    srgb = pikepdf.Stream(pdf, SRGB)
    srgb.N = 3
    icc = pdf.make_indirect(srgb)

    def resources_of(pictures: tuple[bytes, ...]) -> Dictionary:
        found = Dictionary(
            Font=Dictionary(F1=_font(pdf, plan)),
            XObject=Dictionary({f'/Im{k}': _image(pdf, plan, icc, data) for k, data in enumerate(pictures)}),
            ColorSpace=Dictionary(CS0=Array([Name.ICCBased, srgb])),
        )  # fmt: skip
        if plan.extgstate is not None:
            found.ExtGState = Dictionary(GS0=Dictionary(plan.extgstate))
        return found

    shared = resources_of((plan.image,))
    for number, texts in enumerate(plan.pages or (plan.texts,)):
        pictures = None if plan.pictures is None else plan.pictures[number]
        page = pdf.add_blank_page(page_size=(MEDIA[2], MEDIA[3]))
        page.obj.Resources = shared if pictures is None else resources_of(pictures)
        page.obj.Contents = pdf.make_stream(
            _content(plan, texts, 1 if pictures is None else len(pictures))
        )
        if plan.trim_box:
            page.obj.TrimBox = list(TRIM) if plan.bleed else list(MEDIA)
        page.obj.BleedBox = list(plan.bleed_box or MEDIA)
        if plan.page_group:
            page.obj.Group = Dictionary(S=Name.Transparency)
        if plan.annotation:
            page.obj.Annots = Array(
                [Dictionary(Type=Name.Annot, Subtype=Name.Link, Rect=[10, 10, 50, 50])]
            )
    if plan.javascript:
        pdf.Root.Names = Dictionary(JavaScript=Dictionary(Names=[]))
    if plan.optional_content:
        pdf.Root.OCProperties = Dictionary(OCGs=[])
    if plan.standard == 'pdf_x4':
        _identify(pdf, plan)
    out = tmp_path / name
    pdf.save(out, min_version=plan.version, force_version=plan.version)
    return out


def _identify(pdf: Pdf, plan: Plan) -> None:
    xmp = _xmp(plan)
    with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False) as meta:
        for key, value in xmp.items():
            meta[key] = value
    if plan.info:
        info: dict[str, Any] = {
            '/GTS_PDFXVersion': String('PDF/X-4'),
            '/Trapped': Name('/False'),
            '/Title': String('Summer in Lisbon'),
            '/CreationDate': String(INFO_WHEN),
            '/ModDate': String(INFO_WHEN),
        }
        info.update(plan.info_override)
        for key, value in info.items():
            if value is not None:
                pdf.docinfo[key] = value
    intents = []
    for profile, subtype, ident in plan.intents:
        stream = pikepdf.Stream(pdf, profile)
        stream.N = 4
        intent = Dictionary(Type=Name.OutputIntent, S=Name('/' + subtype), DestOutputProfile=stream)
        if ident:
            intent.OutputConditionIdentifier = String(ident)
        intents.append(intent)
    if intents:
        pdf.Root.OutputIntents = Array(intents)


def _expected(
    tmp_path: Path, plan: Plan | None = None, ppi: float = 300.0
) -> list[pr.ExpectedImage]:
    crop = tmp_path / 'p001_s1.jpg'
    crop.write_bytes((plan or Plan()).image)
    return [pr.ExpectedImage(crop, ppi)]


def _messages(found: list[pr.Finding], rule: int) -> list[str]:
    assert {f.rule for f in found} <= {rule}, found
    return [f.message for f in found]


# ---------------------------------------------------------------- the good file


def test_a_good_x4_file_passes_rules_1_to_7(tmp_path: Path) -> None:
    path = build(tmp_path)
    assert pr.check_all(path, images=_expected(tmp_path)) == []


def test_a_good_plain_file_needs_no_identification_or_output_intent(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(standard='pdf_plain'))
    assert pr.check_all(path, standard='pdf_plain') == []


def test_an_unknown_standard_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='standard is'):
        pr.check_all(build(tmp_path), standard='pdf_x3')


def test_the_plain_file_would_fail_the_x4_rules(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(standard='pdf_plain'))
    assert pr.rule_2_identification(path)
    assert pr.rule_3_output_intent(path)


# ---------------------------------------------------------------- rule 1


def test_rule_1_a_file_that_is_not_a_pdf(tmp_path: Path) -> None:
    bad = tmp_path / 'bad.pdf'
    bad.write_bytes(b'this is not a pdf')
    assert 'cannot be opened' in _messages(pr.rule_1_structure(bad), 1)[0]


def test_rule_1_an_encrypted_file(tmp_path: Path) -> None:
    pdf = pikepdf.open(build(tmp_path))
    out = tmp_path / 'enc.pdf'
    pdf.save(out, encryption=pikepdf.Encryption(owner='owner', user='', R=4))
    assert 'encrypted' in ' '.join(_messages(pr.rule_1_structure(out), 1))


def test_rule_1_a_stream_that_cannot_be_decoded(tmp_path: Path) -> None:
    pdf = pikepdf.open(build(tmp_path))
    broken = pikepdf.Stream(pdf, b'')
    broken.write(b'not flate data at all', filter=Name.FlateDecode)
    pdf.Root.Broken = pdf.make_indirect(broken)
    out = tmp_path / 'broken.pdf'
    pdf.save(out)
    assert pr.rule_1_structure(out)


# ---------------------------------------------------------------- rule 2


@pytest.mark.parametrize(
    'key',
    [
        'pdfxid:GTS_PDFXVersion', 'dc:title', 'xmp:CreateDate', 'xmp:ModifyDate', 'xmp:MetadataDate',
        'xmpMM:DocumentID', 'xmpMM:InstanceID', 'xmpMM:VersionID', 'xmpMM:RenditionClass', 'pdf:Trapped',
    ],
)  # fmt: skip
def test_rule_2_names_every_missing_xmp_key(tmp_path: Path, key: str) -> None:
    path = build(tmp_path, Plan(omit_xmp=key))
    assert any(key in m for m in _messages(pr.rule_2_identification(path), 2))


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('pdfxid:GTS_PDFXVersion', 'PDF/X-3:2003'),
        ('xmpMM:RenditionClass', 'proof'),
        ('pdf:Trapped', 'True'),
    ],
)
def test_rule_2_a_wrong_xmp_value(tmp_path: Path, key: str, value: str) -> None:
    path = build(tmp_path, Plan(xmp_override={key: value}))
    assert any(key in m for m in _messages(pr.rule_2_identification(path), 2))


@pytest.mark.parametrize(
    ('override', 'needle'),
    [
        ({'/GTS_PDFXVersion': String('PDF/X-3')}, 'GTS_PDFXVersion'),
        ({'/Trapped': Name('/True')}, 'Trapped'),
        ({'/Title': String('Another title')}, 'Title'),
        ({'/Title': None}, 'Title'),
        ({'/CreationDate': String("D:20261205101500+00'00'")}, 'CreationDate'),
        ({'/ModDate': None}, 'ModDate'),
    ],
)
def test_rule_2_the_info_dictionary_agrees_with_the_xmp_packet(
    tmp_path: Path, override: dict[str, Any], needle: str
) -> None:
    path = build(tmp_path, Plan(info_override=override))
    assert any(needle in m for m in _messages(pr.rule_2_identification(path), 2))


def test_rule_2_an_info_date_in_another_zone_is_the_same_instant(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(info_override={'/CreationDate': String("D:20261204111500+01'00'")}))
    assert pr.rule_2_identification(path) == []


def test_rule_2_a_file_with_no_info_dictionary(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(info=False))
    assert any('Info' in f.obj for f in pr.rule_2_identification(path))


def test_rule_2_a_header_above_1_6(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(version='1.7'))
    assert any('1.6' in m for m in _messages(pr.rule_2_identification(path), 2))


def test_the_info_date_parser_reads_the_zone() -> None:
    assert pr._info_date("D:20261204111500+01'00'") == datetime(2026, 12, 4, 10, 15, tzinfo=UTC)
    assert pr._info_date('D:20261204101500Z') == datetime(2026, 12, 4, 10, 15, tzinfo=UTC)
    assert pr._info_date('yesterday') is None


# ---------------------------------------------------------------- rule 3


def test_rule_3_no_output_intent(tmp_path: Path) -> None:
    assert (
        '0 output intents'
        in _messages(pr.rule_3_output_intent(build(tmp_path, Plan(intents=()))), 3)[0]
    )


def test_rule_3_two_output_intents(tmp_path: Path) -> None:
    plan = Plan(intents=((FOGRA, 'GTS_PDFX', 'A'), (FOGRA, 'GTS_PDFX', 'B')))
    assert '2 output intents' in _messages(pr.rule_3_output_intent(build(tmp_path, plan)), 3)[0]


@pytest.mark.parametrize(
    ('intent', 'needle'),
    [
        ((FOGRA, 'GTS_PDFA1', 'FOGRA39'), 'GTS_PDFX'),
        ((FOGRA, 'GTS_PDFX', ''), 'OutputConditionIdentifier'),
        ((NOT_OUTPUT, 'GTS_PDFX', 'FOGRA39'), 'prtr'),
    ],
)
def test_rule_3_a_broken_output_intent(
    tmp_path: Path, intent: tuple[bytes, str, str], needle: str
) -> None:
    found = pr.rule_3_output_intent(build(tmp_path, Plan(intents=(intent,))))
    assert any(needle in m for m in _messages(found, 3))


# ---------------------------------------------------------------- rule 4


def test_rule_4_a_page_with_no_trim_box(tmp_path: Path) -> None:
    found = pr.rule_4_boxes(build(tmp_path, Plan(trim_box=False)))
    assert _messages(found, 4) == ['the page has no TrimBox']
    assert found[0].page == 1


def test_rule_4_a_bleed_box_that_does_not_hold_the_trim_box(tmp_path: Path) -> None:
    found = pr.rule_4_boxes(build(tmp_path, Plan(bleed_box=(10.0, 10.0, 200.0, 200.0))))
    assert 'do not nest' in _messages(found, 4)[0]


def test_rule_4_a_bleed_box_outside_the_media_box(tmp_path: Path) -> None:
    found = pr.rule_4_boxes(build(tmp_path, Plan(bleed_box=(-5.0, 0.0, 216.0, 222.0))))
    assert 'do not nest' in _messages(found, 4)[0]


def test_rule_4_a_no_bleed_profile_needs_three_equal_boxes(tmp_path: Path) -> None:
    assert pr.rule_4_boxes(build(tmp_path, Plan(bleed=False)), bleed=False) == []
    found = pr.rule_4_boxes(build(tmp_path), bleed=False)
    assert 'unequal' in _messages(found, 4)[0]


# ---------------------------------------------------------------- rule 5


def test_rule_5_a_font_that_is_not_embedded(tmp_path: Path) -> None:
    found = pr.rule_5_fonts_and_colour(build(tmp_path, Plan(embed_font=False)))
    assert _messages(found, 5) == ['a font is not embedded']


def test_rule_5_an_image_that_is_not_dct(tmp_path: Path) -> None:
    found = pr.rule_5_fonts_and_colour(build(tmp_path, Plan(image_filter=Name.FlateDecode)))
    assert 'not DCTDecode' in _messages(found, 5)[0]


@pytest.mark.parametrize(
    ('space', 'needle'), [('device', 'Device'), ('adobe', 'not ICCBased sRGB')]
)
def test_rule_5_an_image_colour_space(tmp_path: Path, space: str, needle: str) -> None:
    found = pr.rule_5_fonts_and_colour(build(tmp_path, Plan(image_space=space)))
    assert any(needle in m for m in _messages(found, 5))


@pytest.mark.parametrize('operator', ['rg', 'RG', 'g', 'k'])
def test_rule_5_a_device_colour_operator(tmp_path: Path, operator: str) -> None:
    path = build(tmp_path, Plan(colour_operator=operator))
    assert any(operator in m for m in _messages(pr.rule_5_fonts_and_colour(path), 5))


# ---------------------------------------------------------------- rule 6


@pytest.mark.parametrize(
    ('plan', 'needle'),
    [
        (Plan(extgstate={'/ca': 0.5}), 'ca is below 1'),
        (Plan(extgstate={'/CA': 0.25}), 'CA is below 1'),
        (Plan(extgstate={'/BM': Name.Multiply}), 'blend mode'),
        (Plan(extgstate={'/SMask': Dictionary(S=Name.Alpha)}), 'soft mask'),
        (Plan(image_smask=True), 'mask'),
        (Plan(page_group=True), 'transparency group'),
        (Plan(annotation=True), 'annotation'),
        (Plan(javascript=True), 'JavaScript'),
        (Plan(optional_content=True), 'optional content'),
    ],
)
def test_rule_6_names_each_transparency_or_active_content(
    tmp_path: Path, plan: Plan, needle: str
) -> None:
    found = pr.rule_6_no_transparency(build(tmp_path, plan))
    assert any(needle in m for m in _messages(found, 6))


def test_rule_6_an_opaque_state_and_a_normal_blend_pass(tmp_path: Path) -> None:
    plan = Plan(extgstate={'/ca': 1.0, '/CA': 1.0, '/BM': Name.Normal})
    assert pr.rule_6_no_transparency(build(tmp_path, plan)) == []


# ---------------------------------------------------------------- rule 7


def test_rule_7_the_stream_bytes_must_equal_the_crop_file(tmp_path: Path) -> None:
    path = build(tmp_path)
    crop = tmp_path / 'other.jpg'
    crop.write_bytes(_jpeg((10, 200, 10)))
    found = pr.rule_7_images(path, [pr.ExpectedImage(crop, 300.0)])
    assert 'differs from other.jpg' in _messages(found, 7)[0]


def test_rule_7_without_a_crop_file_checks_the_ppi_only(tmp_path: Path) -> None:
    path = build(tmp_path)
    assert pr.rule_7_images(path, [pr.ExpectedImage(None, 300.0)]) == []
    assert 'ppi' in _messages(pr.rule_7_images(path, [pr.ExpectedImage(None, 150.0)]), 7)[0]


def test_rule_7_the_ppi_is_pixels_over_placed_inches(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(place_pt=(288.0, 144.0)))  # 4 in wide: 150 ppi
    assert pr.measured_ppis(path) == [pytest.approx(150.0)]
    found = pr.rule_7_images(path, _expected(tmp_path, ppi=300.0))
    assert 'ppi' in _messages(found, 7)[0]
    assert pr.rule_7_images(path, _expected(tmp_path, ppi=150.0)) == []


def test_rule_7_a_ppi_within_one_percent_passes(tmp_path: Path) -> None:
    path = build(tmp_path)
    assert pr.rule_7_images(path, _expected(tmp_path, ppi=302.5)) == []
    assert pr.rule_7_images(path, _expected(tmp_path, ppi=310.0))


def test_rule_7_a_portrait_placement_measures_its_height(tmp_path: Path) -> None:
    path = build(tmp_path, Plan(place_pt=(72.0, 144.0)))
    assert pr.measured_ppis(path) == [pytest.approx(150.0)]


def test_rule_7_the_count_of_images_must_match(tmp_path: Path) -> None:
    path = build(tmp_path)
    found = pr.rule_7_images(path, [*_expected(tmp_path), *_expected(tmp_path)])
    assert '1 images placed, 2 expected' in _messages(found, 7)[0]


def test_the_placed_pictures_are_the_images_the_pages_draw_in_drawing_order(tmp_path: Path) -> None:
    green, red = _jpeg((10, 200, 10)), _jpeg((200, 40, 40))
    path = build(
        tmp_path, Plan(pages=(('a',), ('b',), ('c',)), pictures=((green, red), (), (red,)))
    )
    pictures = list(pr.placed_pictures(path))
    assert [p.size for p in pictures] == [IMAGE_PX] * 3
    assert [p.convert('RGB').getpixel((5, 5)) for p in pictures] == [
        pytest.approx((10, 200, 10), abs=6),
        pytest.approx((200, 40, 40), abs=6),
        pytest.approx((200, 40, 40), abs=6),
    ]


def test_a_file_that_cannot_be_opened_places_no_pictures(tmp_path: Path) -> None:
    bad = tmp_path / 'bad.pdf'
    bad.write_bytes(b'not a pdf')
    assert list(pr.placed_pictures(bad)) == []


# ---------------------------------------------------------------- rule 8


def test_rule_8_the_text_of_each_page_equals_the_layout(tmp_path: Path) -> None:
    font = _real_font()
    if font is None:
        pytest.skip('no TrueType font on this host: pdfium cannot extract text without one')
    plan = Plan(real_font=font, texts=('Alfama, June 14', 'Lisbon'))
    path = build(tmp_path, plan)
    assert pr.rule_8_text(path, [['Alfama, June 14', 'Lisbon']]) == []


def test_rule_8_a_text_that_differs_or_is_missing(tmp_path: Path) -> None:
    font = _real_font()
    if font is None:
        pytest.skip('no TrueType font on this host: pdfium cannot extract text without one')
    path = build(tmp_path, Plan(real_font=font, texts=('Alfama, June 14',)))
    assert _messages(pr.rule_8_text(path, [['Alfama, June 15']]), 8)
    assert _messages(pr.rule_8_text(path, [['Alfama, June 14', 'Lisbon']]), 8)
    assert 'pages' in _messages(pr.rule_8_text(path, [[], []]), 8)[0]
