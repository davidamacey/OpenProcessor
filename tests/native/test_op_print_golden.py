"""The PDFs ``op-print pdf`` writes pass the eight rules of the print PDF rule list.

The rules are written once, in the ``_print_rules`` module of the evaluation kit under ``scripts/bench`` (pikepdf
10.18.3's qpdf check, the dictionary reads, pypdfium2 5.15.2's text page); this file only builds documents, runs the
program and applies them. The
program is the one ``OP_PRINT_BIN`` names, else the release build of the ``op_print`` crate (built here when
``cargo`` is on the path, as the engine tests build theirs). Run it on the merged tree with::

    .venv/bin/python -m pytest tests/native/test_op_print_golden.py -m native

The crops are three public COCO photos cut like the engine's (baseline, 4:2:0, quality 90, no metadata);
``engine/crates/op_print/tests/fixtures/README.md`` gives their sources and licences.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.bench._print_rules import PDF_PLAIN, PDF_X4, ExpectedImage, check_all, page_boxes_mm

from .engines import build_binary


pytestmark = pytest.mark.native

CRATE = Path(__file__).resolve().parents[2] / 'engine' / 'crates' / 'op_print'
CROPS = CRATE / 'tests' / 'fixtures'
FONTS = CRATE / 'assets' / 'fonts'
PROFILES = CRATE / 'assets' / 'profiles'
TIMEOUT_S = 120
BOX_TOLERANCE_MM = 0.01

TRIM = 200.0
BLEED = 3.0
MEDIA = TRIM + 2 * BLEED

LANDSCAPE = 'crop_landscape.jpg'  # 600 x 400 pixels
SQUARE = 'crop_square.jpg'  # 400 x 400
PORTRAIT = 'crop_portrait.jpg'  # 340 x 425


@pytest.fixture(scope='module')
def program() -> Path:
    binary = os.environ.get('OP_PRINT_BIN')
    if not binary:
        return build_binary('op_print', 'op-print')
    path = Path(binary)
    assert path.is_file(), f'OP_PRINT_BIN {path} is not a file'
    return path


def shape(box: list[float], fill: str) -> dict[str, Any]:
    return {'shape': {'box_mm': box, 'fill': fill, 'stroke': None, 'stroke_pt': 0.0}}


def image(file: str, box: list[float]) -> dict[str, Any]:
    return {'image': {'file': file, 'box_mm': box}}


def text(
    body: str, box: list[float], font: str = 'sans', size: float = 11.0, align: str = 'left'
) -> dict[str, Any]:
    return {
        'text': {
            'text': body,
            'box_mm': box,
            'font': font,
            'size_pt': size,
            'min_size_pt': 8.0,
            'align': align,
            'colour': '#1f2328',
        }
    }


def page(items: list[dict[str, Any]], *, bleed: float = BLEED) -> dict[str, Any]:
    side = TRIM + 2 * bleed
    return {
        'media_mm': [side, side],
        'trim_mm': [bleed, bleed, bleed + TRIM, bleed + TRIM],
        'bleed_mm': [0.0, 0.0, side, side],
        'items': items,
    }


def document(standard: str, pages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'version': 1,
        'standard': standard,
        'output_intent': 'fogra39' if standard == PDF_X4 else None,
        'title': 'Summer in Lisbon',
        'created': '2026-12-04T10:15:00Z',
        'pages': pages,
    }


def run(program: Path, tmp_path: Path, doc: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    source = tmp_path / 'document.json'
    source.write_text(json.dumps(doc), encoding='utf-8')
    output = tmp_path / 'out.pdf'
    done = subprocess.run(
        [
            str(program),
            'pdf',
            '--document',
            str(source),
            '--input',
            str(CROPS),
            '--fonts',
            str(FONTS),
            '--profiles',
            str(PROFILES),
            '--output',
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return output, json.loads(done.stdout)


def three_pages(bleed: float) -> tuple[list[dict[str, Any]], list[ExpectedImage], list[list[str]]]:
    """A full-bleed photo with a title, a page of three captioned photos, a page of running text."""
    side = TRIM + 2 * bleed
    caption = 'Alfama – Zöe Müller, Łódź, São Jorge'
    body = (
        'Fern and Ola walked the Alfama hills to the São Jorge castle, then took tram 28 down to '
        'the river. The light was low and gold; Ångström the dog slept in the shade. ' * 2
    )
    pages = [
        page(
            [
                image(LANDSCAPE, [0.0, 0.0, side, side * 400 / 600]),
                text('Full bleed', [20, 150, 180, 170], 'sans_bold', 20, 'centre'),
            ],
            bleed=bleed,
        ),
        page(
            [
                shape([0, 0, side, side], '#ffffff'),
                image(LANDSCAPE, [20, 20, 90, 20 + 70 * 400 / 600]),
                image(SQUARE, [110, 20, 180, 90]),
                image(PORTRAIT, [20, 100, 20 + 56 * 340 / 425, 156]),
                text(caption, [110, 100, 190, 130], 'sans', 9),
            ],
            bleed=bleed,
        ),
        page(
            [
                text('Summer in Lisbon', [20, 30, 180, 55], 'serif', 28, 'centre'),
                text(body, [25, 70, 175, 150], 'sans', 11),
                text('Bold sans heading', [25, 160, 175, 175], 'sans_bold', 14),
            ],
            bleed=bleed,
        ),
    ]
    served = [ExpectedImage(CROPS / name, 0.0) for name in (LANDSCAPE, LANDSCAPE, SQUARE, PORTRAIT)]
    texts = [
        ['Full bleed'],
        [caption],
        ['Summer in Lisbon', body, 'Bold sans heading'],
    ]
    return pages, served, texts


def with_served_ppi(served: list[ExpectedImage], report: dict[str, Any]) -> list[ExpectedImage]:
    assert len(report['images']) == len(served)
    return [
        ExpectedImage(want.crop, entry['ppi'])
        for want, entry in zip(served, report['images'], strict=True)
    ]


@pytest.mark.parametrize(('standard', 'bleed'), [(PDF_X4, BLEED), (PDF_PLAIN, 0.0)])
def test_three_pages_pass_the_eight_rules(
    program: Path, tmp_path: Path, standard: str, bleed: float
) -> None:
    pages, served, texts = three_pages(bleed)
    path, report = run(program, tmp_path, document(standard, pages))

    findings = check_all(
        path,
        standard=standard,
        bleed=bleed > 0,
        images=with_served_ppi(served, report),
        texts=texts,
    )
    assert findings == []
    assert report['pages'] == 3
    assert report['bytes'] == path.stat().st_size
    assert report['texts_shrunk'] == report['texts_cut'] == report['texts_unprintable'] == []


@pytest.mark.parametrize(('standard', 'bleed'), [(PDF_X4, BLEED), (PDF_PLAIN, 0.0)])
def test_boxes_equal_the_document_within_a_hundredth_of_a_millimetre(
    program: Path, tmp_path: Path, standard: str, bleed: float
) -> None:
    pages, _, _ = three_pages(bleed)
    path, _ = run(program, tmp_path, document(standard, pages))

    side = TRIM + 2 * bleed
    for found in page_boxes_mm(path):
        assert found['media'] == pytest.approx((0.0, 0.0, side, side), abs=BOX_TOLERANCE_MM)
        assert found['bleed'] == pytest.approx((0.0, 0.0, side, side), abs=BOX_TOLERANCE_MM)
        assert found['trim'] == pytest.approx(
            (bleed, bleed, bleed + TRIM, bleed + TRIM), abs=BOX_TOLERANCE_MM
        )


def test_a_character_the_font_lacks_is_listed_and_not_drawn(program: Path, tmp_path: Path) -> None:
    items = [text('Zöe 日本', [20, 20, 180, 40]), text('Plain', [20, 50, 180, 70])]
    path, report = run(program, tmp_path, document(PDF_X4, [page(items)]))

    assert report['texts_unprintable'] == [{'page': 1, 'item': 0, 'characters': '日本'}]
    assert check_all(path, texts=[['Zöe ', 'Plain']]) == []


def test_a_text_too_long_for_its_box_is_shrunk_then_cut(program: Path, tmp_path: Path) -> None:
    long_text = 'A caption that is much too long for a box of this size. ' * 12
    items = [text(long_text, [20, 20, 120, 32], 'sans', 14), text('Fits', [20, 60, 120, 75])]
    path, report = run(program, tmp_path, document(PDF_X4, [page(items)]))

    assert [(s['page'], s['item'], s['from_pt'], s['to_pt']) for s in report['texts_shrunk']] == [
        (1, 0, 14.0, 8.0)
    ]
    (cut,) = report['texts_cut']
    assert (cut['page'], cut['item'], cut['size_pt']) == (1, 0, 8.0)
    assert 0 < cut['kept_chars'] < cut['total_chars']
    assert check_all(path) == []
