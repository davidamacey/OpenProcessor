"""The print program client: argv, report parsing, and every way a run can fail.

``op-print`` is replaced by ``tests/fakes/fake_op_print.py``; no Rust is built here. Every wait is bounded
inside the test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fakes import fake_op_print

from src.clients import hardened_child, print_engine as pe
from src.domain import print_words


PDF_REPORT: dict[str, Any] = {
    'pages': 2,
    'bytes': 4096,
    'images': [
        {
            'page': 1,
            'item': 1,
            'file': 'p001_s1.jpg',
            'width_mm': 216.0,
            'height_mm': 150.0,
            'pixel_width': 2550,
            'pixel_height': 1771,
            'ppi': 300.0,
        }
    ],
    'texts_shrunk': [{'page': 1, 'item': 2, 'from_pt': 11.0, 'to_pt': 9.5}],
    'texts_cut': [{'page': 2, 'item': 0, 'size_pt': 8.0, 'kept_chars': 40, 'total_chars': 90}],
    'texts_unprintable': [{'page': 2, 'item': 1, 'characters': '☃'}],
}
TAG_REPORT: dict[str, Any] = {'files': [{'file': 'a.jpg', 'bytes_in': 100, 'bytes_out': 854}]}


def _spec(tmp_path: Path, **spec: Any) -> Path:
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    return path


def _pdf(tmp_path: Path, **spec: Any) -> pe.PdfReport:
    return pe.render_pdf(
        _spec(tmp_path, **spec),
        tmp_path,
        tmp_path / 'out.pdf',
        timeout_s=10,
        program=fake_op_print.PATH,
        fonts_dir=tmp_path / 'fonts',
        profiles_dir=tmp_path / 'profiles',
    )


def test_a_pdf_run_passes_the_folders_as_options_and_parses_the_report(tmp_path: Path) -> None:
    report = _pdf(tmp_path, mode='ok', report=PDF_REPORT)
    assert report.pages == 2
    assert report.images[0].ppi == 300.0
    assert report.texts_shrunk[0].to_pt == 9.5
    assert report.texts_cut[0].kept_chars == 40
    assert report.texts_unprintable[0].characters == '☃'
    argv = json.loads((tmp_path / 'out.pdf').read_text())
    assert argv == [
        'pdf',
        '--document',
        str(tmp_path / 'spec.json'),
        '--input',
        str(tmp_path),
        '--fonts',
        str(tmp_path / 'fonts'),
        '--profiles',
        str(tmp_path / 'profiles'),
        '--output',
        str(tmp_path / 'out.pdf'),
    ]


def test_a_tag_run_parses_its_report(tmp_path: Path) -> None:
    listing = tmp_path / 'list.json'
    pe.write_tag_list(listing, ['a.jpg'])
    assert json.loads(listing.read_text()) == {'version': 1, 'files': ['a.jpg']}
    listing.write_text(json.dumps({'mode': 'ok', 'report': TAG_REPORT}))
    out = tmp_path / 'tagged'
    out.mkdir()
    report = pe.tag_jpegs(
        listing,
        tmp_path,
        out,
        timeout_s=10,
        program=fake_op_print.PATH,
        profiles_dir=tmp_path / 'profiles',
    )
    assert report.files[0].bytes_out == 854
    argv = json.loads((out / 'argv.json').read_text())
    assert argv == [
        'tag-jpeg',
        '--list',
        str(listing),
        '--input',
        str(tmp_path),
        '--profiles',
        str(tmp_path / 'profiles'),
        '--output',
        str(out),
    ]


def test_the_programs_error_becomes_a_typed_error_with_a_served_sentence(tmp_path: Path) -> None:
    error = {
        'code': 'image_aspect',
        'message': 'the image differs from its box by 3 percent',
        'page': 4,
        'item': 2,
        'file': 'p004_s1.jpg',
    }
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode='error', error=error)
    assert caught.value.code == 'image_aspect'
    assert (caught.value.page, caught.value.item, caught.value.file) == (4, 2, 'p004_s1.jpg')
    assert caught.value.sentence == print_words.ENGINE_ERROR_WORDS['image_aspect']
    assert caught.value.log_message == error['message']
    assert 'p004' not in caught.value.sentence


def test_every_code_the_program_can_print_has_a_sentence() -> None:
    rust = (
        Path(__file__).resolve().parents[2] / 'engine/crates/op_print/src/report.rs'
    ).read_text()
    start = rust.index('pub fn as_str')
    codes = {
        part.split('"')[1] for part in rust[start:].split('=>')[1:] if part.lstrip().startswith('"')
    }
    assert 'image_aspect' in codes
    assert codes <= set(print_words.ENGINE_ERROR_WORDS)
    assert {'engine_failed', 'timeout', 'cancelled', 'unavailable'} <= set(
        print_words.ENGINE_ERROR_WORDS
    )


def test_a_code_the_client_does_not_know_is_a_generic_failure(tmp_path: Path) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode='error', error={'code': 'brand_new', 'message': 'x'})
    assert caught.value.code == 'engine_failed'
    assert caught.value.sentence == print_words.ENGINE_ERROR_WORDS['engine_failed']


@pytest.mark.parametrize('mode', ['garbage', 'crash'])
def test_a_failure_without_an_error_object_is_a_generic_failure(tmp_path: Path, mode: str) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode=mode)
    assert caught.value.code == 'engine_failed'
    assert caught.value.item is None


def test_the_stderr_tail_is_kept_for_the_log_and_bounded(tmp_path: Path) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode='stderr')
    assert caught.value.stderr_tail.endswith('END\n')
    assert len(caught.value.stderr_tail) <= hardened_child.STDERR_KEEP_BYTES


def test_a_report_that_is_not_the_programs_shape_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode='ok', report={'pages': 'two'})
    assert caught.value.code == 'engine_failed'


def test_a_report_past_the_bound_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        _pdf(tmp_path, mode='big')
    assert caught.value.code == 'engine_failed'


def test_the_timeout_ends_the_run_with_its_own_code(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(pe.PrintEngineError) as caught:
        pe.render_pdf(
            _spec(tmp_path, mode='sleep'),
            tmp_path,
            tmp_path / 'out.pdf',
            timeout_s=1.0,
            program=fake_op_print.PATH,
        )
    assert caught.value.code == 'timeout'
    assert time.monotonic() - started < 10


def test_a_cancel_ends_the_run_with_its_own_code(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(pe.PrintEngineError) as caught:
        pe.render_pdf(
            _spec(tmp_path, mode='sleep'),
            tmp_path,
            tmp_path / 'out.pdf',
            timeout_s=30,
            cancelled=lambda: time.monotonic() - started > 0.5,
            program=fake_op_print.PATH,
        )
    assert caught.value.code == 'cancelled'
    assert time.monotonic() - started < 10


def test_a_missing_program_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(pe.PrintEngineError) as caught:
        pe.render_pdf(
            _spec(tmp_path, mode='ok', report=PDF_REPORT),
            tmp_path,
            tmp_path / 'out.pdf',
            timeout_s=5,
            program=tmp_path / 'no-such-program',
        )
    assert caught.value.code == 'unavailable'


def test_the_asset_folders_are_the_ones_the_image_installs() -> None:
    assert Path('/usr/local/bin/op-print') == pe.PRINT_BIN
    assert Path('/usr/local/share/op-print/fonts') == pe.FONTS_DIR
    assert Path('/usr/local/share/op-print/profiles') == pe.PROFILES_DIR


def _asks(count: int) -> list[pe.GroundAsk]:
    return [pe.GroundAsk('a.jpg', 0.1, 0.5, 0.9, 1.0, cols=4 + i % 3, rows=2) for i in range(count)]


def test_a_ground_run_writes_the_request_and_returns_one_grid_per_ask(tmp_path: Path) -> None:
    request = tmp_path / 'ground.json'
    grids = pe.ground_cells(request, _asks(3), tmp_path, timeout_s=10, program=fake_op_print.PATH)
    assert [len(g) for g in grids] == [8, 10, 12]
    sent = json.loads(request.read_text())
    assert sent['version'] == 1
    assert sent['regions'][1] == {
        'file': 'a.jpg',
        'left': 0.1,
        'top': 0.5,
        'right': 0.9,
        'bottom': 1.0,
        'cols': 5,
        'rows': 2,
    }


def test_many_asks_go_to_the_program_in_batches_and_come_back_in_order(tmp_path: Path) -> None:
    request = tmp_path / 'ground.json'
    asks = _asks(pe.GROUND_BATCH * 2 + 5)
    grids = pe.ground_cells(request, asks, tmp_path, timeout_s=10, program=fake_op_print.PATH)
    assert [len(g) for g in grids] == [a.cols * a.rows for a in asks]
    calls = (tmp_path / 'ground.json.calls').read_text().split()
    assert calls == [str(pe.GROUND_BATCH), str(pe.GROUND_BATCH), '5']
