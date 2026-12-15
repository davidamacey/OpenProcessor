"""The one table of accepted file types (``examples/formats/accepted.tsv``) and what is made from it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from _scan import parsed, sources, text as source_text

from src.config.curation import CurationConfig
from src.domain import accepted_formats as table
from src.domain.accepted_formats import (
    FormatTableError,
    parse_table,
    photo_extensions,
    rows_of_kind,
    upload_extensions,
)


ROOT = Path(__file__).resolve().parents[2]
HEADER = 'extension\tmedia_type\tkind\tdecoder\tnote\n'


def test_every_row_is_well_formed_and_listed_once() -> None:
    rows = table.ROWS
    assert len({r.extension for r in rows}) == len(rows)
    assert all(re.fullmatch(r'\.[a-z0-9]+', r.extension) for r in rows)
    assert {r.kind for r in rows} == {'photo', 'video', 'track', 'member', 'raw'}
    assert all(r.media_type for r in rows)


def test_the_new_photo_formats_are_in_the_table() -> None:
    photos = set(photo_extensions())
    assert {
        '.avif',
        '.jxl',
        '.jp2',
        '.j2k',
        '.psd',
        '.svg',
        '.mpo',
        '.insp',
        '.tif',
        '.tiff',
    } <= photos
    assert {'.jpg', '.jpeg', '.png', '.heic', '.heif'} == set(photo_extensions()[:5])


def test_the_lists_the_code_reads_are_the_tables_kinds() -> None:
    from src.domain.raw_formats import RAW_SUFFIXES, TIFF_SUFFIXES
    from src.services.curation.bulk_ingest import limits

    assert photo_extensions() == limits.DEFAULT_EXTENSIONS
    assert tuple(r.extension for r in rows_of_kind('video')) == limits.VIDEO_EXTENSIONS
    assert tuple(r.extension for r in rows_of_kind('track')) == limits.TRACK_EXTENSIONS
    assert tuple(r.extension for r in rows_of_kind('raw')) == RAW_SUFFIXES
    assert (
        *(r.extension for r in rows_of_kind('member')),
        *RAW_SUFFIXES,
    ) == limits.MEMBER_EXTENSIONS
    assert set(TIFF_SUFFIXES) == {r.extension for r in table.ROWS if r.decoder == 'tiff'}
    assert CurationConfig().upload_accepted_extensions == upload_extensions()
    assert upload_extensions() == (
        *photo_extensions(),
        *(r.extension for r in rows_of_kind('raw')),
        *limits.VIDEO_EXTENSIONS,
    )


def test_the_raw_names_are_the_tables_raw_rows() -> None:
    from src.domain.raw_formats import RAW_CANDIDATE_SUFFIXES, RAW_SUFFIXES, TIFF_SUFFIXES

    assert tuple(r.extension for r in rows_of_kind('raw')) == RAW_SUFFIXES
    assert not {'.tif', '.tiff'} & set(RAW_SUFFIXES)
    assert set(RAW_CANDIDATE_SUFFIXES) == {*RAW_SUFFIXES, *TIFF_SUFFIXES}


def test_a_camera_raw_is_uploadable_and_read_by_libraw_alone() -> None:
    raw = tuple(r.extension for r in rows_of_kind('raw'))
    assert set(raw) <= set(upload_extensions())
    assert {r.decoder for r in rows_of_kind('raw')} == {'libraw'}
    assert table.extensions_of_decoder('libraw') == raw


def test_an_upload_setting_may_only_narrow_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_UPLOAD_ACCEPTED_EXTENSIONS', ' .PNG, .avif ,')
    assert CurationConfig.from_env().upload_accepted_extensions == ('.png', '.avif')
    monkeypatch.setenv('OP_UPLOAD_ACCEPTED_EXTENSIONS', '.mov,.mp4')
    assert CurationConfig.from_env().upload_accepted_extensions == ('.mov', '.mp4')
    monkeypatch.setenv('OP_UPLOAD_ACCEPTED_EXTENSIONS', '.cr2,.dng,.jpg')
    assert CurationConfig.from_env().upload_accepted_extensions == ('.cr2', '.dng', '.jpg')
    for widened in ('.jpg,.docx', '.mkv', '.xmp', ','):
        monkeypatch.setenv('OP_UPLOAD_ACCEPTED_EXTENSIONS', widened)
        with pytest.raises(ValueError, match='OP_UPLOAD_ACCEPTED_EXTENSIONS'):
            CurationConfig.from_env()


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('extension\tkind\n.a\tphoto\n', 'header'),
        (HEADER + '.a\timage/a\tphoto\tx\n', 'columns'),
        (HEADER + '.a\timage/a\tphoto\tx\t\n', 'note'),
        (HEADER + 'a\timage/a\tphoto\tx\tn\n', 'extension'),
        (HEADER + '.A\timage/a\tphoto\tx\tn\n', 'extension'),
        (HEADER + '.a\timage/a\tpicture\tx\tn\n', 'kind'),
        (HEADER + '.a\timage/a\tphoto\tx\tn\n.a\timage/a\tphoto\tx\tn\n', 'twice'),
        (HEADER, 'no rows'),
    ],
)
def test_a_malformed_table_is_refused_by_name(text: str, message: str) -> None:
    with pytest.raises(FormatTableError, match=message):
        parse_table(text)


_PHOTO_TYPES = {r.extension: r.media_type for r in table.ROWS if r.kind == 'photo'}
_LISTS_OF_EXTENSIONS = re.compile(r'\s*(\.\w+\s*,\s*)+\.\w+\s*')
_RUST_LITERAL = re.compile(r'"[^"\n]*"')
_RUST_ARRAY = re.compile(r'\[[^\[\]]*\]')
# the reader of the table is the one place that may name a photo type
_READERS = {'src/domain/accepted_formats.py', 'engine/crates/op_config/src/formats.rs'}


def _formats_named(extensions: list[str]) -> int:
    """How many different photo formats (media types) a literal names."""
    return len({_PHOTO_TYPES[e.lower()] for e in extensions if e.lower() in _PHOTO_TYPES})


def _python_lists(path: Path) -> list[int]:
    import ast

    if not any(
        extension in source_text(path).lower() for extension in _PHOTO_TYPES
    ):  # a format is spelled
        return []
    tree = parsed(path)
    lines = []
    for node in ast.walk(tree):
        strings: list[str] = []
        line = getattr(node, 'lineno', 0)
        if isinstance(node, ast.Set | ast.Tuple | ast.List):
            strings = [
                e.value
                for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _LISTS_OF_EXTENSIONS.fullmatch(node.value)
        ):
            strings = [s.strip() for s in node.value.split(',')]
        if _formats_named(strings) >= 3:
            lines.append(line)
    return lines


def _rust_lists(path: Path) -> list[int]:
    text = source_text(path)
    lines = []
    for match in _RUST_LITERAL.finditer(text):
        body = match.group(0).strip('"')
        if _LISTS_OF_EXTENSIONS.fullmatch(body) and _formats_named(body.split(',')) >= 3:
            lines.append(text[: match.start()].count('\n') + 1)
    for match in _RUST_ARRAY.finditer(text):
        named = re.findall(r'"(\.\w+)"', match.group(0))
        if _formats_named(named) >= 3:
            lines.append(text[: match.start()].count('\n') + 1)
    return lines


def test_no_second_list_of_accepted_extensions_exists() -> None:
    """A literal that names three or more different photo formats, in the product's Python or
    Rust, is a second list that can drift from the table. (Dataset and benchmark scripts under
    ``scripts/`` pick files for their own purpose and are not product lists.)"""
    found = []
    for base, pattern in (('src', '*.py'), ('engine', '*.rs')):
        for path in sources(ROOT / base, pattern=pattern):
            rel = path.relative_to(ROOT)
            if rel.as_posix() in _READERS or 'target' in rel.parts:
                continue
            lister = _python_lists if pattern == '*.py' else _rust_lists
            found += [f'{rel}:{line}' for line in lister(path)]
    assert found == [], 'a second list of accepted extensions: ' + ', '.join(found)
