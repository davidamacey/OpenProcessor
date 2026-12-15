"""The one table of accepted file types, read from ``examples/formats/accepted.tsv``.

Every list of extensions the product keeps (the photo walker's, the upload dialog's, the library's
video, track, sidecar and camera RAW names) is made from this table, and the Rust side embeds the
same file (``engine/crates/op_config/src/formats.rs``). A type is added by adding a row, nowhere else.

The table names the decoder library per photo type; the engine still decides by content, and the
extension is only the name a file is listed and offered by.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, get_args


Kind = Literal['photo', 'video', 'track', 'member', 'raw']
KINDS: Final[tuple[Kind, ...]] = get_args(Kind)
TABLE_PATH: Final[Path] = (
    Path(__file__).resolve().parents[2] / 'examples' / 'formats' / 'accepted.tsv'
)
_HEADER: Final[str] = 'extension\tmedia_type\tkind\tdecoder\tnote'
_COLUMNS: Final[int] = 5


class FormatTableError(ValueError):
    """The table is malformed; the message names the line."""


@dataclass(frozen=True)
class FormatRow:
    """One accepted file type."""

    extension: str
    media_type: str
    kind: Kind
    decoder: str
    note: str


def _row(line_no: int, line: str) -> FormatRow:
    cells = line.split('\t')
    if len(cells) != _COLUMNS:
        raise FormatTableError(f'line {line_no}: {len(cells)} columns, want {_COLUMNS}')
    extension, media_type, kind, decoder, note = cells
    if not (
        extension.startswith('.')
        and len(extension) > 1
        and extension == extension.lower()
        and extension[1:].isalnum()
    ):
        raise FormatTableError(
            f'line {line_no}: extension {extension!r} is not a lower-case suffix'
        )
    checked = next((k for k in KINDS if k == kind), None)
    if checked is None:
        raise FormatTableError(f'line {line_no}: kind {kind!r} is not one of {", ".join(KINDS)}')
    if not (media_type and decoder and note):
        raise FormatTableError(f'line {line_no}: media_type, decoder and note may not be empty')
    return FormatRow(extension, media_type, checked, decoder, note)


def parse_table(text: str) -> tuple[FormatRow, ...]:
    """The rows of a table text; every malformed line is refused by name."""
    rows: list[FormatRow] = []
    seen_header = False
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith('#'):
            continue
        if not seen_header:
            if line != _HEADER:
                raise FormatTableError(f'line {line_no}: header must be {_HEADER!r}')
            seen_header = True
            continue
        row = _row(line_no, line)
        if any(r.extension == row.extension for r in rows):
            raise FormatTableError(f'line {line_no}: {row.extension} is listed twice')
        rows.append(row)
    if not rows:
        raise FormatTableError('the table has no rows')
    return tuple(rows)


ROWS: Final[tuple[FormatRow, ...]] = parse_table(TABLE_PATH.read_text(encoding='utf-8'))


def rows_of_kind(kind: Kind) -> tuple[FormatRow, ...]:
    """The rows of one kind, in table order."""
    return tuple(r for r in ROWS if r.kind == kind)


def extensions_of_kind(kind: Kind) -> tuple[str, ...]:
    """The extensions of one kind, in table order."""
    return tuple(r.extension for r in rows_of_kind(kind))


def photo_extensions() -> tuple[str, ...]:
    """The photo extensions: what a folder walk lists."""
    return extensions_of_kind('photo')


def upload_extensions() -> tuple[str, ...]:
    """What an upload may offer: every photo type, every camera RAW type and every video type (a video is
    kept and registered as a library item, never decoded as a picture)."""
    return (
        *extensions_of_kind('photo'),
        *extensions_of_kind('raw'),
        *extensions_of_kind('video'),
    )


def extensions_of_decoder(decoder: str) -> tuple[str, ...]:
    """The extensions a decoder reads (``tiff`` names the TIFF family)."""
    return tuple(r.extension for r in ROWS if r.decoder == decoder)
