"""The client of ``op-print``, the program that writes a print PDF, tags print JPEGs and measures the ground
under captions.

Python opens no photo: the program reads the crop files, embeds them as they are, writes the PDF and answers
the luminance of the part of a crop that lies under a caption
(``engine/crates/op_print``, ``INTERFACE.md`` section 7). This module only runs it, as a hardened child
(``src/clients/hardened_child.py``: timeout, cancel, scrubbed environment, bounded stderr), and turns
its one JSON line on stdout into a typed report or a :class:`PrintEngineError`.

The program's own message may name a file or a path: it is kept for the job log (``log_message``) and
never served. What is served is :attr:`PrintEngineError.sentence`, a sentence of
``src/domain/print_words.py`` chosen by the closed ``code``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from src.clients.hardened_child import (
    ChildUnavailableError,
    RunResult,
    launch_prefix,
    run_command,
    scrubbed_env,
)
from src.domain.print_words import ENGINE_ERROR_WORDS


#: Where the API image installs the program and its fonts and profiles (``Dockerfile``, stage ``api``).
PRINT_BIN: Final = Path('/usr/local/bin/op-print')
ASSETS_DIR: Final = Path('/usr/local/share/op-print')
FONTS_DIR: Final = ASSETS_DIR / 'fonts'
PROFILES_DIR: Final = ASSETS_DIR / 'profiles'

#: ``version`` of the list file ``tag-jpeg`` reads.
TAG_LIST_VERSION: Final = 1
#: ``version`` of the request file ``ground`` reads.
GROUND_REQUEST_VERSION: Final = 1
#: Room for the report of a full book (4,000 images at about 200 bytes each, and the text lists).
REPORT_KEEP_BYTES: Final = 4 * 1024 * 1024
#: Asks one ``ground`` call carries: at most 6,400 cells each, so the program's 2,000,000-cell bound is never met.
GROUND_BATCH: Final = 200
#: Room for the answer of one ``ground`` call: 2,000,000 cells at about 24 bytes each.
GROUND_KEEP_BYTES: Final = 48 * 1024 * 1024
_ENV_NAMES: Final = ('PATH',)


class _Wire(BaseModel):
    """Reports are the program's own output: a field it does not name, or one it lacks, fails closed."""

    model_config = ConfigDict(frozen=True, extra='forbid')


class ImageReport(_Wire):
    """One placed image: page 1-based, item 0-based in the page's items, ppi along the box's long side."""

    page: int
    item: int
    file: str
    width_mm: float
    height_mm: float
    pixel_width: int
    pixel_height: int
    ppi: float


class TextShrunk(_Wire):
    """A text set smaller than asked."""

    page: int
    item: int
    from_pt: float
    to_pt: float


class TextCut(_Wire):
    """A text cut with an ellipsis at its smallest size."""

    page: int
    item: int
    size_pt: float
    kept_chars: int
    total_chars: int


class TextUnprintable(_Wire):
    """A text with characters the font cannot draw (each listed once)."""

    page: int
    item: int
    characters: str


class PdfReport(_Wire):
    """What ``op-print pdf`` wrote."""

    pages: int
    bytes: int
    images: list[ImageReport]
    texts_shrunk: list[TextShrunk]
    texts_cut: list[TextCut]
    texts_unprintable: list[TextUnprintable]


class TaggedFile(_Wire):
    """One tagged print JPEG."""

    file: str
    bytes_in: int
    bytes_out: int


class TagReport(_Wire):
    """What ``op-print tag-jpeg`` wrote."""

    files: list[TaggedFile]


class GroundReport(_Wire):
    """What ``op-print ground`` measured: for each ask, in order, the relative luminance of its cells, row by row."""

    cells: list[list[float]]


@dataclass(frozen=True)
class GroundAsk:
    """One part of one crop file: its edges as fractions of the file's width and height, and the grid of cells
    (``cols`` across, ``rows`` down, each 1 to 256) the program averages it to."""

    file: str
    left: float
    top: float
    right: float
    bottom: float
    cols: int
    rows: int


class _ErrorBody(_Wire):
    code: str
    message: str
    page: int | None = None
    item: int | None = None
    file: str | None = None


class PrintEngineError(Exception):
    """The program refused, failed, timed out, was cancelled or is not installed.

    ``code`` is one of the program's codes (``engine/crates/op_print/src/report.rs``) or one of the client's
    ``engine_failed``, ``timeout``, ``cancelled`` and ``unavailable``; ``page``, ``item`` and ``file``
    name what the program refused. ``log_message`` and ``stderr_tail`` are for the job log only.
    """

    def __init__(
        self,
        code: str,
        *,
        log_message: str = '',
        page: int | None = None,
        item: int | None = None,
        file: str | None = None,
        stderr_tail: str = '',
    ) -> None:
        if code not in ENGINE_ERROR_WORDS:
            log_message = f'unknown code {code!r}: {log_message}'
            code = 'engine_failed'
        super().__init__(f'{code}: {log_message}')
        self.code = code
        self.log_message = log_message
        self.page = page
        self.item = item
        self.file = file
        self.stderr_tail = stderr_tail

    @property
    def sentence(self) -> str:
        """The plain-English sentence to serve for this failure."""
        return ENGINE_ERROR_WORDS[self.code]


def write_tag_list(path: Path, files: Sequence[str]) -> None:
    """Writes the list file ``tag-jpeg`` reads: names of crop files relative to its input folder."""
    path.write_text(
        json.dumps({'version': TAG_LIST_VERSION, 'files': list(files)}), encoding='utf-8'
    )


def write_ground_request(path: Path, asks: Sequence[GroundAsk]) -> None:
    """Writes the request file ``ground`` reads: the parts of crop files to measure."""
    path.write_text(
        json.dumps({'version': GROUND_REQUEST_VERSION, 'regions': [asdict(a) for a in asks]}),
        encoding='utf-8',
    )


def render_pdf(
    document: Path,
    input_dir: Path,
    output: Path,
    *,
    timeout_s: float,
    cancelled: Callable[[], bool] | None = None,
    program: Path = PRINT_BIN,
    fonts_dir: Path = FONTS_DIR,
    profiles_dir: Path = PROFILES_DIR,
) -> PdfReport:
    """Runs ``op-print pdf`` on a ``print_render/1`` document file and the crop files of ``input_dir``.

    Raises:
        PrintEngineError: the program refused or failed (its code and item), ran out of ``timeout_s``,
            was ``cancelled``, or cannot be started here.
    """
    args = [
        'pdf',
        '--document',
        str(document),
        '--input',
        str(input_dir),
        '--fonts',
        str(fonts_dir),
        '--profiles',
        str(profiles_dir),
        '--output',
        str(output),
    ]
    return _parse(PdfReport, _run(program, args, timeout_s, cancelled))


def tag_jpegs(
    listing: Path,
    input_dir: Path,
    output_dir: Path,
    *,
    timeout_s: float,
    cancelled: Callable[[], bool] | None = None,
    program: Path = PRINT_BIN,
    profiles_dir: Path = PROFILES_DIR,
) -> TagReport:
    """Runs ``op-print tag-jpeg``: each file of the list (see :func:`write_tag_list`) is copied from
    ``input_dir`` to the existing ``output_dir`` with the sRGB profile and a 300 ppi density.

    Raises:
        PrintEngineError: as for :func:`render_pdf`.
    """
    args = [
        'tag-jpeg',
        '--list',
        str(listing),
        '--input',
        str(input_dir),
        '--profiles',
        str(profiles_dir),
        '--output',
        str(output_dir),
    ]
    return _parse(TagReport, _run(program, args, timeout_s, cancelled))


def ground_cells(
    request: Path,
    asks: Sequence[GroundAsk],
    input_dir: Path,
    *,
    timeout_s: float,
    cancelled: Callable[[], bool] | None = None,
    program: Path = PRINT_BIN,
) -> list[list[float]]:
    """Runs ``op-print ground``: writes ``asks`` to the file ``request`` and returns, for each, the relative
    luminance (WCAG 2.x, 0 to 1) of its cells, row by row, measured on the crop files of ``input_dir``.

    Raises:
        PrintEngineError: as for :func:`render_pdf`, or ``engine_failed`` when the answer does not hold one grid
            of ``cols * rows`` cells per ask.
    """
    args = ['ground', '--request', str(request), '--input', str(input_dir)]
    grids: list[list[float]] = []
    for start in range(0, len(asks), GROUND_BATCH):
        batch = asks[start : start + GROUND_BATCH]
        write_ground_request(request, batch)
        answer = _run(program, args, timeout_s, cancelled, GROUND_KEEP_BYTES)
        cells = _parse(GroundReport, answer).cells
        if [len(g) for g in cells] != [a.cols * a.rows for a in batch]:
            raise PrintEngineError(
                'engine_failed', log_message='the ground answers are not the asked grids'
            )
        grids.extend(cells)
    return grids


def _run(
    program: Path,
    args: list[str],
    timeout_s: float,
    cancelled: Callable[[], bool] | None,
    keep_bytes: int = REPORT_KEEP_BYTES,
) -> bytes:
    """The program's stdout when it succeeded; every other end is a :class:`PrintEngineError`."""
    if not os.access(program, os.X_OK):
        raise PrintEngineError('unavailable', log_message=f'{program} is not an executable')
    try:
        result = run_command(
            [*launch_prefix(), str(program), *args],
            env=scrubbed_env(_ENV_NAMES),
            timeout_s=timeout_s,
            cancelled=cancelled,
            collect_stdout_bytes=keep_bytes,
        )
    except ChildUnavailableError as exc:
        raise PrintEngineError('unavailable', log_message=str(exc)) from exc
    if result.cancelled:
        raise PrintEngineError('cancelled', stderr_tail=result.stderr_tail)
    if result.timed_out:
        raise PrintEngineError('timeout', stderr_tail=result.stderr_tail)
    if not result.ok:
        raise _failure(result)
    if result.stdout_truncated:
        raise PrintEngineError(
            'engine_failed',
            log_message='the report is longer than the bound',
            stderr_tail=result.stderr_tail,
        )
    return result.stdout


def _parse[R: _Wire](model: type[R], stdout: bytes) -> R:
    try:
        return model.model_validate_json(stdout)
    except ValidationError as exc:
        raise PrintEngineError(
            'engine_failed',
            log_message=f"the report is not the program's shape: {exc.error_count()} errors",
        ) from exc


def _failure(result: RunResult) -> PrintEngineError:
    """The error of a non-zero exit: the program's own JSON error when it printed one."""
    try:
        body = _ErrorBody.model_validate(json.loads(result.stdout)['error'])
    except (ValueError, KeyError, TypeError, ValidationError):
        return PrintEngineError(
            'engine_failed',
            log_message=f'exit {result.returncode} without an error report',
            stderr_tail=result.stderr_tail,
        )
    return PrintEngineError(
        body.code,
        log_message=body.message,
        page=body.page,
        item=body.item,
        file=body.file,
        stderr_tail=result.stderr_tail,
    )
