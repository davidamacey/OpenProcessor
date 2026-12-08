"""The ``ocr`` branch's optional one-line reader on the plan wire (``OcrSpec.line_reader``).

Kept apart from :mod:`src.domain.frame_engine_wire` (one concern, one file); the native parser
(``engine/crates/frame_engine/src/wire/plan/line_reader.rs``) is held to the same bounds by the plan cases
(``scripts/codegen/frame_engine_plan_cases.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


LINE_READER_FIELDS = frozenset({'model', 'height', 'width', 'alphabet', 'pad_char'})
SIDE_RANGE = (8, 512)
ALPHABET_LEN = (2, 256)

LineReaderFault = Literal['bad_field', 'missing_field', 'unknown_field']


@dataclass(frozen=True)
class LineReaderSpec:
    """A one-line reader for the ``ocr`` branch: the whole picture is one line, stretched to
    ``width`` x ``height`` as uint8 RGB planes (input ``x``), read in one call of ``model`` and
    decoded from its per-slot ``indices`` (INT32 ``[1, slots]``) and ``scores`` (FP32, their
    probability). Slot ``i`` is ``alphabet[indices[i]]``; a ``pad_char`` slot is empty. The branch
    then makes no detector call: its answer is one row whose quad is the picture's corners and whose
    ``ocr_det_scores`` value is 1.0 (no detector scored it), or no row when every slot is empty."""

    model: str
    height: int
    width: int
    alphabet: str
    pad_char: str


class LineReaderFieldError(ValueError):
    """A line reader field the plan codec refuses: ``fault`` and the dotted field name."""

    def __init__(self, fault: LineReaderFault, detail: str) -> None:
        self.fault: LineReaderFault = fault
        self.detail = detail
        super().__init__(f'{fault}: {detail}')


def _bad(field: str) -> LineReaderFieldError:
    return LineReaderFieldError('bad_field', f'ocr.line_reader.{field}')


def _text(body: dict[str, Any], field: str) -> str:
    if field not in body:
        raise LineReaderFieldError('missing_field', f'ocr.line_reader.{field}')
    value = body[field]
    if not isinstance(value, str) or not value:
        raise _bad(field)
    return value


def _side(body: dict[str, Any], field: str) -> int:
    if field not in body:
        raise LineReaderFieldError('missing_field', f'ocr.line_reader.{field}')
    value = body[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad(field)
    if not SIDE_RANGE[0] <= value <= SIDE_RANGE[1]:
        raise _bad(field)
    return value


def parse_line_reader(raw: Any) -> LineReaderSpec:
    """The reader a plan's ``ocr.line_reader`` object states.

    Raises:
        LineReaderFieldError: the object, a field or a bound is refused (fields are checked in
            the order alphabet, pad_char, model, height, width, as the native parser does).
    """
    if not isinstance(raw, dict):
        raise LineReaderFieldError('bad_field', 'ocr.line_reader')
    if extra := set(raw) - LINE_READER_FIELDS:
        raise LineReaderFieldError('unknown_field', f'ocr.line_reader.{sorted(extra)[0]}')
    alphabet = _text(raw, 'alphabet')
    pad_char = _text(raw, 'pad_char')
    if not ALPHABET_LEN[0] <= len(alphabet) <= ALPHABET_LEN[1] or len(set(alphabet)) != len(
        alphabet
    ):
        raise _bad('alphabet')
    if len(pad_char) != 1 or pad_char not in alphabet:
        raise _bad('pad_char')
    return LineReaderSpec(
        model=_text(raw, 'model'),
        height=_side(raw, 'height'),
        width=_side(raw, 'width'),
        alphabet=alphabet,
        pad_char=pad_char,
    )
