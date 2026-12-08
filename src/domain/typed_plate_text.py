"""The rules of a reading a person types for a plate: letters and digits, with spaces, hyphens and dots
between them, at most :data:`MAX_CHARS` characters. The search folds the text to letters and digits
(:func:`src.domain.region_text.normalize`), so ``AB-123`` and ``AB 123`` are found by either."""

from __future__ import annotations

from typing import Final

from src.domain.region_text import normalize


MAX_CHARS: Final = 16
"""Longer than any plate the readers return; a longer text is a mistake."""
_SEPARATORS: Final = frozenset(' -.')


class TypedTextError(ValueError):
    """A typed reading the rules refuse (422): ``code`` is ``text_charset`` or ``text_length``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def checked_text(text: str) -> str:
    """The text trimmed, when it meets the rules.

    Raises:
        TypedTextError: a character other than a letter, a digit, a space, a hyphen or a dot, no
            letter or digit at all, or more than :data:`MAX_CHARS` characters.
    """
    kept = text.strip()
    if len(kept) > MAX_CHARS:
        raise TypedTextError('text_length', f'a plate has at most {MAX_CHARS} characters')
    if any(not (ch.isalnum() or ch in _SEPARATORS) for ch in kept) or not normalize(kept):
        raise TypedTextError(
            'text_charset', 'a plate holds letters and digits, with spaces, hyphens and dots'
        )
    return kept
