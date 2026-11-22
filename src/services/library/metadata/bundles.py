"""File bundles: the files of one photo (a Live Photo's video, an edited render, a RAW, an edit
recipe, a sidecar) are members of it and never show up as photos of their own.

Matching is by directory and stem, so the same files always give the same bundles and a renamed
member re-links on the next scan. This module holds the naming rules; the scan reads them
(``scan.py``) and the rows are written through ``src/db/repos/library_files.py``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS, VIDEO_EXTENSIONS


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# ``IMG_E1234`` is the edited render of ``IMG_1234`` (the iPhone's transfer naming).
_EDITED_STEM: Final = re.compile(r'^(IMG_)E(\d+)$', re.IGNORECASE)
# The files a render, a recipe or a sidecar can sit beside, in the order they are tried.
STILL_SUFFIXES: Final = DEFAULT_EXTENSIONS
MOTION_SUFFIXES: Final = VIDEO_EXTENSIONS


def original_stem(stem: str) -> str | None:
    """``IMG_1234`` for ``IMG_E1234`` (the case of the prefix kept), ``None`` for any other stem."""
    found = _EDITED_STEM.match(stem)
    return None if found is None else f'{found.group(1)}{found.group(2)}'


def suffix_variants(suffixes: tuple[str, ...]) -> Iterator[str]:
    """Each suffix as written lower case and as a camera writes it, upper case."""
    for suffix in suffixes:
        yield suffix
        yield suffix.upper()


def sibling_names(stem: str, suffixes: tuple[str, ...]) -> list[str]:
    """The file names ``stem`` + a suffix (each in both cases) a sibling can have."""
    return [f'{stem}{suffix}' for suffix in suffix_variants(suffixes)]


def is_member_still(path: Path) -> bool:
    """Whether ``path`` is an edited render (``IMG_E1234.*``) whose original (``IMG_1234.*``, a still
    or a video) is in the same directory. A stat of the sibling candidates: no directory is listed
    and nothing is kept. An ``IMG_E`` file with no original beside it is a photo of its own."""
    original = original_stem(path.stem)
    if original is None:
        return False
    return any(
        (path.parent / name).exists()
        for name in sibling_names(original, (*STILL_SUFFIXES, *MOTION_SUFFIXES))
    )
