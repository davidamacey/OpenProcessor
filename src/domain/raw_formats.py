"""The names of camera RAW files: the files that may be a RAW, which the front then decides by content.

A name is only a candidate. ExifTool's ``File:FileType`` of the content decides whether a file is a
camera RAW (``native/op_media/src/preview.rs``, ``raw_preview`` call): a ``.TIF`` of a Phase One back
is an ``IIQ`` and a plain TIFF is none. The suffixes are the lower-case ``FileType`` names of
ExifTool's camera RAW formats (https://exiftool.org/#supported), so a file the list misses is a file
the library never lists, and a name the list has that ExifTool refuses is reported by name.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Final


#: A camera RAW's own suffixes (ExifTool ``FileType`` names, lower case).
RAW_SUFFIXES: Final[tuple[str, ...]] = (
    '.3fr', '.ari', '.arw', '.cr2', '.cr3', '.crw', '.dcr', '.dng', '.erf', '.fff', '.gpr',
    '.iiq', '.kdc', '.mef', '.mos', '.mrw', '.nef', '.nrw', '.orf', '.ori', '.pef', '.raf',
    '.raw', '.rw2', '.rwl', '.sr2', '.srf', '.srw', '.x3f',
)  # fmt: skip
#: Suffixes of files that are a RAW only sometimes: a TIFF is a RAW when its content says so. A
#: Sinar back's ``.sti`` is a TIFF by ExifTool's ``File:FileType`` (the sensor image sits in a later
#: directory), so it is named here and decoded as the TIFF it is.
TIFF_SUFFIXES: Final[tuple[str, ...]] = ('.tif', '.tiff', '.sti')
RAW_CANDIDATE_SUFFIXES: Final[tuple[str, ...]] = (*RAW_SUFFIXES, *TIFF_SUFFIXES)


def is_raw_candidate(key: str) -> bool:
    """Whether the file named ``key`` may be a camera RAW, by its last suffix in either case."""
    return PurePosixPath(key).suffix.lower() in RAW_CANDIDATE_SUFFIXES
