"""An Apple Live Photo made from a still and a clip: one ``ContentIdentifier`` in the still's Apple maker note and in
the clip's QuickTime ``Keys`` (https://exiftool.org/TagNames/Apple.html,
https://exiftool.org/TagNames/QuickTime.html#Keys). Video set V and the phone gate's seed both write their pairs here.
"""

from __future__ import annotations

from typing import Final


APPLE_MODEL: Final = 'iPhone 15 Pro'


def apple_makernote(content_id: str) -> bytes:
    """An Apple maker note holding only tag 0x0011 ``ContentIdentifier``: the ``Apple iOS`` header, a big-endian IFD
    of one ASCII entry, its value after the IFD; offsets count from the start of the note. ExifTool cannot create the
    tag in a file without a maker note, so the note is written whole."""
    value = content_id.encode('ascii') + b'\x00'
    entry = (
        (0x0011).to_bytes(2, 'big')
        + (2).to_bytes(2, 'big')
        + len(value).to_bytes(4, 'big')
        + (32).to_bytes(4, 'big')
    )
    return b'Apple iOS\x00\x00\x01MM' + (1).to_bytes(2, 'big') + entry + bytes(4) + value


def exiftool_still_args(exiftool: str, still: str, note: str) -> list[str]:
    # -m (ignoreMinorErrors, exiftool.org/exiftool_pod.html): some Commons stills carry an InteropIFD pointer that
    # ExifTool reports as a minor error and would otherwise refuse to rewrite (IMG_0020, 1 Dec 2026).
    return [
        exiftool,
        '-m',
        '-overwrite_original',
        '-Make=Apple',
        f'-Model={APPLE_MODEL}',
        f'-MakerNotes<={note}',
        still,
    ]


def exiftool_clip_args(exiftool: str, clip: str, content_id: str) -> list[str]:
    return [exiftool, '-overwrite_original', f'-Keys:ContentIdentifier={content_id}', clip]
