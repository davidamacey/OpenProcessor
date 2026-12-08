"""Synthetic encoded images shared by the tests."""

from __future__ import annotations

import io

from PIL import Image


def make_jpeg(
    width: int = 320, height: int = 240, color: tuple[int, int, int] = (50, 80, 120)
) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', (width, height), color).save(buf, format='JPEG', quality=85)
    return buf.getvalue()
