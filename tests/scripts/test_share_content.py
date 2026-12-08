"""A zip entry is judged by what it holds, not by its name (lane c15-kit3)."""

from __future__ import annotations

import io

from PIL import Image

from scripts.bench import _share_content as content


def jpeg(
    colour: tuple[int, int, int], size: tuple[int, int] = (16, 16), exif: bytes = b''
) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', size, colour).save(out, 'JPEG', quality=95, exif=exif)
    return out.getvalue()


def test_an_entry_with_the_bytes_of_a_planted_photo_is_found_under_any_name() -> None:
    never = jpeg((200, 10, 10))
    found = content.leaked_entries(
        {'photo-1.jpg': jpeg((10, 200, 10)), 'photo-2.jpg': never}, {'hidden-000.jpg': never}
    )
    assert found == ['photo-2.jpg is the content of hidden-000.jpg']


def test_an_entry_whose_tags_were_rewritten_is_found_by_its_pixels() -> None:
    exif = Image.Exif()
    exif[0x010F] = 'Maker'
    stored, stripped = jpeg((200, 10, 10), exif=exif.tobytes()), jpeg((200, 10, 10))
    assert stored != stripped  # the rewrite changes the bytes ...
    found = content.leaked_entries({'photo-3.jpg': stripped}, {'planted.jpg': stored})
    assert found == [
        'photo-3.jpg is the content of planted.jpg'
    ]  # ... and the pixels still say whose picture it is


def test_a_picture_nobody_planted_is_not_a_leak_even_at_the_same_size() -> None:
    assert (
        content.leaked_entries({'photo-1.jpg': jpeg((10, 200, 10))}, {'p.jpg': jpeg((200, 10, 10))})
        == []
    )


def test_a_file_that_is_no_picture_is_compared_by_bytes_only() -> None:
    clip = b'\x00\x00\x00\x18ftypmp42 not a picture'
    assert content.leaked_entries({'photo-9.mp4': clip}, {'clip.mp4': clip}) == [
        'photo-9.mp4 is the content of clip.mp4'
    ]
    assert content.leaked_entries({'photo-9.mp4': clip + b'x'}, {'clip.mp4': clip}) == []
