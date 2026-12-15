"""The print export under a redaction (plan 15 section 4.12): a slot's crop file leaves covered.

Offline. The boxes move into a crop's own coordinates (:func:`src.domain.redaction.in_crop`), the crop is drawn on with
Pillow and written with no EXIF, the file the program reads is a new file (the engine keeps the cut it linked), and a
photo not yet analyzed stops the export. The export itself on real pictures is checked in the end-to-end run.
"""

from __future__ import annotations

import asyncio
import io
import os
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from src.domain.job_failure import JobFailedError
from src.domain.redaction import Covered, Styles, in_crop
from src.services.library.prints import export_job
from src.services.privacy.redact_boxes import PhotoRedaction
from src.services.privacy.redaction_render import FrameUnreadableError, burn_crop


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.redaction_track import Style


def _box(x1: float, y1: float, x2: float, y2: float, style: Style = 'cover') -> Covered:
    return Covered('face', style, (x1, y1, x2, y2))


def test_a_box_inside_the_crop_is_written_in_the_crops_own_share_of_it() -> None:
    (found,) = in_crop([_box(0.3, 0.2, 0.5, 0.4)], (0.2, 0.0, 0.6, 0.5))
    assert found.kind == 'face'
    assert found.box == pytest.approx((0.25, 0.4, 0.75, 0.8))


def test_a_box_that_crosses_the_crops_edge_is_clipped_and_one_outside_is_left_out() -> None:
    boxes = [_box(0.1, 0.1, 0.3, 0.3), _box(0.7, 0.7, 0.9, 0.9)]
    (found,) = in_crop(boxes, (0.2, 0.2, 0.6, 0.6))
    assert found.box == pytest.approx((0.0, 0.0, 0.25, 0.25))


def test_a_crop_with_no_area_holds_no_box() -> None:
    assert in_crop([_box(0.1, 0.1, 0.3, 0.3)], (0.2, 0.2, 0.2, 0.6)) == []


def _px(picture: Image.Image, x: int, y: int) -> tuple[int, ...]:
    value = picture.getpixel((x, y))
    assert isinstance(value, tuple)
    return value


def _jpeg(color: tuple[int, int, int], size: int = 64) -> bytes:
    out = io.BytesIO()
    exif = Image.Exif()
    exif[0x010F] = 'a camera maker'
    Image.new('RGB', (size, size), color).save(out, 'JPEG', quality=95, exif=exif)
    return out.getvalue()


def test_a_cover_is_black_where_the_box_is_and_the_rest_is_kept_and_no_exif_stays() -> None:
    burned = burn_crop(_jpeg((200, 120, 40)), [_box(0.25, 0.25, 0.75, 0.75)])
    with Image.open(io.BytesIO(burned)) as picture:
        assert _px(picture, 32, 32) == pytest.approx((0, 0, 0), abs=3)
        assert _px(picture, 2, 2) == pytest.approx((200, 120, 40), abs=6)
        assert not picture.getexif()


def test_a_blur_changes_the_pixels_inside_the_box_only() -> None:
    plain = Image.new('RGB', (64, 64), (255, 255, 255))
    for x in range(24, 40):
        for y in range(24, 40):
            plain.putpixel((x, y), (0, 0, 0))
    out = io.BytesIO()
    plain.save(out, 'JPEG', quality=100)
    burned = burn_crop(out.getvalue(), [_box(0.25, 0.25, 0.75, 0.75, 'blur')])
    with Image.open(io.BytesIO(burned)) as picture:
        assert _px(picture, 32, 32)[0] > 60  # the black square was smeared
        assert _px(picture, 2, 2)[0] > 240


def test_bytes_that_are_no_picture_are_refused() -> None:
    with pytest.raises(FrameUnreadableError):
        burn_crop(b'not a picture', [_box(0.1, 0.1, 0.2, 0.2)])


def _need(file: str, photo_key: int, crop: tuple[float, float, float, float]) -> Any:
    return SimpleNamespace(file=file, photo_key=photo_key, crop=crop)


def test_the_file_the_program_reads_is_a_new_file_and_the_engines_cut_is_left_alone(
    tmp_path: Path,
) -> None:
    cache = tmp_path / 'cut.jpg'
    cache.write_bytes(_jpeg((10, 200, 10)))
    inputs = tmp_path / 'in'
    inputs.mkdir()
    os.link(cache, inputs / 'p1s1.jpg')
    before = cache.read_bytes()
    export_job._burn_files(
        [(_need('p1s1.jpg', 7, (0, 0, 1, 1)), [_box(0.25, 0.25, 0.75, 0.75)])], inputs
    )
    assert cache.read_bytes() == before
    with Image.open(inputs / 'p1s1.jpg') as picture:
        assert _px(picture, 32, 32) == pytest.approx((0, 0, 0), abs=3)


def test_a_slot_of_a_photo_with_nothing_to_cover_is_not_touched(tmp_path: Path) -> None:
    (tmp_path / 'p1s1.jpg').write_bytes(_jpeg((1, 2, 3)))
    run: Any = SimpleNamespace(covered={9: [_box(0, 0, 1, 1)]})
    asyncio.run(export_job._burn_inputs(run, [_need('p1s1.jpg', 7, (0, 0, 1, 1))], tmp_path))
    assert (tmp_path / 'p1s1.jpg').read_bytes() == _jpeg((1, 2, 3))


# --- what the export reads of the styles ----------------------------------------------------------------


class _Boxes:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.styles = Styles('blur', 'show')
        self.found: dict[int, PhotoRedaction] = {}
        self.asked: list[Any] = []
        monkeypatch.setattr(export_job.outbound, 'send_styles', self._styles)
        monkeypatch.setattr(export_job, 'redact_for_photos', self._boxes)

    async def _styles(self, _s: Any, _p: Any, sends: str) -> tuple[Styles, int]:
        self.asked.append(sends)
        return self.styles, 1

    async def _boxes(self, _s: Any, _p: Any, keys: Any, by_kind: Any) -> dict[int, PhotoRedaction]:
        self.asked.append((list(keys), dict(by_kind)))
        return self.found


def _run() -> Any:
    @asynccontextmanager
    async def session() -> Any:
        yield object()

    return SimpleNamespace(ctx=SimpleNamespace(session=session), project=uuid.UUID(int=1))


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> _Boxes:
    return _Boxes(monkeypatch)


@pytest.mark.asyncio
async def test_the_export_takes_the_export_styles_and_keeps_only_photos_with_a_box(
    boxes: _Boxes,
) -> None:
    from src.schemas.curation.privacy_display import RedactBox

    box = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
    boxes.found = {1: PhotoRedaction((box,), pending=False), 2: PhotoRedaction((), pending=False)}
    found = await export_job._covered_boxes(_run(), [1, 2])
    assert boxes.asked == ['export', ([1, 2], {'face': 'blur'})]
    assert set(found) == {1}
    assert found[1][0].box == (0.1, 0.1, 0.3, 0.3)


@pytest.mark.asyncio
async def test_with_every_style_show_nothing_is_read_and_nothing_is_covered(boxes: _Boxes) -> None:
    boxes.styles = Styles()
    assert await export_job._covered_boxes(_run(), [1]) == {}
    assert boxes.asked == ['export']


@pytest.mark.asyncio
async def test_a_photo_not_yet_analyzed_stops_the_export(boxes: _Boxes) -> None:
    boxes.found = {1: PhotoRedaction((), pending=True)}
    with pytest.raises(JobFailedError) as stopped:
        await export_job._covered_boxes(_run(), [1])
    assert stopped.value.code == 'redaction_pending'
    assert 'still being checked' in str(stopped.value)
