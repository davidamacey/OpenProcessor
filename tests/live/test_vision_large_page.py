"""A made A4 page of small print at 300 dots per inch (``_vision_page.py``), read on a real engine: the
engine shrinks a picture to 1920 pixels on its long side, so the client cuts the page into strips
(``pages.cut``) and joins what was read (``pages.join``). Each line of the page comes back once.

Needs the real-engine stack (``docker/test/compose.real-engine.yml``, tier ``py-gpu``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from openprocessor_vision import pages, pb

from ._vision_engine import CALL_S, Engine, open_engine
from ._vision_page import Reading, compare, sheet


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live


@pytest.fixture(scope='module')
def engine(api: Any) -> Iterator[Engine]:
    yield from open_engine()


def test_each_line_of_a_large_page_is_read_once(engine: Engine) -> None:
    image, expected = sheet()
    strips = pages.cut(image)
    assert len(strips) > 1, 'the page was not cut'
    request = pb.TextRequest(
        images=[pb.ImageSource(content=strip.content) for strip in strips], spec=pb.TextSpec()
    )
    answer = engine.client.stub.Text(request, timeout=CALL_S)
    assert not any(page.result.truncated for page in answer.pages), 'a strip has more lines'
    assert compare(expected, pages.join(strips, answer.pages)) == Reading([], [], [])
