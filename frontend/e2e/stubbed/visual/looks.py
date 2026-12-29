"""The two looks every browser screen is compared at, and the one way a test compares a screen.

The comparison is `pytest-playwright-visual-snapshot` (`assert_snapshot`): a pixel is a difference when its
colour distance exceeds `threshold` (pixelmatch, YIQ space), and any differing pixel fails the test. The
references are committed under `__snapshots__/<test file>/<test>/`. A change that is wanted is accepted with
`--update-snapshots` and the new pictures are reviewed in the diff before they are committed.
"""

from __future__ import annotations

import pytest


WIDE = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
# One test per look: the id is the reference file's name part.
LOOKS = pytest.mark.parametrize('look', [WIDE, NARROW], ids=['1440', '430'])
# Per-pixel colour distance (0 to 1) above which a pixel differs: below the anti-aliasing noise of one
# browser build, far below any change of a colour, a size or a word.
THRESHOLD = 0.1


# What moves by itself: the frame a video element shows and the spinners and bars of a running analysis.
MOVING = ['video', '[role=progressbar]', '[data-testid=video-analysis-progress]', '.animate-spin']


# A picture the browser gave up on. A tile asks for it again after a few seconds and dims at the end, so what
# the screen looks like then depends on when the picture is taken.
# `decode()` tells it: the 1x1 picture of the stub in a `srcset` has a natural width that rounds to 0.
BROKEN_IMAGES = """Promise.all([...document.images]
    .filter(i => i.checkVisibility() && i.getBoundingClientRect().top < innerHeight)
    .map(i => i.decode().then(() => null, () => i.src)))
    .then(srcs => srcs.filter(Boolean))"""


# Chromium keeps the text line of a `<select>` where the fallback font put it when the web font was not
# loaded yet, one pixel lower or not by the fonts of the machine; a new layout box takes the web font's.
LAY_OUT_SELECTS_AGAIN = """document.querySelectorAll('select').forEach(s => {
    const display = s.style.display;
    s.style.display = 'none';
    s.getBoundingClientRect();
    s.style.display = display;
})"""


def settle(page) -> None:
    """Fonts loaded, every image loaded and decoded, every video sized and two frames painted, so a picture
    is taken of a finished screen. An image's own size can set its box (the review crop), so a picture taken
    before it loads shows another layout: a loaded host did that to the review queue at 430 px."""
    page.evaluate('document.fonts.ready')
    # Only the images in the viewport: a lazy one below it does not load and would never settle.
    page.evaluate(
        """Promise.all([...document.images]
            .filter(i => i.getBoundingClientRect().top < innerHeight)
            .map(i => i.decode().catch(() => undefined)))"""
    )
    page.wait_for_function(
        "[...document.querySelectorAll('video')].every(v => v.readyState >= 1 || v.error)"
    )
    page.evaluate(LAY_OUT_SELECTS_AGAIN)
    page.evaluate('new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


def compare(assert_snapshot, page, name: str) -> None:
    """Settle the page, then compare it with the reference `name`, the moving parts masked."""
    settle(page)
    broken = page.evaluate(BROKEN_IMAGES)
    assert broken == [], f'the stub serves no picture for {broken}'
    assert_snapshot(page, name=name, threshold=THRESHOLD, mask_elements=MOVING)
