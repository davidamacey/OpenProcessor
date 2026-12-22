"""Where a picture is painted and where the rectangles over it were drawn, in CSS pixels.

jsdom does no layout, so both tiers measure in the browser. An `object-contain` image centres its
natural shape inside its own box (https://developer.mozilla.org/en-US/docs/Web/CSS/object-fit);
`bbox` shares are of that painted shape, not of the box around it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


_MEASURE = """
([root, imgSelector, boxSelector]) => {
  const scope = document.querySelector(root);
  const img = scope?.querySelector(imgSelector);
  if (!img || !img.complete || !img.naturalWidth) return null;
  const r = img.getBoundingClientRect();
  const s = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
  const width = img.naturalWidth * s;
  const height = img.naturalHeight * s;
  const picture = {
    x: r.x + (r.width - width) / 2, y: r.y + (r.height - height) / 2, width, height,
  };
  const drawn = [...scope.querySelectorAll(boxSelector)].map((el) => {
    const b = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    // A box narrower than its own borders is painted at the borders' width.
    const minWidth = parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth);
    const minHeight = parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
    return {
      cropId: el.getAttribute('data-crop-id'), x: b.x, y: b.y, width: b.width, height: b.height,
      minWidth: minWidth || 0, minHeight: minHeight || 0,
    };
  });
  return { picture, drawn };
}
"""


def measure(
    page: Any, root: str, img: str, box: str, expected: int, timeout: float
) -> dict[str, Any]:
    """The painted picture and the drawn rectangles, once the image has loaded and `expected`
    rectangles are in the page."""
    args = [root, img, box]
    page.wait_for_function(
        f'(a) => {{ const m = ({_MEASURE})(a); return !!m && m.drawn.length === {expected}; }}',
        arg=args,
        timeout=timeout,
    )
    result: dict[str, Any] = page.evaluate(_MEASURE, args)
    return result


def assert_on_picture(
    measured: dict[str, Any], boxes: Sequence[Sequence[float]], tolerance: float
) -> None:
    """Every drawn rectangle, in the order drawn, is its `[x1, y1, x2, y2]` share of the picture."""
    picture = measured['picture']
    for rect, (x1, y1, x2, y2) in zip(measured['drawn'], boxes, strict=True):
        want = (
            picture['x'] + x1 * picture['width'],
            picture['y'] + y1 * picture['height'],
            max((x2 - x1) * picture['width'], rect['minWidth']),
            max((y2 - y1) * picture['height'], rect['minHeight']),
        )
        got = (rect['x'], rect['y'], rect['width'], rect['height'])
        off = [round(g - w, 2) for g, w in zip(got, want, strict=True)]
        assert max(map(abs, off)) <= tolerance, (
            f'{[x1, y1, x2, y2]}: drawn {got}, picture says {want} (off {off}); picture {picture}'
        )
