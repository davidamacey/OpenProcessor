"""The browser-side contrast measure the stubbed UX tests share: the ratio between an element's text
colour and the surface under it (every ancestor background composited over white), WCAG 2.2
1.4.3."""

SURFACE_RATIO = """(el) => {
  const px = (css) => {
    const c = document.createElement('canvas');
    c.width = c.height = 1;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = css;
    x.fillRect(0, 0, 1, 1);
    const d = x.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  };
  const layers = [];
  for (let n = el; n; n = n.parentElement) layers.unshift(px(getComputedStyle(n).backgroundColor));
  let under = [255, 255, 255];
  for (const [r, g, b, a] of layers) {
    under = [r * a + under[0] * (1 - a), g * a + under[1] * (1 - a), b * a + under[2] * (1 - a)];
  }
  const lum = ([r, g, b]) => {
    const c = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b);
  };
  const fg = px(getComputedStyle(el).color);
  const text = [0, 1, 2].map((i) => fg[i] * fg[3] + under[i] * (1 - fg[3]));
  const [hi, lo] = [lum(text), lum(under)].sort((a, b) => b - a);
  return (hi + 0.05) / (lo + 0.05);
}"""
