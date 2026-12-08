/**
 * The design tokens in app.css `@theme` must keep text legible on the surfaces it sits on:
 * fg-2 and fg-3 reach WCAG AA (4.5:1) on every card-level surface, and the filled accent and
 * danger backgrounds carry white label text at 4.5:1.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const css = readFileSync(
  path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../app.css'),
  'utf-8',
);

type Rgb = [number, number, number];

function channel(v: number): number {
  const c = v / 255;
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function luminance([r, g, b]: Rgb): number {
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

function contrast(a: Rgb, b: Rgb): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi! + 0.05) / (lo! + 0.05);
}

function token(name: string): Rgb {
  const m = css.match(new RegExp(`--color-${name}:\\s*rgb\\((\\d+) (\\d+) (\\d+)\\)`));
  expect(m, `app.css @theme must define --color-${name} as rgb(r g b)`).not.toBeNull();
  return [Number(m![1]), Number(m![2]), Number(m![3])];
}

describe('text contrast on the surfaces', () => {
  const surfaces = ['surface-0', 'surface-1', 'surface-2', 'surface-3'];
  it.each(['fg-1', 'fg-2', 'fg-3'])('%s reaches 4.5:1 on every surface', (fg) => {
    for (const s of surfaces) {
      expect(contrast(token(fg), token(s)), `${fg} on ${s}`).toBeGreaterThanOrEqual(4.5);
    }
  });
});

/** `base` at `alpha` over `under`: what a tinted (soft or hover) background renders as. */
function over(base: Rgb, under: Rgb, alpha: number): Rgb {
  return base.map((c, i) => c * alpha + under[i]! * (1 - alpha)) as Rgb;
}

describe('semantic text on plain and tinted backgrounds', () => {
  // The -text variants carry text and icons; the base colours are borders, dots and fills.
  it.each(['accent', 'success', 'warn', 'danger', 'info', 'holdout'])(
    '%s-text reaches 4.5:1 on a card and on its own 25% tint over a popover',
    (name) => {
      const text = token(`${name}-text`);
      expect(contrast(text, token('surface-1'))).toBeGreaterThanOrEqual(4.5);
      const tint = over(token(name), token('surface-3'), 0.25);
      expect(contrast(text, tint), `${name}-text on its tint`).toBeGreaterThanOrEqual(
        4.5,
      );
    },
  );
});

describe('filled button contrast', () => {
  it.each(['accent-fill', 'danger-fill'])('white on --color-%s reaches 4.5:1', (name) => {
    expect(contrast([255, 255, 255], token(name))).toBeGreaterThanOrEqual(4.5);
  });
});

describe('disabled button contrast', () => {
  it('the one disabled look keeps its label at 4.5:1 (WCAG 1.4.3 exempts it; the sign-in page shows a reason, so it is read)', () => {
    const rule = css.match(
      /\.btn\[aria-disabled='true'\],\s*\.btn-sm\[aria-disabled='true'\]\s*\{([^}]*)\}/,
    );
    expect(rule, 'app.css must hold the disabled button rule').not.toBeNull();
    const body = rule![1]!;
    expect(body).toContain('background-color: var(--color-surface-2)');
    expect(body).toContain('color: var(--color-fg-3)');
    expect(contrast(token('fg-3'), token('surface-2'))).toBeGreaterThanOrEqual(4.5);
  });
});

describe('form field outline contrast', () => {
  it('--color-field-line reaches 3:1 on the page, a card and the field itself (WCAG 1.4.11)', () => {
    for (const s of ['surface-0', 'surface-1', 'surface-2']) {
      expect(
        contrast(token('field-line'), token(s)),
        `field-line on ${s}`,
      ).toBeGreaterThanOrEqual(3);
    }
  });
});
