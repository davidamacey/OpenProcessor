/**
 * Control classes that exist to give a small thing a 24 px pointer target (WCAG 2.2, 2.5.8) keep
 * that size in `app.css`: a jsdom test cannot lay a page out, so the rule text is what is pinned.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const css = readFileSync(new URL('../app.css', import.meta.url), 'utf8');

function rule(selector: string): string {
  const start = css.indexOf(`${selector} {`);
  expect(start, `${selector} is defined`).toBeGreaterThan(-1);
  return css.slice(start, css.indexOf('}', start));
}

describe('app.css target-size classes', () => {
  it.each(['.link-meta', '.link-cell'])('%s is at least 24 px high', (selector) => {
    expect(rule(selector)).toContain('min-height: 1.5rem');
  });

  it('.link-cell is at least 24 px wide, so one digit is still a target', () => {
    expect(rule('.link-cell')).toContain('min-width: 1.5rem');
  });
});
