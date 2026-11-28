/**
 * A table wrapper that scrolls sideways shows it (a cue at each edge with more beyond it), and a
 * card never grows to its widest table: `.surface` has `min-width: 0`.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const css = readFileSync(
  path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../app.css'),
  'utf-8',
);
const rule = (selector: string): string => {
  const m = new RegExp(`${selector.replace('.', '\\.')}\\s*\\{([^}]*)\\}`).exec(css);
  expect(m, `app.css must define ${selector}`).not.toBeNull();
  return m![1]!;
};

describe('narrow screens', () => {
  it('.surface can shrink below its content, so a card stays in its column', () => {
    expect(rule('.surface')).toMatch(/min-width:\s*0/);
  });

  it('.scroll-cue-x draws edge shadows that the content covers at the ends', () => {
    const body = rule('.scroll-cue-x');
    expect(body.match(/no-repeat local/g)).toHaveLength(2);
    expect(body.match(/no-repeat scroll/g)).toHaveLength(2);
  });

  it('.scroll-cue-y fades each vertical edge that has more beyond it, in a visible colour', () => {
    const body = rule('.scroll-cue-y');
    expect(body.match(/no-repeat local/g)).toHaveLength(2);
    expect(body.match(/no-repeat scroll/g)).toHaveLength(2);
    expect(body).toContain('--color-line-strong');
  });
});
