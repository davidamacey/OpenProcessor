/**
 * A box that scrolls sideways on its own and has a name (a table in a labelled section) must be
 * reachable by keyboard: axe's `scrollable-region-focusable` fails it on a phone width, where
 * the table is wider than the box and holds nothing to tab to (a list of names with no link).
 * The labelled scroller takes `tabindex="0"`; `Section` content with its own controls is not
 * affected, because only a named scroller is scanned.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

function svelteFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return svelteFiles(path);
    return name.endsWith('.svelte') ? [path] : [];
  });
}

const OPENING_TAG = /<(?:section|div)\b[^<>]*\boverflow-x-auto\b[^<>]*>/g;

describe('named scroll regions', () => {
  it('are focusable', () => {
    const root = new URL('.', import.meta.url).pathname.replace(/\/lib\/$/, '/');
    const bare: string[] = [];
    for (const file of svelteFiles(root)) {
      const text = readFileSync(file, 'utf8');
      for (const tag of text.match(OPENING_TAG) ?? []) {
        if (/\baria-label=/.test(tag) && !/\btabindex="0"/.test(tag)) {
          bare.push(`${file.slice(root.length)}: ${tag.replace(/\s+/g, ' ')}`);
        }
      }
    }
    expect(bare).toEqual([]);
  });
});
