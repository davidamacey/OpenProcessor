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

// A listbox or menu handles its own keys (arrows), so it is not a plain scroller.
const OWN_KEYS = /\brole="(?:listbox|menu|tree|grid)"/;
const OPENING_TAG = /<(?:section|div)\b[^<>]*\boverflow-[xy]-auto\b[^<>]*>/g;

function scrollerTags(): { file: string; tag: string }[] {
  const root = new URL('.', import.meta.url).pathname.replace(/\/lib\/$/, '/');
  return svelteFiles(root).flatMap((file) =>
    (readFileSync(file, 'utf8').match(OPENING_TAG) ?? [])
      .filter((tag) => !OWN_KEYS.test(tag))
      .map((tag) => ({ file: file.slice(root.length), tag: tag.replace(/\s+/g, ' ') })),
  );
}

describe('named scroll regions', () => {
  it('are focusable', () => {
    const bare = scrollerTags().filter(
      ({ tag }) => /\baria-label=/.test(tag) && !/\btabindex="0"/.test(tag),
    );
    expect(bare).toEqual([]);
  });

  // A table's hidden "Actions" label (`sr-only`) is absolutely positioned. Its box is the scroller
  // only when the scroller is positioned; otherwise the label sits at the far end of the table,
  // outside the scroller's clip, and widens the whole page (565 px at a 430 px window).
  it('that are in the tab order clip their hidden labels (are positioned)', () => {
    const loose = scrollerTags().filter(
      ({ tag }) =>
        /\btabindex="0"/.test(tag) && !/\b(?:relative|absolute|fixed)\b/.test(tag),
    );
    expect(loose).toEqual([]);
  });
});

// A text or JSON dump never scrolls as a bare `<pre>`: it is a `ScrollRegion`, which is named and
// focusable (a list of sentences goes in one too; a list of links or buttons has its own tab stops).
describe('scrollers that hold text', () => {
  it('are not bare <pre> boxes', () => {
    const root = new URL('.', import.meta.url).pathname.replace(/\/lib\/$/, '/');
    const bare = svelteFiles(root).flatMap((file) =>
      (
        readFileSync(file, 'utf8').match(
          /<pre\b[^<>]*\boverflow-(?:x-|y-)?auto\b[^<>]*>/g,
        ) ?? []
      )
        .filter((tag) => !OWN_KEYS.test(tag) && !/\btabindex="0"/.test(tag))
        .map((tag) => `${file.slice(root.length)}: ${tag.replace(/\s+/g, ' ')}`),
    );
    expect(bare).toEqual([]);
  });
});
