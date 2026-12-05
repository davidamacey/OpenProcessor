/**
 * Nothing is pressed to read more: a list reads its next page by itself (`infiniteScroll`,
 * `InfiniteFooter`). This scans the product source (comments stripped) for a button or link
 * whose text, label or title asks for a click to load ("Show more", "Load more", "See more",
 * "Load older", "Show 7 more"), so a click-to-load control cannot come back. A plain sentence
 * that is not a control ("to see more suggestions") is not matched.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { stripComments } from '$lib/testing/sourceScan';

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) return sourceFiles(full);
    if (/\.test\.ts$/.test(name) || !/\.(svelte|ts)$/.test(name)) return [];
    return [full];
  });
}

const ASKS_TO_LOAD =
  /\b(show|load|see)\s+more\b|\bload\s+older\b|\bshow\s+(\d+|\{[^}]*\}|\$\{[^}]*\})\s+more\b/i;
const ATTRS = String.raw`(?:"[^"]*"|'[^']*'|\{(?:[^{}]|\{[^{}]*\})*\}|[^>"'{])*`;
const CONTROL = new RegExp(String.raw`<(button|a|Button)\b${ATTRS}>[\s\S]*?</\1>`, 'gi');

/** Every button or link element in the source, open tag to close tag. */
export function controlsIn(code: string): string[] {
  return [...code.matchAll(CONTROL)].map((m) => m[0]);
}

export function clickToLoadControls(code: string): string[] {
  return controlsIn(code).filter((c) => ASKS_TO_LOAD.test(c));
}

describe('no click-to-load control', () => {
  it('finds a button and a link that ask for a click to load, and leaves a sentence alone', () => {
    expect(
      clickToLoadControls(
        '<button type="button" onclick={() => more()}>Show more</button>',
      ),
    ).toHaveLength(1);
    expect(clickToLoadControls('<Button size="sm">Show {n} more</Button>')).toHaveLength(
      1,
    );
    expect(
      clickToLoadControls('<a href="/x" aria-label="Load older photos">x</a>'),
    ).toHaveLength(1);
    expect(
      clickToLoadControls(
        '<EmptyState description="Take a filter out to see more photos." /><p>See more suggestions</p>',
      ),
    ).toEqual([]);
  });

  it('has none in the product source', () => {
    const found = sourceFiles(SRC).flatMap((file) =>
      clickToLoadControls(stripComments(readFileSync(file, 'utf-8'))).map(
        (c) => `${path.relative(SRC, file)}: ${c.replace(/\s+/g, ' ').slice(0, 100)}`,
      ),
    );
    expect(found).toEqual([]);
  });
});
