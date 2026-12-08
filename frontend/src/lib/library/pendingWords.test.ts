/**
 * The words the server will serve but whose routes do not exist yet live in `pendingWords.ts`
 * and nowhere else: a component or store holding its own copy would be left behind when the served
 * word arrives.
 */
import { describe, expect, it } from 'vitest';
import { LOOKUP_WORDS, SEARCH_WORDS } from '$lib/library/pendingWords';

const sources = import.meta.glob<string>(['/src/**/*.svelte', '/src/**/*.ts'], {
  query: '?raw',
  import: 'default',
  eager: true,
});
const own = (path: string): boolean =>
  /pendingWords(\.test)?\.ts$/.test(path) || /\.test\.ts$/.test(path);

describe('pending words', () => {
  const words = [...Object.values(LOOKUP_WORDS), ...Object.values(SEARCH_WORDS)];

  it('are each held once, in pendingWords.ts', () => {
    const copies: string[] = [];
    for (const [path, text] of Object.entries(sources)) {
      if (own(path)) continue;
      for (const word of words) if (text.includes(word)) copies.push(`${path}: ${word}`);
    }
    expect(copies).toEqual([]);
  });

  it('are found by the scan (the scan reads the sources)', () => {
    expect(Object.keys(sources).length).toBeGreaterThan(100);
  });
});
