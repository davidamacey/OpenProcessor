import { describe, expect, it } from 'vitest';
import type { Keyword } from '$contracts/ts/libraryWire';
import { keywordRows, matchingKeywords } from './keywordTree';

const kw = (id: string, name: string, parent: string | null, path: string): Keyword => ({
  keyword_id: id,
  name,
  parent_id: parent,
  path,
  count: 1,
  source: 'user',
});
const list = [
  kw('c', 'Portugal', 't', 'Travel/Portugal'),
  kw('t', 'Travel', null, 'Travel'),
  kw('a', 'Animals', null, 'Animals'),
  kw('l', 'Lisbon', 'c', 'Travel/Portugal/Lisbon'),
];

describe('keywordRows', () => {
  it('puts parents before their children, siblings by name, with the depth', () => {
    expect(keywordRows(list, new Set()).map((r) => [r.keyword.name, r.depth])).toEqual([
      ['Animals', 0],
      ['Travel', 0],
      ['Portugal', 1],
      ['Lisbon', 2],
    ]);
  });

  it('leaves out the descendants of a collapsed keyword and says which have children', () => {
    const rows = keywordRows(list, new Set(['t']));
    expect(rows.map((r) => r.keyword.name)).toEqual(['Animals', 'Travel']);
    expect(rows.find((r) => r.keyword.name === 'Travel')!.hasChildren).toBe(true);
    expect(rows.find((r) => r.keyword.name === 'Animals')!.hasChildren).toBe(false);
  });

  it('shows a keyword whose parent was not served at the top', () => {
    const rows = keywordRows([kw('x', 'Orphan', 'gone', 'Gone/Orphan')], new Set());
    expect(rows).toHaveLength(1);
    expect(rows[0]!.depth).toBe(0);
  });
});

describe('matchingKeywords', () => {
  it('keeps the matches and the keywords they sit inside, in any letter case', () => {
    expect(matchingKeywords(list, 'LISB').map((k) => k.name)).toEqual([
      'Portugal',
      'Travel',
      'Lisbon',
    ]);
  });

  it('keeps everything for an empty query and nothing when nothing matches', () => {
    expect(matchingKeywords(list, '  ')).toHaveLength(4);
    expect(matchingKeywords(list, 'zzz')).toEqual([]);
  });
});
