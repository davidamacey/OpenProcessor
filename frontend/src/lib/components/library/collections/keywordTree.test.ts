import { describe, expect, it } from 'vitest';
import type { Keyword } from '$contracts/ts/libraryWire';
import { keywordRows } from './keywordTree';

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
