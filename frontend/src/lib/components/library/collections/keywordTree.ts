/**
 * The keyword list the server serves (a flat list with a parent id and a path) as the rows of
 * a tree: parents before children, siblings by name, each with its depth, and without the
 * descendants of a collapsed keyword.
 */
import type { Keyword } from '$contracts/ts/libraryWire';

export interface KeywordRow {
  keyword: Keyword;
  depth: number;
  hasChildren: boolean;
}

export function keywordRows(
  keywords: readonly Keyword[],
  collapsed: ReadonlySet<string>,
): KeywordRow[] {
  const children = new Map<string | null, Keyword[]>();
  const ids = new Set(keywords.map((k) => k.keyword_id));
  for (const k of keywords) {
    // A keyword whose parent was not served is shown at the top rather than lost.
    const parent = k.parent_id !== null && ids.has(k.parent_id) ? k.parent_id : null;
    children.set(parent, [...(children.get(parent) ?? []), k]);
  }
  for (const list of children.values()) {
    list.sort((a, b) => a.name.localeCompare(b.name));
  }
  const rows: KeywordRow[] = [];
  const walk = (parent: string | null, depth: number): void => {
    for (const keyword of children.get(parent) ?? []) {
      const hasChildren = (children.get(keyword.keyword_id) ?? []).length > 0;
      rows.push({ keyword, depth, hasChildren });
      if (hasChildren && !collapsed.has(keyword.keyword_id)) {
        walk(keyword.keyword_id, depth + 1);
      }
    }
  };
  walk(null, 0);
  return rows;
}
