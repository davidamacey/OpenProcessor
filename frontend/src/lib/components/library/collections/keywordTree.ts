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

/** The keywords whose path holds `query` (any letter case), each with the keywords it sits
 *  inside, so a match is shown in its place in the tree. An empty query keeps every keyword. */
export function matchingKeywords(keywords: readonly Keyword[], query: string): Keyword[] {
  const q = query.trim().toLocaleLowerCase();
  if (!q) return [...keywords];
  const byId = new Map(keywords.map((k) => [k.keyword_id, k]));
  const keep = new Set<string>();
  for (const k of keywords) {
    if (!k.path.toLocaleLowerCase().includes(q)) continue;
    for (let at: Keyword | undefined = k; at && !keep.has(at.keyword_id);) {
      keep.add(at.keyword_id);
      at = at.parent_id === null ? undefined : byId.get(at.parent_id);
    }
  }
  return keywords.filter((k) => keep.has(k.keyword_id));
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
