/**
 * The pieces inside a section a library does not have: panels and pages whose routes read the
 * project's photos or crops, which the server refuses a library (`409 project_is_library`). The
 * sections themselves are decided in `$lib/projectPaths`; this is the one table for what sits
 * inside the sections a library keeps (Ingest, Settings), so no component asks the kind itself.
 */
import type { ProjectKind } from '$lib/types';

export type ProjectPanel =
  | 'pack-test'
  | 'profile-test'
  | 'open-vocab-test'
  | 'dataset-import'
  | 'clustering'
  | 'dashboard'
  /** An upload's curation detail: the source tag, identifier prefix, crop and vector counts.
   *  A library's owner reads photos, not crops. */
  | 'ingest-internals';

const WORKSPACE_ONLY_PANELS: ReadonlySet<ProjectPanel> = new Set([
  'pack-test',
  'profile-test',
  'open-vocab-test',
  'dataset-import',
  'clustering',
  // The dashboard section is not a library's (`$lib/projectPaths`), but a switch to a library moves
  // the active project before the dashboard that was open is gone: its reads must stop then.
  'dashboard',
  'ingest-internals',
]);

/** Whether a project of `kind` has `panel`. */
export function panelFor(kind: ProjectKind, panel: ProjectPanel): boolean {
  return kind === 'workspace' || !WORKSPACE_ONLY_PANELS.has(panel);
}

/** Pages a library does not have, by path under the project (and a query value that names the
 *  page, for a tab), and where a library that opens one goes instead. */
const WORKSPACE_ONLY_PAGES: ReadonlyArray<{
  under: string;
  tab?: string;
  to: string;
}> = [
  { under: '/settings/scores', to: '/settings' },
  { under: '/settings/features', to: '/settings' },
  { under: '/ingest/imports', to: '/ingest' },
  { under: '/ingest', tab: 'import', to: '/ingest' },
];

const under = (rel: string, path: string): boolean =>
  rel === path || rel.startsWith(`${path}/`);

const named = (page: (typeof WORKSPACE_ONLY_PAGES)[number], search: string): boolean =>
  page.tab === undefined || new URLSearchParams(search).get('tab') === page.tab;

/** Whether a project of `kind` has the page at `path` (under the project, e.g. `/settings/scores`). */
export function pageFor(kind: ProjectKind, path: string): boolean {
  return (
    kind === 'workspace' ||
    !WORKSPACE_ONLY_PAGES.some((p) => p.tab === undefined && under(path, p.under))
  );
}

/** Where a library is sent when it opens a page it does not have (an app path `/p/<slug>/...`
 *  and its query string), else `null`. */
export function pageRedirect(
  pathname: string,
  kind: ProjectKind,
  search = '',
): string | null {
  if (kind !== 'library') return null;
  const base = /^\/p\/[^/]+/.exec(pathname)?.[0];
  if (!base) return null;
  const rel = pathname.slice(base.length);
  const rule = WORKSPACE_ONLY_PAGES.find((p) => under(rel, p.under) && named(p, search));
  return rule ? `${base}${rule.to}` : null;
}
