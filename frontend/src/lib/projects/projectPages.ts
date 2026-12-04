/**
 * Every project a filter matches, read page by page by the served `next_cursor`. The project list
 * the store holds is one served page, so a screen that needs all the projects of a kind (the
 * served list has no `kind` filter) pages through here instead of reading `projectsStore.list`.
 * The walk is bounded: a deployment with more projects than the bound shows the first of them.
 */
import { getProjects } from '$lib/api_projects';
import type { ProjectSummary } from '$lib/types_projects';

export const MAX_PROJECT_PAGES = 20;

export async function listProjectPages(
  filter: { selectable?: boolean } = {},
  signal?: AbortSignal,
): Promise<ProjectSummary[]> {
  const out: ProjectSummary[] = [];
  let cursor: string | null = null;
  let limit: number | undefined;
  for (let page = 0; page < MAX_PROJECT_PAGES; page++) {
    const res = await getProjects(signal, false, { ...filter, limit, cursor });
    out.push(...res.projects);
    if (!res.next_cursor) break;
    cursor = res.next_cursor;
    limit = res.max_limit;
  }
  return out;
}
