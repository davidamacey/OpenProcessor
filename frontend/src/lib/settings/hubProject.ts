/**
 * The project the settings area's project sections and home belong to. Inside a project that is the
 * active one; on the account and administrator pages (which are not under `/p/<slug>`) it is the
 * one this tab used last, else the served default, so the top bar, the project sections of the
 * nav and the way out all have a project to speak for. A pick only chooses among served
 * projects; with none selectable the area has no project and says so by returning `null`.
 */
import { lastUsedSlug } from '$lib/projects/lastUsedProject';
import type { ProjectSummary } from '$lib/types_projects';
import { projectsStore } from '$stores/projects.svelte';

/** The project the area stands on, without selecting it. */
export function hubProject(): ProjectSummary | null {
  if (projectsStore.current) return projectsStore.current;
  const listed = (slug: string | null): ProjectSummary | null =>
    slug ? (projectsStore.selectable.find((p) => p.slug === slug) ?? null) : null;
  return (
    listed(lastUsedSlug('library')) ??
    listed(lastUsedSlug('workspace')) ??
    projectsStore.defaultProject
  );
}
