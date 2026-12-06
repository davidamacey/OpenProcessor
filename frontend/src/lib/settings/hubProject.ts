/**
 * The project the settings area's project sections and home belong to. Inside a project that is the
 * active one; on the account and administrator pages (which are not under `/p/<slug>`) it is the
 * one this tab used last, else the served default, so the top bar, the project sections of the
 * nav and the way out all have a project to speak for. A pick only chooses among served
 * projects; with none selectable the area has no project and says so by returning `null`.
 */
import { spaceHomeHref } from '$lib/projects/spaceSwitch';
import { lastUsedSlug } from '$lib/projects/lastUsedProject';
import { kindOf } from '$lib/projects/projectKind';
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

/** Makes the area's project the active one when none is (a direct visit to `/account`). */
export function ensureHubProject(): ProjectSummary | null {
  const project = hubProject();
  if (project && projectsStore.current?.slug !== project.slug)
    projectsStore.select(project);
  return project;
}

/** The home the way out falls back to: the project's own first page, else the project list. */
export function hubHomeHref(): string {
  const project = hubProject();
  return project ? spaceHomeHref(kindOf(project), project.slug) : '/projects';
}

/** The load of a settings layout outside `/p/<slug>`: the project list is the root load's, so with
 *  it served the area picks its project before the top bar renders. */
export async function loadHubProject(
  parent: () => Promise<{ projectsError?: string | null }>,
): Promise<void> {
  const { projectsError } = await parent();
  if (!projectsError) ensureHubProject();
}
