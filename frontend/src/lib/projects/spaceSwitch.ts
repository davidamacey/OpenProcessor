/**
 * Where the top bar's space switch (Library | Workspace) goes when the person picks the other
 * space. The kinds and the project list are served; this only chooses among them:
 *
 * 1. the project of that kind this tab used last (`lastUsedProject`), if it still exists;
 * 2. else the only project of that kind;
 * 3. else, with several, the project switcher on that kind;
 * 4. else, with none, the create flow for that kind.
 *
 * "Only one" and "none" are claimed only from a page the server says is the whole list (no
 * `next_cursor`); on a longer list the answer is the picker, never a guess.
 */
import { getProjects } from '$lib/api_projects';
import { defaultSectionFor, projectHref, switchProjectHref } from '$lib/projectPaths';
import { lastUsedSlug } from '$lib/projects/lastUsedProject';
import { kindOf } from '$lib/projects/projectKind';
import type { ProjectKind } from '$lib/types';
import { projectsStore } from '$stores/projects.svelte';

export type SpacePlan =
  { to: 'project'; slug: string } | { to: 'picker' } | { to: 'create' };

export async function planSpaceSwitch(kind: ProjectKind): Promise<SpacePlan> {
  const last = lastUsedSlug(kind);
  if (last) {
    const found = await projectsStore.resolve(last);
    if (found.kind === 'ok' && kindOf(found.project) === kind) {
      return { to: 'project', slug: last };
    }
  }
  let list;
  try {
    list = await getProjects(undefined, false, { selectable: true });
  } catch {
    // the picker reads the same list and shows the served error
    return { to: 'picker' };
  }
  const ofKind = list.projects.filter((p) => kindOf(p) === kind);
  const whole = !list.next_cursor;
  if (whole && ofKind.length === 1) return { to: 'project', slug: ofKind[0]!.slug };
  if (whole && ofKind.length === 0) return { to: 'create' };
  return { to: 'picker' };
}

/** The page a project of `kind` opens on. */
export function spaceHomeHref(kind: ProjectKind, slug: string): string {
  return projectHref(`/${defaultSectionFor(kind)}`, slug);
}

/**
 * Where the project switcher and the picker go when `slug` (of kind `to`) is chosen: the same
 * section when the kind does not change, else that kind's home, because a section of one kind
 * is refused on the other. With the current kind unknown the same-section rule applies.
 */
export function switchTargetHref(
  url: Pick<URL, 'pathname' | 'search'>,
  from: ProjectKind | null,
  to: ProjectKind,
  slug: string,
): string {
  return from !== null && from !== to
    ? spaceHomeHref(to, slug)
    : switchProjectHref(url, slug);
}

const CREATE_PARAM = 'create';

/** The projects page with the create dialog open on `kind`. */
export function createProjectHref(kind: ProjectKind): string {
  return `/projects?${CREATE_PARAM}=${kind}`;
}

/** The kind a `/projects?create=<kind>` link asks the create dialog to open on, if any. */
export function createKindOf(params: Pick<URLSearchParams, 'get'>): ProjectKind | null {
  const v = params.get(CREATE_PARAM);
  return v === 'library' || v === 'workspace' ? v : null;
}
