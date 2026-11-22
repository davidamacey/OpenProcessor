/**
 * What a project is: the summary's served `kind`. A project that does not say `library` (or none
 * loaded yet) is a workspace, so library screens never open on a project the server did not mark.
 */
import type { ProjectKind } from '$lib/types';

export function kindOf(
  project: { readonly kind?: string } | null | undefined,
): ProjectKind {
  return project?.kind === 'library' ? 'library' : 'workspace';
}

/** `projects` with the libraries first; each kind keeps its served order. */
export function librariesFirst<T extends object>(projects: readonly T[]): T[] {
  return [
    ...projects.filter((p) => kindOf(p) === 'library'),
    ...projects.filter((p) => kindOf(p) !== 'library'),
  ];
}
