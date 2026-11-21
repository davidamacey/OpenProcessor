/**
 * What a project is. The summary's served `kind` is not in the wire type yet; a summary that does
 * not say `library` is a workspace, so library screens never open on a project the server did
 * not mark.
 */
import type { ProjectKind } from '$lib/types';

export function kindOf(project: object | null | undefined): ProjectKind {
  return (project as { kind?: unknown } | null | undefined)?.kind === 'library'
    ? 'library'
    : 'workspace';
}

/** `projects` with the libraries first; each kind keeps its served order. */
export function librariesFirst<T extends object>(projects: readonly T[]): T[] {
  return [
    ...projects.filter((p) => kindOf(p) === 'library'),
    ...projects.filter((p) => kindOf(p) !== 'library'),
  ];
}
