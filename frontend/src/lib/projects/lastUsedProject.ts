/**
 * Which project of each kind (photo library, labelling workspace) this tab opened last, so the
 * top bar's space switch can return to where the person left off in that space.
 *
 * `sessionStorage` on purpose: it is a per-tab, UI-only convenience, not project state. The
 * server owns what projects exist, and the slug kept here is checked against the served list
 * before it is used (`planSpaceSwitch`), so a stale or missing value only costs the shortcut.
 * It matches the picker's recents (`projectPickerController`), the other per-tab project view
 * state.
 */
import type { ProjectKind } from '$lib/types';
import { kindOf } from '$lib/projects/projectKind';

const key = (kind: ProjectKind): string => `op.lastProject.${kind}`;

export function rememberLastUsed(project: { slug: string; kind?: string }): void {
  try {
    sessionStorage.setItem(key(kindOf(project)), project.slug);
  } catch {
    // storage unavailable: the space switch just has no shortcut
  }
}

export function lastUsedSlug(kind: ProjectKind): string | null {
  try {
    return sessionStorage.getItem(key(kind));
  } catch {
    return null;
  }
}
