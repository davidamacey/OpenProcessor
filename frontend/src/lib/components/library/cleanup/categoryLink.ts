/**
 * Where a clean-up category's list opens. A category that serves a filter opens as the Photos
 * timeline narrowed by it (the terms the timeline address carries); the files that repeat a
 * photo have their own list on the clean-up page.
 */
import type { CleanupCategory, LibraryFilter } from '$contracts/ts/libraryWire';
import { libraryHref } from '$lib/library/libraryUrl';

/** The timeline address of a served filter: the object classes, the stack term and the quality
 *  term, named as the timeline's own address names them. */
export function timelineHrefOf(filter: LibraryFilter): string {
  const params = new URLSearchParams();
  for (const name of filter.class_name ?? []) params.append('class', name);
  if (filter.collapse_stacks !== null) {
    params.set('collapse_stacks', String(filter.collapse_stacks));
  }
  if (filter.quality !== null) params.set('quality', filter.quality);
  const q = params.toString();
  return `${libraryHref('/library')}${q ? `?${q}` : ''}`;
}

export type CategoryList =
  | { kind: 'timeline'; href: string }
  | { kind: 'videos'; href: string }
  | { kind: 'files' };

/** How a category's list is reached: the served filter says the timeline; the one kind the wire
 *  documents as having its own list says the files list; large videos open the videos page. */
export function listOf(category: CleanupCategory): CategoryList | null {
  if (category.filter) return { kind: 'timeline', href: timelineHrefOf(category.filter) };
  if (category.kind === 'duplicate_files') return { kind: 'files' };
  if (category.kind === 'large_videos') {
    return { kind: 'videos', href: libraryHref('/library/videos') };
  }
  return null;
}
