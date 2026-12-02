/**
 * The folder screen's addresses and words, as pure functions: the steps of a path, the address
 * that opens one level, the address of the photos inside a folder, and a folder's count. A
 * path is the served `FolderNode.path`; the server decides what a path means.
 */
import type { FolderNode } from '$contracts/ts/libraryWire';
import { formatTotal } from '$lib/format/count';
import { libraryHref } from '$lib/library/libraryUrl';

export interface TrailStep {
  name: string;
  path: string;
}

/** One step per part of `path`, each carrying the path that opens its own level. */
export function trailOfPath(path: string): TrailStep[] {
  const out: TrailStep[] = [];
  let at = '';
  for (const name of path.split('/').filter(Boolean)) {
    at = at === '' ? name : `${at}/${name}`;
    out.push({ name, path: at });
  }
  return out;
}

/** The folders screen at the level `path` names; the top level has no `path` in its address. */
export function foldersHref(path: string, slug?: string): string {
  const base = libraryHref('/library/folders', slug);
  return path === '' ? base : `${base}?${new URLSearchParams({ path }).toString()}`;
}

/** The timeline of the photos inside a folder: Photos narrowed by `folder`. */
export function folderPhotosHref(path: string, slug?: string): string {
  return `${libraryHref('/library', slug)}?${new URLSearchParams({ folder: path }).toString()}`;
}

/** "1,240 photos", "10,000+ photos" when the count stopped at the cap, "— photos" when it
 *  timed out (never "0"). */
export function folderCountText(
  node: Pick<FolderNode, 'count' | 'count_capped' | 'count_unknown'>,
): string {
  if (node.count_unknown) return '— photos';
  const noun = node.count === 1 && !node.count_capped ? 'photo' : 'photos';
  return `${formatTotal(node.count, node.count_capped, false)} ${noun}`;
}
