/**
 * The library's URL grammar: the one place that builds a library link or reads the library part
 * of a URL. Paths are app paths under the active project (`projectHref`), so every link stays
 * inside `/p/<slug>/library`.
 */
import { projectHref } from '$lib/projectPaths';

/** A path inside the library, from the project root: `/library`, `/library/albums/abc`. */
export type LibraryPath = `/library${string}`;

/** The app path of `path` in the active project (or `slug`), for `resolve()` and `goto()`. */
export function libraryHref(path: LibraryPath, slug?: string): string {
  return projectHref(path, slug);
}

/** The library part of a pathname (`/p/<slug>/library/albums` gives `/library/albums`); null
 *  outside the library. */
export function libraryPathOf(pathname: string): LibraryPath | null {
  const parts = pathname.split('/').filter(Boolean);
  if (parts[0] !== 'p' || parts[2] !== 'library') return null;
  return `/${parts.slice(2).join('/')}` as LibraryPath;
}
