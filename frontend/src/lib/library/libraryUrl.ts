/**
 * The library's URL grammar: the one place that builds a library link or reads the library part
 * of a URL. Paths are app paths under the active project (`projectHref`), so every link stays
 * inside `/p/<slug>/library`.
 */
import type { LibraryFilter } from '$contracts/ts/libraryWire';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { projectHref } from '$lib/projectPaths';

/** The URL key of the object classes a list is narrowed to (repeated, one per class). */
const CLASS_KEY = 'class';
/** The URL keys of the stack and quality terms, named as the wire's `LibraryFilter` names them. */
const COLLAPSE_KEY = 'collapse_stacks';
const QUALITY_KEY = 'quality';
/** The values the wire's `quality` takes. */
const QUALITY_VALUES = ['low', 'ok'];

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

/** The library filter a list's URL carries; nothing narrowed without one. */
export function filterOf(url: {
  searchParams: { getAll(key: string): string[] };
}): LibraryFilter {
  const classes = url.searchParams.getAll(CLASS_KEY);
  const collapse = url.searchParams.getAll(COLLAPSE_KEY)[0];
  const quality = url.searchParams.getAll(QUALITY_KEY)[0];
  return {
    ...NO_FILTER,
    class_name: classes.length > 0 ? classes : null,
    // Left out means the server's own choice (the library's setting), never a client default.
    collapse_stacks: collapse === 'true' ? true : collapse === 'false' ? false : null,
    quality: quality !== undefined && QUALITY_VALUES.includes(quality) ? quality : null,
  };
}

/** The same address with the stack and quality terms set; a key given as `null` is taken out,
 *  a key not given is kept as it is. */
export function withStackTerms(
  url: Pick<URL, 'pathname' | 'search'>,
  terms: { collapse_stacks?: boolean | null; quality?: string | null },
): string {
  const params = new URLSearchParams(url.search);
  const set = (key: string, value: boolean | string | null | undefined): void => {
    if (value === undefined) return;
    if (value === null) params.delete(key);
    else params.set(key, String(value));
  };
  set(COLLAPSE_KEY, terms.collapse_stacks);
  set(QUALITY_KEY, terms.quality);
  const q = params.toString();
  return `${url.pathname}${q ? `?${q}` : ''}`;
}

/** The same address with `className` taken out of its filter. */
export function withoutClass(
  url: Pick<URL, 'pathname' | 'search'>,
  className: string,
): string {
  const params = new URLSearchParams(url.search);
  const kept = params.getAll(CLASS_KEY).filter((c) => c !== className);
  params.delete(CLASS_KEY);
  for (const c of kept) params.append(CLASS_KEY, c);
  const q = params.toString();
  return `${url.pathname}${q ? `?${q}` : ''}`;
}
