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
/** The URL keys and values of the expression terms (the wire's `eyes` and `smiling`). */
const EYES_KEY = 'eyes';
const EYES_VALUES = ['open', 'closed'];
const SMILING_KEY = 'smiling';

/** A path inside the library, from the project root: `/library`, `/library/albums/abc`. */
export type LibraryPath = `/library${string}`;

/** The Videos list: the library narrowed to one media kind. */
export const VIDEOS_ONLY: LibraryFilter = { ...NO_FILTER, media_kind: 'video' };

/** The path of one video's page, from the project root: `/library/videos/<image id>`. */
export function videoPath(imageId: string): LibraryPath {
  return `/library/videos/${encodeURIComponent(imageId)}`;
}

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

/** The URL keys of the browse terms. The dates and the map area share their keys with the search
 *  address (`searchUrl.ts`), so one grammar reads both. */
const FOLDER_KEY = 'folder';
const COLOUR_KEY = 'colour';
const SIZE_MIN_KEY = 'size_min';
const SIZE_MAX_KEY = 'size_max';
const FROM_KEY = 'from';
const TO_KEY = 'to';
const BBOX_KEY = 'bbox';
const RULE_KEY = 'rule';
const TEXT_KEY = 'plate_text';
const TEXT_MATCH_KEY = 'plate_text_match';
const TO_CHECK_KEY = 'plate_text_to_check';
/** The match kinds of a text search the address may name (the wire's `PlateMatch`). */
const TEXT_MATCHES = ['exact', 'fragment', 'fuzzy'];

type ParamsIn = Pick<URLSearchParams, 'get' | 'getAll'>;

function bboxOf(raw: string | null): number[] | null {
  if (!raw) return null;
  const parts = raw.split(',').map((p) => Number(p));
  return parts.length === 4 && parts.every(Number.isFinite) ? parts : null;
}

/** A whole number of bytes (`0` or more); anything else is no size. */
function bytesOf(raw: string | null): number | null {
  return raw !== null && /^\d+$/.test(raw) ? Number(raw) : null;
}

/** A grouped filter is kept as the JSON text the wire takes; text that is not JSON is dropped. */
function ruleOf(raw: string | null): string | null {
  if (raw === null) return null;
  try {
    JSON.parse(raw);
    return raw;
  } catch {
    return null;
  }
}

/** A text-on-object search (a plate): the text and how it matches. The wire refuses a match with no text, and a
 *  match kind it does not have is dropped. */
function textOf(
  params: ParamsIn,
): Pick<LibraryFilter, 'plate_text' | 'plate_text_match' | 'plate_text_to_check'> {
  const text = params.get(TEXT_KEY) || null;
  const match = params.get(TEXT_MATCH_KEY);
  return {
    plate_text: text,
    plate_text_match: text && match && TEXT_MATCHES.includes(match) ? match : null,
    plate_text_to_check: params.get(TO_CHECK_KEY) === 'true' ? true : null,
  };
}

/** The library filter a list's URL carries; nothing narrowed without one. */
export function filterOf(url: { searchParams: ParamsIn }): LibraryFilter {
  const params = url.searchParams;
  const classes = params.getAll(CLASS_KEY);
  const collapse = params.getAll(COLLAPSE_KEY)[0];
  const quality = params.getAll(QUALITY_KEY)[0];
  const eyes = params.get(EYES_KEY);
  const smiling = params.get(SMILING_KEY);
  const colours = params.getAll(COLOUR_KEY);
  return {
    ...NO_FILTER,
    class_name: classes.length > 0 ? classes : null,
    // Left out means the server's own choice (the library's setting), never a client default.
    collapse_stacks: collapse === 'true' ? true : collapse === 'false' ? false : null,
    quality: quality !== undefined && QUALITY_VALUES.includes(quality) ? quality : null,
    eyes: eyes !== null && EYES_VALUES.includes(eyes) ? eyes : null,
    smiling: smiling === 'true' ? true : smiling === 'false' ? false : null,
    folder: params.get(FOLDER_KEY) || null,
    colour: colours.length > 0 ? colours : null,
    size_min_bytes: bytesOf(params.get(SIZE_MIN_KEY)),
    size_max_bytes: bytesOf(params.get(SIZE_MAX_KEY)),
    taken_from: params.get(FROM_KEY),
    taken_to: params.get(TO_KEY),
    geo_bbox: bboxOf(params.get(BBOX_KEY)),
    rule: ruleOf(params.get(RULE_KEY)),
    ...textOf(params),
  };
}

/** Writes the browse terms into `params`: the folder, the colours, the file size, a plate text and a
 *  grouped filter, each only when set. */
export function writeBrowseTerms(params: URLSearchParams, filter: LibraryFilter): void {
  if (filter.folder) params.set(FOLDER_KEY, filter.folder);
  for (const name of filter.colour ?? []) params.append(COLOUR_KEY, name);
  if (filter.size_min_bytes !== null)
    params.set(SIZE_MIN_KEY, String(filter.size_min_bytes));
  if (filter.size_max_bytes !== null)
    params.set(SIZE_MAX_KEY, String(filter.size_max_bytes));
  if (filter.rule) params.set(RULE_KEY, filter.rule);
  if (filter.plate_text) {
    params.set(TEXT_KEY, filter.plate_text);
    if (filter.plate_text_match) params.set(TEXT_MATCH_KEY, filter.plate_text_match);
  }
  if (filter.plate_text_to_check) params.set(TO_CHECK_KEY, 'true');
}

/** The query string (without the `?`) of a filter; empty for nothing narrowed. */
export function filterQuery(filter: LibraryFilter): string {
  const params = new URLSearchParams();
  for (const name of filter.class_name ?? []) params.append(CLASS_KEY, name);
  if (filter.collapse_stacks !== null)
    params.set(COLLAPSE_KEY, String(filter.collapse_stacks));
  if (filter.quality) params.set(QUALITY_KEY, filter.quality);
  if (filter.eyes) params.set(EYES_KEY, filter.eyes);
  if (filter.smiling !== null) params.set(SMILING_KEY, String(filter.smiling));
  if (filter.taken_from) params.set(FROM_KEY, filter.taken_from);
  if (filter.taken_to) params.set(TO_KEY, filter.taken_to);
  if (filter.geo_bbox) params.set(BBOX_KEY, filter.geo_bbox.join(','));
  writeBrowseTerms(params, filter);
  return params.toString();
}

const FILTER_KEYS = [
  CLASS_KEY,
  COLLAPSE_KEY,
  QUALITY_KEY,
  EYES_KEY,
  SMILING_KEY,
  FOLDER_KEY,
  COLOUR_KEY,
  SIZE_MIN_KEY,
  SIZE_MAX_KEY,
  FROM_KEY,
  TO_KEY,
  BBOX_KEY,
  RULE_KEY,
  TEXT_KEY,
  TEXT_MATCH_KEY,
  TO_CHECK_KEY,
];

/** The same address with its filter terms replaced by `filter`'s; every other key of the
 *  address (a zoom level) stays. */
export function withFilter(
  url: Pick<URL, 'pathname' | 'search'>,
  filter: LibraryFilter,
): string {
  const params = new URLSearchParams(url.search);
  for (const key of FILTER_KEYS) params.delete(key);
  for (const [key, value] of new URLSearchParams(filterQuery(filter))) {
    params.append(key, value);
  }
  const q = params.toString();
  return `${url.pathname}${q ? `?${q}` : ''}`;
}

/** The same address with the stack, quality and expression terms set; a key given as `null` is taken out,
 *  a key not given is kept as it is. */
export function withStackTerms(
  url: Pick<URL, 'pathname' | 'search'>,
  terms: {
    collapse_stacks?: boolean | null;
    quality?: string | null;
    eyes?: string | null;
    smiling?: boolean | null;
  },
): string {
  const params = new URLSearchParams(url.search);
  const set = (key: string, value: boolean | string | null | undefined): void => {
    if (value === undefined) return;
    if (value === null) params.delete(key);
    else params.set(key, String(value));
  };
  set(COLLAPSE_KEY, terms.collapse_stacks);
  set(QUALITY_KEY, terms.quality);
  set(EYES_KEY, terms.eyes);
  set(SMILING_KEY, terms.smiling);
  const q = params.toString();
  return `${url.pathname}${q ? `?${q}` : ''}`;
}
