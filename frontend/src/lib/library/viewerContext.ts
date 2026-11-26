/**
 * The context a photo is opened in: the served list its arrows and filmstrip walk (the timeline
 * by default, later an album or a search) and the filter that list was narrowed by. It lives in
 * the address (`?context=` and the list's own filter terms), so Back, a reload and a shared link
 * keep it. The list a photo is opened from hands over its whole filter, so the viewer walks the
 * photos the grid showed, not the whole timeline.
 */
import type { LibraryFilter, NeighboursQuery } from '$contracts/ts/libraryWire';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { libraryHref } from '$lib/library/libraryUrl';

const CONTEXT_KEY = 'context';
const TIMELINE = 'timeline';

export interface ViewerContext {
  /** `timeline`, `album:<id>`, `smart_album:<id>`, `search:<token>` or `track:<id>`. */
  context: string;
  filter: LibraryFilter;
}

type FilterKey = keyof LibraryFilter;

// A filter term has the address key of its wire name, except the classes, which a list's own
// address already calls `class`.
const addressKey = (key: FilterKey): string => (key === 'class_name' ? 'class' : key);

const TEXT_TERMS = [
  'taken_from',
  'taken_to',
  'pick',
  'album',
  'text',
  'smart_album',
] as const satisfies readonly FilterKey[];
const FLAG_TERMS = [
  'on_this_day',
  'favourite',
  'not_in_album',
  'has_location',
] as const satisfies readonly FilterKey[];
const LIST_TERMS = [
  'class_name',
  'place',
  'camera_model',
  'lens_model',
  'keyword',
  'person',
  'person_any',
] as const satisfies readonly FilterKey[];

type Params = { get(key: string): string | null; getAll(key: string): string[] };

/** The filter terms an address carries; nothing narrowed without any. */
function filterOfParams(params: Params): LibraryFilter {
  const filter: LibraryFilter = { ...NO_FILTER };
  for (const key of TEXT_TERMS) filter[key] = params.get(key);
  for (const key of FLAG_TERMS) {
    const raw = params.get(key);
    filter[key] = raw === 'true' ? true : raw === 'false' ? false : null;
  }
  for (const key of LIST_TERMS) {
    const values = params.getAll(addressKey(key));
    filter[key] = values.length > 0 ? values : null;
  }
  const box = params.get('geo_bbox')?.split(',').map(Number);
  filter.geo_bbox = box?.length === 4 && box.every(Number.isFinite) ? box : null;
  filter.visibility = params.get('visibility') ?? NO_FILTER.visibility;
  return filter;
}

/** Writes the terms of `filter` that narrow anything; the inverse of `filterOfParams`. */
function writeFilter(params: URLSearchParams, filter: LibraryFilter): void {
  for (const key of TEXT_TERMS) if (filter[key]) params.set(key, filter[key]);
  for (const key of FLAG_TERMS)
    if (filter[key] !== null) params.set(key, String(filter[key]));
  for (const key of LIST_TERMS) {
    for (const value of filter[key] ?? []) params.append(addressKey(key), value);
  }
  if (filter.geo_bbox) params.set('geo_bbox', filter.geo_bbox.join(','));
  if (filter.visibility !== NO_FILTER.visibility)
    params.set('visibility', filter.visibility);
}

export function contextOf(url: { searchParams: Params }): ViewerContext {
  return {
    context: url.searchParams.get(CONTEXT_KEY) ?? TIMELINE,
    filter: filterOfParams(url.searchParams),
  };
}

/** The app path of a photo in `ctx`. A context other than the timeline, and every term the
 *  list was narrowed by, ride in the query. */
export function photoHref(imageId: string, ctx: ViewerContext, slug?: string): string {
  const base = libraryHref(`/library/photo/${encodeURIComponent(imageId)}`, slug);
  const params = new URLSearchParams();
  if (ctx.context !== TIMELINE) params.set(CONTEXT_KEY, ctx.context);
  writeFilter(params, ctx.filter);
  const q = params.toString();
  return q ? `${base}?${q}` : base;
}

export function neighboursQuery(ctx: ViewerContext): NeighboursQuery {
  return { ...ctx.filter, context: ctx.context };
}
