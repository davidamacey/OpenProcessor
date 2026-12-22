/**
 * The context a photo is opened in: the served list its arrows and filmstrip walk and what
 * narrowed it. A list the filter describes (Photos, a newest-first album, a person, a place,
 * Hidden, a keyword) is the `timeline` context with that filter and the order its grid sorts by;
 * an album in another order is `album:<id>`, walked in that order; a search is `search` with
 * its words; one colour's list, strongest first, is `colour:<name>`; a track is
 * `track:<id>`. It lives in the address (`?context=`,
 * `?order=`, `?q=` and the list's own filter terms), so Back, a reload and a shared link keep it.
 * The list a photo is opened from hands over all of it, so the viewer walks the photos the grid
 * showed, not the whole timeline.
 */
import type { LibraryFilter, NeighboursQuery } from '$contracts/ts/libraryWire';
import type { TimelineOrder } from '$lib/api_library';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { libraryHref } from '$lib/library/libraryUrl';
import { viewerBackLabel, type ViewerBackKey } from '$lib/projectPaths';

const CONTEXT_KEY = 'context';
const ORDER_KEY = 'order';
const WORDS_KEY = 'q';
const LANGUAGE_KEY = 'language';
const AT_KEY = 't';
const TIMELINE = 'timeline';
const TAKEN: TimelineOrder = 'taken';

export interface ViewerContext {
  /** `timeline`, `album:<id>`, `smart_album:<id>`, `colour:<name>`, `search` or `track:<id>`. */
  context: string;
  filter: LibraryFilter;
  /** The order the list is sorted in; the taken order when absent. */
  order?: TimelineOrder;
  /** The words of a `search` context. */
  q?: string;
  /** The language those words were read in (the understood sentence's), when one was served. */
  language?: string;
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
  'quality',
  'plate_text',
  'plate_text_match',
  'media_kind',
] as const satisfies readonly FilterKey[];
// `collapse_stacks` and `quality` are carried only when the person set them: left out, the server
// applies the library's own defaults to the viewer's list as it does to the grid.
const FLAG_TERMS = [
  'on_this_day',
  'favourite',
  'not_in_album',
  'has_location',
  'collapse_stacks',
  'smiling',
  'plate_text_to_check',
] as const satisfies readonly FilterKey[];
const LIST_TERMS = [
  'class_name',
  'place',
  'camera_model',
  'lens_model',
  'keyword',
  'person',
  'person_any',
  'event',
  'trip',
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
  const params = url.searchParams;
  const ctx: ViewerContext = {
    context: params.get(CONTEXT_KEY) ?? TIMELINE,
    filter: filterOfParams(params),
  };
  const order = params.get(ORDER_KEY);
  if (order) ctx.order = order;
  const words = params.get(WORDS_KEY);
  if (words) ctx.q = words;
  const language = params.get(LANGUAGE_KEY);
  if (words && language) ctx.language = language;
  return ctx;
}

/** The app path of a photo in `ctx`; `at` is the second a video hit opens at. Whatever is not the default (a context other than the
 *  timeline, an order other than taken, the words of a search) and every term the list was
 *  narrowed by ride in the query. */
export function photoHref(
  imageId: string,
  ctx: ViewerContext,
  slug?: string,
  at?: number | null,
): string {
  const base = libraryHref(`/library/photo/${encodeURIComponent(imageId)}`, slug);
  const params = new URLSearchParams();
  if (ctx.context !== TIMELINE) params.set(CONTEXT_KEY, ctx.context);
  if (ctx.order && ctx.order !== TAKEN) params.set(ORDER_KEY, ctx.order);
  if (ctx.q) params.set(WORDS_KEY, ctx.q);
  if (ctx.q && ctx.language) params.set(LANGUAGE_KEY, ctx.language);
  writeFilter(params, ctx.filter);
  if (at != null) params.set(AT_KEY, String(at));
  const q = params.toString();
  return q ? `${base}?${q}` : base;
}

/** The app path a tile opens: the photo in `ctx`, and a video found by what is in it (it carries a
 *  `moment`) at the second of that moment. Every grid opens its tiles through here, so a search hit,
 *  a class, a person and a memory all seek the same way. */
export function tileHref(
  photo: { image_id: string; moment?: { t_s: number } | null },
  ctx: ViewerContext,
  slug?: string,
): string {
  return photoHref(photo.image_id, ctx, slug, photo.moment?.t_s);
}

/** The second a video opens at (`?t=`, written for a search hit with a moment); null when absent or not a time. */
export function openAt(url: { searchParams: Params }): number | null {
  const raw = url.searchParams.get(AT_KEY);
  if (raw === null || raw.trim() === '') return null;
  const seconds = Number(raw);
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : null;
}

/** The neighbours read for `ctx`: `reach` photos each side of the open one. */
export function neighboursQuery(ctx: ViewerContext, reach: number): NeighboursQuery {
  return {
    ...ctx.filter,
    context: ctx.context,
    order: ctx.order ?? TAKEN,
    q: ctx.q ?? null,
    language: ctx.q ? (ctx.language ?? null) : null,
    example_image_id: null,
    reach,
  };
}

/** The list a photo was opened from, as the viewer's back button names it ("Search results",
 *  "Album", "Photos"): what the context and its filter say the list is. */
export function viewerBackWords(ctx: ViewerContext): string {
  return viewerBackLabel(viewerBackKey(ctx));
}

const has = (terms: readonly string[] | null | undefined): boolean => !!terms?.length;

/** What a context or filter says the list is, first match wins. */
const BACK_KEYS: ReadonlyArray<
  readonly [(ctx: ViewerContext) => boolean, ViewerBackKey]
> = [
  [(c) => c.context === 'search', 'search'],
  [(c) => c.context.startsWith('track:'), 'track'],
  [(c) => c.context.startsWith('smart_album:') || !!c.filter.smart_album, 'smart_album'],
  [(c) => c.context.startsWith('colour:'), 'colour'],
  [(c) => c.context.startsWith('album:') || !!c.filter.album, 'album'],
  [(c) => has(c.filter.person) || has(c.filter.person_any), 'person'],
  [(c) => has(c.filter.keyword), 'keyword'],
  [(c) => has(c.filter.place), 'place'],
  [(c) => has(c.filter.event) || has(c.filter.trip), 'event'],
  [(c) => !!c.filter.plate_text, 'vehicle'],
  [(c) => c.filter.media_kind === 'video', 'videos'],
];

function viewerBackKey(ctx: ViewerContext): ViewerBackKey {
  return BACK_KEYS.find(([matches]) => matches(ctx))?.[1] ?? 'photos';
}
