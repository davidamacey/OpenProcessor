/**
 * The context a photo is opened in: the served list its arrows walk (the timeline by default,
 * later an album or a search) and the filter that list was narrowed by. It lives in the address
 * (`?context=` and the list's own `?class=`), so Back, a reload and a shared link keep it.
 */
import type { LibraryFilter, NeighboursQuery } from '$contracts/ts/libraryWire';
import { filterOf, libraryHref } from '$lib/library/libraryUrl';

const CONTEXT_KEY = 'context';
const TIMELINE = 'timeline';

export interface ViewerContext {
  /** `timeline`, `album:<id>`, `smart_album:<id>`, `search:<token>` or `track:<id>`. */
  context: string;
  filter: LibraryFilter;
}

export function contextOf(url: {
  searchParams: { get(key: string): string | null; getAll(key: string): string[] };
}): ViewerContext {
  return {
    context: url.searchParams.get(CONTEXT_KEY) ?? TIMELINE,
    filter: filterOf(url),
  };
}

/** The app path of a photo in `ctx`. A context other than the timeline, and the classes of the
 *  list, ride in the query. */
export function photoHref(imageId: string, ctx: ViewerContext, slug?: string): string {
  const base = libraryHref(`/library/photo/${encodeURIComponent(imageId)}`, slug);
  const params = new URLSearchParams();
  if (ctx.context !== TIMELINE) params.set(CONTEXT_KEY, ctx.context);
  for (const c of ctx.filter.class_name ?? []) params.append('class', c);
  const q = params.toString();
  return q ? `${base}?${q}` : base;
}

export function neighboursQuery(ctx: ViewerContext): NeighboursQuery {
  return { ...ctx.filter, context: ctx.context };
}
