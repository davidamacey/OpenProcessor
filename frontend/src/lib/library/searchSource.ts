/**
 * Where the Search screen reads its photos from. One colour picked with nothing else (no words, no
 * other term) is what a person means by "the red photos": the colour's own list, strongest first
 * (`GET {L}/colours/{colour}/photos`). Anything else is the library search. Both answer pages of
 * tiles with a cursor and the totals; the choice is made here so the screen holds none of it.
 */
import type { CollectionHit, LibraryFilter, PhotoTile } from '$contracts/ts/libraryWire';
import { getColourPhotos } from '$lib/api_libraryBrowse';
import { getSearch } from '$lib/api_libraryPlaces';
import type { ViewerContext } from '$lib/library/viewerContext';

interface SearchState {
  q: string;
  filter: LibraryFilter;
  /** The language the words were read in, when the sentence they came from was understood. */
  language?: string;
}

/** One page of results, whichever route read it. */
export interface SearchPage {
  photos: PhotoTile[];
  total: number;
  total_capped: boolean;
  total_unknown: boolean;
  next_cursor: string | null;
  /** The query as the search understood it; null for a colour's list. */
  echo: string | null;
  /** Collections the words found, on the first page of a search; none for a colour's list. */
  collections: CollectionHit[];
  /** The colour whose list this is, strongest first; null for a search. */
  ranked: string | null;
}

/** A term that narrows nothing: not set, empty, or the default visibility. */
function unset(value: unknown): boolean {
  if (value === null || value === undefined || value === 'default') return true;
  return Array.isArray(value) && value.length === 0;
}

/** The colour of the one colour that is the only term of the search; null for any other search. */
export function rankedColour(state: SearchState): string | null {
  const { colour, ...rest } = state.filter;
  if (state.q !== '' || colour?.length !== 1) return null;
  return Object.values(rest).every(unset) ? colour[0] : null;
}

/** The page after `cursor` of the search `state`, from the colour's list or the library search. */
export async function fetchSearchPage(
  state: SearchState,
  cursor: string | null,
  limit: number,
  signal?: AbortSignal,
): Promise<SearchPage> {
  const ranked = rankedColour(state);
  if (ranked !== null) {
    const res = await getColourPhotos(
      ranked,
      { ...state.filter, colour: null, cursor, limit },
      signal,
    );
    return {
      photos: res.photos,
      total: res.total,
      total_capped: res.total_capped,
      total_unknown: res.total_unknown,
      next_cursor: res.next_cursor,
      echo: null,
      collections: [],
      ranked,
    };
  }
  const res = await getSearch(
    {
      ...state.filter,
      q: state.q || null,
      language: state.q ? (state.language ?? null) : null,
      cursor,
      limit,
    },
    signal,
  );
  return {
    photos: res.photos,
    total: res.total,
    total_capped: res.total_capped,
    total_unknown: res.total_unknown,
    next_cursor: res.next_cursor,
    echo: res.query_echo,
    collections: res.collections ?? [],
    ranked: null,
  };
}

/** The list a photo of these results is opened in: the viewer walks the colour's list by strength, or
 *  the search, so its arrows and filmstrip follow the order the grid showed. */
export function viewerContextFor(state: SearchState): ViewerContext {
  const colour = rankedColour(state);
  if (colour !== null) {
    return { context: `colour:${colour}`, filter: { ...state.filter, colour: null } };
  }
  return {
    context: 'search',
    filter: state.filter,
    ...(state.q ? { q: state.q } : {}),
    ...(state.q && state.language ? { language: state.language } : {}),
  };
}
