/**
 * What the sentence in the search box was read as, and which search that reading allows.
 * A reading answers one address (`key`). A question that could not be answered (the call failed
 * or ran out of time) is a `failure`: no search is run for it, because results for the words as
 * typed would look like an answer to the question. A sentence the rules could not read is still
 * searched as typed, with its note.
 */
import type { LibraryFilter, Understood } from '$contracts/ts/libraryWire';
import { mergeUnderstood } from '$lib/library/searchUrl';

export interface Reading {
  key: string;
  understood: Understood | null;
  note: string | null;
  modelLabel: string | null;
  /** The served error of a question that was not answered; null otherwise. */
  failure?: string | null;
}

/** The words and the filter to search: the address's filter with the filter of the applied chips added,
 *  and the served `query` (the sentence without the words of the applied chips) as the words, read in the
 *  language the whole sentence was. Null while
 *  the sentence is being read, and for a question that failed (the page shows its error). */
export function effectiveSearch(
  search: { q: string; filter: LibraryFilter },
  current: Reading | null,
): { q: string; filter: LibraryFilter; language?: string } | null {
  if (search.q === '') return { q: '', filter: search.filter };
  if (!current || current.failure) return null;
  const read = current.understood;
  if (!read) return { q: search.q, filter: search.filter };
  return {
    q: read.query ?? '',
    filter: mergeUnderstood(search.filter, read.filter),
    language: read.language,
  };
}
