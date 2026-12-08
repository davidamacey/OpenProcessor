/**
 * The facets beside the search results: asks the server for the values of every facet field
 * among the photos a filter keeps. The last facets stay on screen while the next ones load, so
 * the panel does not flash on every filter change; an answer for a filter that was replaced is
 * dropped.
 */
import type { Facets, LibraryFilter } from '$contracts/ts/libraryWire';
import { getFacets } from '$lib/api_libraryPlaces';
import { apiErrorText } from '$lib/api_errors';
import { FACET_FIELDS } from '$lib/library/facets';

/** Values asked for per field. */
const VALUES_PER_FIELD = 12;

type ReadFacets = typeof getFacets;

export class FacetsStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  facets = $state<Facets | null>(null);
  error = $state<string | null>(null);

  readonly #read: ReadFacets;
  #ctrl = new AbortController();

  constructor(read: ReadFacets = getFacets) {
    this.#read = read;
  }

  /** Reads the facets of `filter`. */
  async show(filter: LibraryFilter): Promise<void> {
    this.#ctrl.abort();
    const ctrl = (this.#ctrl = new AbortController());
    if (!this.facets) this.status = 'loading';
    try {
      const got = await this.#read(
        {
          ...filter,
          fields: FACET_FIELDS.map((f) => f.field),
          limit: VALUES_PER_FIELD,
        },
        ctrl.signal,
      );
      if (ctrl.signal.aborted) return;
      this.facets = got;
      this.error = null;
      this.status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.error = apiErrorText(e);
      this.status = 'failed';
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
