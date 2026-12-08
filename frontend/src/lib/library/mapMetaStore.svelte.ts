/**
 * Whether the library has a map and what draws it (the tile address, the zoom limit, how many
 * photos have a position). Read once per screen that shows a map: the places map and a track's
 * map share it.
 */
import { apiErrorText } from '$lib/api_errors';
import { getLibraryMapMeta } from '$lib/api_map';
import type { MapMeta } from '$lib/types_map';

export class MapMetaStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  meta = $state<MapMeta | null>(null);
  error = $state<string | null>(null);

  #ctrl = new AbortController();

  async load(): Promise<void> {
    this.#ctrl.abort();
    const ctrl = (this.#ctrl = new AbortController());
    this.status = 'loading';
    try {
      const meta = await getLibraryMapMeta(ctrl.signal);
      if (ctrl.signal.aborted) return;
      this.meta = meta;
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
