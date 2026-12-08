import { describe, expect, it, vi } from 'vitest';
import type { Facets } from '$contracts/ts/libraryWire';
import { FacetsStore } from '$lib/library/facetsStore.svelte';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const served = (n: number): Facets => ({
  fields: { class_name: [{ value: 'tree', label: 'tree', count: n }] },
  values_total: { class_name: 1 },
});

describe('the facets store', () => {
  it('asks for every field of the panel with the filter, and shows what comes back', async () => {
    const read = vi.fn().mockResolvedValue(served(3));
    const store = new FacetsStore(read);
    expect(store.status).toBe('loading');
    await store.show({ ...NO_FILTER, class_name: ['tree'] });
    expect(store.status).toBe('ready');
    expect(store.facets).toEqual(served(3));
    const query = read.mock.calls[0]![0];
    expect(query.class_name).toEqual(['tree']);
    expect(query.fields).toEqual([
      'year',
      'class_name',
      'place_country',
      'camera_model',
      'lens_model',
      'keyword',
    ]);
  });

  it('keeps the last facets on screen while the next ones load, and fails with a sentence', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(served(3))
      .mockRejectedValueOnce(new Error('The facets could not be counted.'));
    const store = new FacetsStore(read);
    await store.show(NO_FILTER);
    const next = store.show({ ...NO_FILTER, keyword: ['trip'] });
    expect(store.facets).toEqual(served(3));
    await next;
    expect(store.status).toBe('failed');
    expect(store.error).toBe('The facets could not be counted.');
  });

  it('drops the answer of a filter that was replaced', async () => {
    let first!: (f: Facets) => void;
    const read = vi
      .fn()
      .mockImplementationOnce(() => new Promise((resolve) => (first = resolve)))
      .mockResolvedValueOnce(served(9));
    const store = new FacetsStore(read);
    const a = store.show(NO_FILTER);
    await store.show({ ...NO_FILTER, keyword: ['x'] });
    first(served(1));
    await a;
    expect(store.facets).toEqual(served(9));
  });
});
