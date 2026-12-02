import { describe, expect, it, vi } from 'vitest';
import { ColourStore } from '$lib/library/colourStore.svelte';

const served = {
  colours: [
    { name: 'red', label: 'Red', swatch: '#d32f2f' },
    { name: 'blue', label: 'Blue', swatch: '#1976d2' },
  ],
  without_colours: 12,
  without_colours_capped: false,
  sentence: '12 photos have no colours yet.',
};

describe('ColourStore', () => {
  it('reads the colours once and names a colour by its served label', async () => {
    const read = vi.fn().mockResolvedValue(served);
    const store = new ColourStore(read);
    expect(store.status).toBe('loading');
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.labelOf('blue')).toBe('Blue');
    expect(store.labelOf('green')).toBeUndefined();
    expect(store.choices?.sentence).toBe('12 photos have no colours yet.');
  });

  it('says what went wrong in the server words, and reads again on a retry', async () => {
    const read = vi
      .fn()
      .mockRejectedValueOnce(new Error('The colours could not be read.'))
      .mockResolvedValueOnce(served);
    const store = new ColourStore(read);
    await store.load();
    expect(store.status).toBe('failed');
    expect(store.error).toContain('The colours could not be read.');
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.error).toBeNull();
  });
});
