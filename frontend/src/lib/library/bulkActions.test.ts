import { afterEach, describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { BULK_ACTIONS } from '$lib/library/bulkActions';

afterEach(() => {
  document.body.innerHTML = '';
});

describe('the bulk bar entries', () => {
  it('has Add to album, which opens its dialog on the selection and writes nothing itself', () => {
    const entry = BULK_ACTIONS.find((a) => a.id === 'album');
    expect(entry).toMatchObject({ label: 'Add to album', icon: 'album' });
    expect(entry?.act).toBeUndefined();
    entry!.open!([{ image_ids: ['p1'], filter: null, buckets: null }]);
    flushSync();
    expect(document.querySelector('[data-testid="add-to-album-dialog"]')).not.toBeNull();
  });

  it('gives every entry one id', () => {
    const ids = BULK_ACTIONS.map((a) => a.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});
