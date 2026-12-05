import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { uiPreferencesStore } from '$lib/uiPreferences.svelte';
import { tileSizeStore } from './tileSize.svelte';

const ok = (): Response =>
  new Response('{}', { status: 200, headers: { 'content-type': 'application/json' } });

beforeEach(() => uiPreferencesStore.reset());
afterEach(() => vi.unstubAllGlobals());

describe('tileSizeStore', () => {
  it('starts every family at the middle rung, where a screen keeps its own base size', () => {
    for (const f of [
      'timeline',
      'search',
      'collections',
      'people',
      'duplicates',
      'workspace',
    ] as const) {
      expect(tileSizeStore.rung(f)).toBe(2);
      expect(tileSizeStore.px(f, 180)).toBe(180);
    }
  });

  it('keeps a size per family', () => {
    tileSizeStore.preview('search', 4);
    expect(tileSizeStore.rung('search')).toBe(4);
    expect(tileSizeStore.rung('timeline')).toBe(2);
    expect(tileSizeStore.px('search', 200)).toBeGreaterThan(
      tileSizeStore.px('timeline', 200),
    );
  });

  it('saves the rung only when it is committed, and as the served preference', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => ok());
    vi.stubGlobal('fetch', fetchMock);
    tileSizeStore.preview('people', 0);
    expect(fetchMock).not.toHaveBeenCalled();
    await tileSizeStore.commit('people', 0);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(String(url)).toContain('/account/ui_preferences');
    expect(JSON.parse(init.body as string)).toEqual({ tile_size: { people: 0 } });
  });

  it('steps bigger and smaller one rung and stops at the ends', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => ok()),
    );
    await tileSizeStore.bigger('timeline');
    expect(tileSizeStore.rung('timeline')).toBe(3);
    await tileSizeStore.bigger('timeline');
    await tileSizeStore.bigger('timeline');
    expect(tileSizeStore.rung('timeline')).toBe(4);
    for (let i = 0; i < 6; i++) await tileSizeStore.smaller('timeline');
    expect(tileSizeStore.rung('timeline')).toBe(0);
  });

  it('follows the person: a size read from the server is the size drawn', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            tile_size: {
              timeline: 1,
              search: 3,
              collections: 2,
              people: 2,
              duplicates: 2,
              workspace: 4,
            },
            sidebar: { collapsed_groups: [] },
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      ),
    );
    await uiPreferencesStore.load();
    expect([
      tileSizeStore.rung('timeline'),
      tileSizeStore.rung('search'),
      tileSizeStore.rung('workspace'),
    ]).toEqual([1, 3, 4]);
  });
});
