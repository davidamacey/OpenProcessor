import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { API_PREFIX } from '$lib/api';
import { toastStore } from '$stores/toast.svelte';
import { uiPreferencesStore } from './uiPreferences.svelte';

const URL = `${API_PREFIX}/account/ui_preferences`;

const served = (over: object = {}) => ({
  tile_size: {
    timeline: 2,
    search: 2,
    collections: 2,
    people: 2,
    duplicates: 2,
    workspace: 2,
  },
  sidebar: { collapsed_groups: [] },
  ...over,
});

const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

beforeEach(() => {
  uiPreferencesStore.reset();
  toastStore.toasts = [];
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('uiPreferencesStore', () => {
  it('reads the served preferences once', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        json(served({ tile_size: { ...served().tile_size, search: 4 } })),
      );
    vi.stubGlobal('fetch', fetchMock);
    await uiPreferencesStore.load();
    await uiPreferencesStore.load();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0]![0])).toContain(URL);
    expect(uiPreferencesStore.value.tile_size.search).toBe(4);
    expect(uiPreferencesStore.loaded).toBe(true);
  });

  it('keeps the defaults and tries again when the read fails', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json({ detail: 'refused' }, 403))
      .mockResolvedValueOnce(json(served({ sidebar: { collapsed_groups: ['tools'] } })));
    vi.stubGlobal('fetch', fetchMock);
    await uiPreferencesStore.load();
    expect(uiPreferencesStore.loaded).toBe(false);
    expect(uiPreferencesStore.value.tile_size.timeline).toBe(2);
    await uiPreferencesStore.load();
    expect(uiPreferencesStore.value.sidebar.collapsed_groups).toEqual(['tools']);
  });

  it('previews without saving and commits only the named keys', async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(served()));
    vi.stubGlobal('fetch', fetchMock);
    uiPreferencesStore.preview({ tile_size: { people: 4 } });
    expect(uiPreferencesStore.value.tile_size.people).toBe(4);
    expect(fetchMock).not.toHaveBeenCalled();
    await uiPreferencesStore.commit({ tile_size: { people: 4 } });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0]!;
    expect(init.method).toBe('PATCH');
    expect(JSON.parse(init.body as string)).toEqual({ tile_size: { people: 4 } });
  });

  it('puts the keys back where the server has them, and says why, when a save is refused', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        json(
          {
            detail: { error: 'invalid_request', message: 'a rung is 0 to 4' },
          },
          422,
        ),
      ),
    );
    await uiPreferencesStore.commit({ tile_size: { search: 3 } });
    expect(uiPreferencesStore.value.tile_size.search).toBe(2);
    expect(toastStore.toasts.some((t) => t.kind === 'error')).toBe(true);
  });

  it('writes in the order the changes were made', async () => {
    const bodies: unknown[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init: RequestInit) => {
        bodies.push(JSON.parse(init.body as string));
        return json(served());
      }),
    );
    void uiPreferencesStore.commit({ tile_size: { search: 3 } });
    await uiPreferencesStore.commit({ sidebar: { collapsed_groups: ['tools'] } });
    expect(bodies).toEqual([
      { tile_size: { search: 3 } },
      { sidebar: { collapsed_groups: ['tools'] } },
    ]);
  });
});
