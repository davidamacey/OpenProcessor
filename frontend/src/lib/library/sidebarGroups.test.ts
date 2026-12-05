import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { uiPreferencesStore } from '$lib/uiPreferences.svelte';
import { sidebarGroups } from './sidebarGroups.svelte';

const ok = (): Response =>
  new Response('{}', { status: 200, headers: { 'content-type': 'application/json' } });

beforeEach(() => {
  uiPreferencesStore.reset();
  sessionStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

describe('the collapsed sidebar groups', () => {
  it('starts with every group open', () => {
    expect(sidebarGroups.isCollapsed('utilities')).toBe(false);
    expect(sidebarGroups.collapsed).toEqual([]);
  });

  it('folds a group at once and saves it as the person’s preference', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => ok());
    vi.stubGlobal('fetch', fetchMock);
    sidebarGroups.setOpen('utilities', false);
    expect(sidebarGroups.isCollapsed('utilities')).toBe(true);
    await uiPreferencesStore.commit({});
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(String(url)).toContain('/account/ui_preferences');
    expect(JSON.parse(init.body as string)).toEqual({
      sidebar: { collapsed_groups: ['utilities'] },
    });
  });

  it('opens it again and keeps the other groups folded', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => ok()),
    );
    sidebarGroups.setOpen('utilities', false);
    sidebarGroups.setOpen('server', false);
    sidebarGroups.setOpen('utilities', true);
    expect(sidebarGroups.collapsed).toEqual(['server']);
  });

  it('follows the person: the groups the server says are folded are folded', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            tile_size: {
              timeline: 2,
              search: 2,
              collections: 2,
              people: 2,
              duplicates: 2,
              workspace: 2,
            },
            sidebar: { collapsed_groups: ['server'] },
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      ),
    );
    await uiPreferencesStore.load();
    expect(sidebarGroups.isCollapsed('server')).toBe(true);
  });

  it('never touches the browser’s own storage', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => ok()),
    );
    const set = vi.spyOn(Storage.prototype, 'setItem');
    sidebarGroups.setOpen('utilities', false);
    expect(set).not.toHaveBeenCalled();
  });
});
