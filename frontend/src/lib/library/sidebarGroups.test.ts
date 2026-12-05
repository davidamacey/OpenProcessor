import { beforeEach, describe, expect, it, vi } from 'vitest';

describe('the collapsed sidebar groups', () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.resetModules();
  });

  it('starts with every group open', async () => {
    const { sidebarGroups } = await import('./sidebarGroups.svelte');
    expect(sidebarGroups.isCollapsed('utilities')).toBe(false);
  });

  it('remembers a collapsed group for the tab and opens it again', async () => {
    const first = (await import('./sidebarGroups.svelte')).sidebarGroups;
    first.setOpen('utilities', false);
    expect(first.isCollapsed('utilities')).toBe(true);
    vi.resetModules();
    const again = (await import('./sidebarGroups.svelte')).sidebarGroups;
    expect(again.isCollapsed('utilities')).toBe(true);
    again.setOpen('utilities', true);
    expect(again.isCollapsed('utilities')).toBe(false);
  });

  it('ignores a stored value that is not a list of ids', async () => {
    sessionStorage.setItem('op.librarySidebar.collapsed', '{"x":1}');
    const { sidebarGroups } = await import('./sidebarGroups.svelte');
    expect(sidebarGroups.collapsed).toEqual([]);
  });
});
