import { describe, expect, it, vi } from 'vitest';

const pageState = vi.hoisted(() => ({
  page: {
    url: new URL('http://x/p/home/library'),
    route: { id: '/p/[project]/library' },
    data: {} as unknown,
  },
}));
vi.mock('$app/state', () => pageState);

import { mountUi } from '$lib/test/mountUi';
import type { LibrarySummary } from '$contracts/ts/libraryWire';
import LibrarySidebar from './LibrarySidebar.svelte';

const summary = {
  photos_total: 4541,
  favourites: 0,
  albums: 0,
  places_total: 12,
} as LibrarySummary;

describe('LibrarySidebar', () => {
  it('shows the served counts and leaves out a badge that would only say 0', () => {
    const el = mountUi(LibrarySidebar, { summary });
    const text = el.textContent ?? '';
    expect(text).toContain('4,541');
    expect(text).toContain('12');
    const favourites = [...el.querySelectorAll('a')].find((a) =>
      a.textContent?.includes('Favorites'),
    );
    expect(favourites?.textContent?.trim()).toBe('Favorites');
  });

  it('names the administrator screen a member is on, in the sidebar and in the narrow select', () => {
    pageState.page.url = new URL('http://x/p/home/library/backup');
    pageState.page.route = { id: '/p/[project]/library/backup' };
    pageState.page.data = { session: { user: { role: 'member' } } };
    const el = mountUi(LibrarySidebar, { summary });
    const select = el.querySelector('select')!;
    expect(select.value).toBe('backup');
    expect(select.selectedOptions[0]?.textContent).toBe('Backup');
    const current = el.querySelector('nav a[aria-current="page"]');
    expect(current?.textContent).toContain('Backup');
  });

  it("leaves the administrator screens out of a member's list while they are on another screen", () => {
    pageState.page.url = new URL('http://x/p/home/library');
    pageState.page.route = { id: '/p/[project]/library' };
    pageState.page.data = { session: { user: { role: 'member' } } };
    const el = mountUi(LibrarySidebar, { summary });
    expect(
      [...el.querySelectorAll('select option')].map((o) => o.textContent),
    ).not.toContain('Backup');
  });
});
