import { describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ page: vi.fn(), status: vi.fn() }));
vi.mock('$lib/api_libraryThings', () => ({
  getThings: api.page,
  getThingsStatus: api.status,
}));
import ThingsScreen from './ThingsScreen.svelte';

describe('Things with nothing to show', () => {
  it.each([
    ['off', 'Things are off'],
    ['on', 'No things found yet'],
  ])('%s: links to Jobs, where the build is', async (state, title) => {
    setScopedPrefix('/curation/projects/holiday');
    api.status.mockResolvedValue({ state, reason: 'Served reason.' });
    api.page.mockResolvedValue({ items: [], groups: [], next_cursor: null });
    const el = mountUi(ThingsScreen);
    await vi.waitFor(() => expect(el.textContent).toContain(title));
    expect(
      el.querySelector('[data-testid="things-jobs-link"]')?.getAttribute('href'),
    ).toContain('/library/jobs');
  });
});
