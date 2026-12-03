import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import EventList from './EventList.svelte';

vi.mock('$lib/api_libraryCalendar', () => ({
  getEvents: vi.fn(() => new Promise(() => {})),
  rebuildEvents: vi.fn(),
}));
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/') } }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

describe('EventList header', () => {
  it('draws Rebuild all events and Update events with different icons, as they are different acts', () => {
    const el = mountUi(EventList);
    flushSync();
    const svg = (id: string) => el.querySelector(`[data-testid="${id}"] svg`)!.innerHTML;
    expect(svg('rebuild-events')).not.toBe(svg('update-events'));
  });

  it('keeps the two acts together on one row on a phone instead of two full-width buttons', () => {
    const el = mountUi(EventList);
    flushSync();
    const rebuild = el.querySelector('[data-testid="rebuild-events"]')!;
    const update = el.querySelector('[data-testid="update-events"]')!;
    expect(rebuild.parentElement).toBe(update.parentElement);
    expect(rebuild.parentElement!.className).toContain('flex-wrap');
    expect(rebuild.className).not.toContain('max-sm:w-full');
  });
});
