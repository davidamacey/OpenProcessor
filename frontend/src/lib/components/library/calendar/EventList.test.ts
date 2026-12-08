import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import EventList from './EventList.svelte';

const { getEvents } = vi.hoisted(() => ({ getEvents: vi.fn() }));
vi.mock('$lib/api_libraryCalendar', () => ({ getEvents, rebuildEvents: vi.fn() }));
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/') } }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

laidOut();

describe('EventList header', () => {
  beforeEach(() => {
    getEvents.mockImplementation(() => new Promise(() => {}));
  });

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

  it('offers Update events once when there are no events, and names the full search apart', async () => {
    getEvents.mockResolvedValue({
      events: [],
      next_cursor: null,
      total: 0,
      total_capped: false,
      total_unknown: false,
    });
    const el = mountUi(EventList);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="empty-state"]')).not.toBeNull(),
    );
    expect(el.textContent!.match(/Update events/g)).toHaveLength(2);
    expect(el.querySelector('[data-testid="rebuild-events"]')).toBeNull();
  });

  it('labels the full search so it does not read as a second Update events', () => {
    const el = mountUi(EventList);
    flushSync();
    expect(el.querySelector('[data-testid="rebuild-events"]')!.textContent).toContain(
      'Search all photos again',
    );
  });

  it('asks for the notable events by default', () => {
    mountUi(EventList);
    flushSync();
    expect(getEvents).toHaveBeenCalledWith(expect.objectContaining({ notable: true }));
  });

  it('offers the routine days apart from the kinds', () => {
    const el = mountUi(EventList);
    flushSync();
    expect(el.textContent).toContain('Every day');
    expect(el.textContent).toContain('Notable');
  });
});
