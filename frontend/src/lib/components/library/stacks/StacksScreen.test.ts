/** The stack list says, on each card, the words the server serves for why it is a stack. */
import { flushSync, mount, unmount } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import type { StackSummary } from '$contracts/ts/libraryWire';
import { listCache } from '$lib/listCache';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { photoTile } from '$lib/test/fixtures/libraryWire';

const api = vi.hoisted(() => ({ listStacks: vi.fn() }));
vi.mock('$lib/api_libraryStacks', () => ({
  STACKS_PAGE_LIMIT: 60,
  listStacks: api.listStacks,
}));
import StacksScreen from '$components/library/stacks/StacksScreen.svelte';

const summary = (id: string, reason: string, reason_label: string): StackSummary => ({
  group_id: id,
  size: 2,
  top: photoTile(`${id}-top`),
  top_source: 'auto',
  reason,
  reason_label,
});

laidOut();
describe('the stack list', () => {
  it('writes the served reason label on each card, whatever the reason', async () => {
    api.listStacks.mockResolvedValue({
      next_cursor: null,
      total: 2,
      total_capped: false,
      total_unknown: false,
      stacks: [
        summary('g1', 'near_copy', 'Near copies'),
        summary('g2', 'edited_copy', 'Words the server chose'),
      ],
    });
    const screen = mountUi(StacksScreen);
    await vi.waitFor(() => {
      flushSync();
      expect(screen.querySelectorAll('[data-testid=stack-reason]')).toHaveLength(2);
    });
    const reasons = [...screen.querySelectorAll('[data-testid=stack-reason]')].map((e) =>
      e.textContent?.trim(),
    );
    expect(reasons).toEqual(['Near copies', 'Words the server chose']);
  });

  it('draws only the cards near the screen of a long list, and says where each stands', async () => {
    const stacks = Array.from({ length: 500 }, (_, i) =>
      summary(`g${i}`, 'near_copy', 'Near'),
    );
    api.listStacks.mockResolvedValue({
      next_cursor: null,
      total: 500,
      total_capped: false,
      total_unknown: false,
      stacks,
    });
    const screen = mountUi(StacksScreen);
    await settle();
    const drawn = screen.querySelectorAll('[data-testid=stack-card]').length;
    expect(drawn).toBeGreaterThan(0);
    expect(drawn).toBeLessThan(60);
    const feed = screen.querySelector('[role=feed]')!;
    expect(feed.getAttribute('aria-label')).toBe('Stacks');
    expect(feed.querySelector('[role=article]')!.getAttribute('aria-setsize')).toBe(
      '500',
    );
  });

  it('shows the cards of the last visit at once when the screen is opened again', async () => {
    listCache.clear();
    const first = {
      next_cursor: null,
      total: 1,
      total_capped: false,
      total_unknown: false,
    };
    api.listStacks.mockResolvedValueOnce({
      ...first,
      stacks: [summary('g1', 'a', 'Kept')],
    });
    const target = document.createElement('div');
    document.body.appendChild(target);
    const visit = mount(StacksScreen, { target });
    await settle();
    expect(target.textContent).toContain('Kept');
    unmount(visit);
    // The server has not answered yet when the screen opens again: the kept card is there.
    api.listStacks.mockReturnValueOnce(new Promise(() => {}));
    const again = mount(StacksScreen, { target });
    await settle();
    expect(target.querySelector('[data-testid=stack-loading]')).toBeNull();
    expect(target.textContent).toContain('Kept');
    unmount(again);
    target.remove();
  });
});
