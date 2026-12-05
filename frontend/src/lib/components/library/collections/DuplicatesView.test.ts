import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import DuplicatesView from './DuplicatesView.svelte';

const ctl = {
  groups: [{ group_id: 'g1', size: 3, representative_thumbnail_url: '/t/1' }],
  groupsLoaded: true,
  groupsError: null as string | null,
  groupsLoading: false,
  hasMore: false,
  busyLevel: null,
  runMessage: null,
  runError: null,
  emptyTitle: null,
  emptyReason: null,
  showGroups: vi.fn(),
  loadGroups: vi.fn(),
  startRun: vi.fn(),
  dispose: vi.fn(),
};
vi.mock('$lib/nearDup/nearDupPageController.svelte', () => ({
  createNearDupPageController: () => ctl,
}));
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/library/duplicates') } }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const tileSize = (el: HTMLElement) =>
  (
    el.querySelector('[data-testid="duplicates-page"]') as HTMLElement
  ).style.getPropertyValue('--tile-size');

beforeEach(() => {
  Object.defineProperty(window, 'innerWidth', { value: 1440, configurable: true });
});

describe('DuplicatesView', () => {
  it('calls its groups similar photos, the same word the group dialog uses', async () => {
    const el = mountUi(DuplicatesView);
    await settle();
    expect(el.textContent).toContain('1 group of similar photos');
    expect(el.textContent).not.toContain('identical');
  });

  it('starts at two columns on a phone: a narrower base picture than on a desktop', async () => {
    const wide = mountUi(DuplicatesView);
    await settle();
    Object.defineProperty(window, 'innerWidth', { value: 430, configurable: true });
    const phone = mountUi(DuplicatesView);
    await settle();
    expect(parseInt(tileSize(wide))).toBe(220);
    expect(parseInt(tileSize(phone))).toBe(150);
  });
});
