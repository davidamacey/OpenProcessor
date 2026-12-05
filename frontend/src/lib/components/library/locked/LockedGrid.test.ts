/**
 * The locked folder's photo list: pages by the served cursor, searches inside the folder only,
 * reports the served time left on every page, hands a "shut" refusal to the door and moves
 * selected photos out.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { refusal } from '$components/account/testSupport';

const sentinels = stubSentinels();

const api = vi.hoisted(() => ({
  listLockedPhotos: vi.fn(),
  moveOutOfLocked: vi.fn(),
  moveIntoLocked: vi.fn(),
}));
vi.mock('$lib/api_libraryLocked', async (orig) => ({
  ...(await orig<typeof import('$lib/api_libraryLocked')>()),
  ...api,
}));
const toast = vi.hoisted(() => ({ push: vi.fn(), error: vi.fn(), success: vi.fn() }));
vi.mock('$stores/toast.svelte', () => ({ toastStore: toast }));

import LockedGrid from './LockedGrid.svelte';

class Observer {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', Observer);
// jsdom lays nothing out: the grid is given a width so it draws its tiles.
Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
  configurable: true,
  get: () => 1000,
});

const tile = (id: string) => ({
  image_id: id,
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: `/t/${id}`,
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: id,
  stack_size: null,
});
const page = (ids: string[], over: Record<string, unknown> = {}) => ({
  photos: ids.map(tile),
  total: ids.length,
  total_capped: false,
  total_unknown: false,
  next_cursor: null,
  media: 'photo',
  elevated_until: '2026-12-01T09:45:00Z',
  ...over,
});
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const open = (over: Record<string, unknown> = {}) => {
  const handlers = { onextend: vi.fn(), onshut: vi.fn(), ...over };
  const el = mountUi(LockedGrid, handlers);
  return { el, ...handlers };
};

describe('LockedGrid', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    for (const f of Object.values(toast)) f.mockReset();
  });

  it('shows the folder as the library grid and reports the served instant of every page', async () => {
    api.listLockedPhotos.mockResolvedValue(page(['p1', 'p2']));
    const { onextend } = open();
    await vi.waitFor(() => expect(q('locked-total')!.textContent).toContain('2 photos'));
    expect(onextend).toHaveBeenCalledWith('2026-12-01T09:45:00Z');
    expect(document.body.querySelectorAll('[data-image-id]').length).toBe(2);
    expect(api.listLockedPhotos.mock.calls[0]![0]).toEqual({ q: null, cursor: null });
  });

  it('an empty folder says what to do', async () => {
    api.listLockedPhotos.mockResolvedValue(page([]));
    open();
    await vi.waitFor(() => expect(q('empty-state')).not.toBeNull());
    expect(q('empty-state')!.textContent).toContain('Nothing in the locked folder');
  });

  it('searching reads the folder again with the words, and an empty answer says so', async () => {
    api.listLockedPhotos.mockResolvedValueOnce(page(['p1'])).mockResolvedValue(page([]));
    open();
    await vi.waitFor(() =>
      expect(document.body.querySelector('[data-image-id]')).not.toBeNull(),
    );
    const box = q('locked-search') as HTMLInputElement;
    box.value = 'beach';
    box.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    box.form!.requestSubmit();
    await vi.waitFor(() =>
      expect(api.listLockedPhotos.mock.calls.at(-1)![0]).toEqual({
        q: 'beach',
        cursor: null,
      }),
    );
    await vi.waitFor(() =>
      expect(q('empty-state')!.textContent).toContain('No photos match'),
    );
  });

  it('reads the next served page by its cursor when the list nears its end', async () => {
    api.listLockedPhotos
      .mockResolvedValueOnce(page(['p1'], { total: 2, next_cursor: 'c2' }))
      .mockResolvedValueOnce(page(['p2'], { total: 2 }));
    open();
    await vi.waitFor(() => expect(q('locked-more')).not.toBeNull());
    sentinels.enter();
    await vi.waitFor(() =>
      expect(document.body.querySelectorAll('[data-image-id]').length).toBe(2),
    );
    expect(api.listLockedPhotos.mock.calls[1]![0]).toEqual({ q: null, cursor: 'c2' });
  });

  it('a page refused because the folder is shut goes to the door', async () => {
    api.listLockedPhotos.mockRejectedValue(
      refusal(
        423,
        'locked_folder_locked',
        'The locked folder is shut. Enter your PIN to open it.',
      ),
    );
    const { onshut } = open();
    await vi.waitFor(() => expect(onshut).toHaveBeenCalled());
  });

  it('another failure shows its error and retries without shutting the door', async () => {
    api.listLockedPhotos.mockRejectedValueOnce(new Error('could not read'));
    const { onshut } = open();
    await vi.waitFor(() => expect(q('error-state')).not.toBeNull());
    expect(onshut).not.toHaveBeenCalled();
    api.listLockedPhotos.mockResolvedValue(page(['p1']));
    q('error-state')!.querySelector('button')!.click();
    await vi.waitFor(() =>
      expect(document.body.querySelector('[data-image-id]')).not.toBeNull(),
    );
  });

  it('moves the selected photos out and reads the folder again', async () => {
    api.listLockedPhotos.mockResolvedValue(page(['p1', 'p2']));
    api.moveOutOfLocked.mockResolvedValue({
      count: 1,
      dry_run: false,
      op_id: 'op1',
      sentence: '1 photo moved out of the locked folder.',
    });
    open();
    await vi.waitFor(() =>
      expect(document.body.querySelector('[data-image-id]')).not.toBeNull(),
    );
    document.body.querySelector<HTMLElement>('[aria-label="Select p1"]')!.click();
    flushSync();
    await vi.waitFor(() => expect(q('locked-bar')).not.toBeNull());
    q('locked-move-out')!.click();
    await vi.waitFor(() =>
      expect(api.moveOutOfLocked).toHaveBeenCalledWith({
        image_ids: ['p1'],
        filter: null,
        buckets: null,
      }),
    );
    await vi.waitFor(() => expect(api.listLockedPhotos).toHaveBeenCalledTimes(2));
    expect(toast.push.mock.calls[0]![0].text).toBe(
      '1 photo moved out of the locked folder',
    );
    expect(toast.push.mock.calls[0]![0].action.label).toBe('Undo');
  });
});
