import { beforeEach, describe, expect, it, vi } from 'vitest';

const nav = vi.hoisted(() => ({ goto: vi.fn() }));
vi.mock('$app/navigation', () => nav);
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';

const photo = { image_id: 'p1' };
const press = (init: MouseEventInit = {}) => new MouseEvent('click', init);

let refresh: ReturnType<typeof vi.fn<() => void>>;
let list: FlatPhotoList;

beforeEach(() => {
  nav.goto.mockReset();
  refresh = vi.fn<() => void>();
  list = new FlatPhotoList('things', () => NO_FILTER, refresh);
});

describe('FlatPhotoList', () => {
  it('opens the photo on a plain press and selects it with a modifier', () => {
    list.press(photo, press());
    expect(nav.goto).toHaveBeenCalledOnce();
    expect(String(nav.goto.mock.calls[0][0])).toMatch(/\/library\/photo\/p1$/);
    list.press(photo, press({ ctrlKey: true }));
    expect(list.has(photo)).toBe(true);
    expect(list.selection.empty).toBe(false);
  });

  it('selects on every press while something is selected, and the check toggles', () => {
    list.check(photo);
    expect(list.has(photo)).toBe(true);
    list.press({ image_id: 'p2' }, press());
    expect(nav.goto).not.toHaveBeenCalled();
    expect(list.has({ image_id: 'p2' })).toBe(true);
    list.check(photo);
    expect(list.has(photo)).toBe(false);
  });

  it('runs an act on the selection once, re-reads, and clears the selection', async () => {
    list.check(photo);
    const write = vi.fn().mockResolvedValue({
      dry_run: false,
      n_photos: 1,
      changes: {},
      op_id: null,
      job_id: null,
    });
    const done = list.act('x', { write, done: (n) => `${n} done` });
    expect(list.busy).toBe('x');
    await list.act('y', { write, done: (n) => `${n} done` });
    await done;
    expect(write).toHaveBeenCalledTimes(1);
    expect(write.mock.calls[0][0]).toMatchObject({ image_ids: ['p1'] });
    expect(refresh).toHaveBeenCalled();
    expect(list.busy).toBeNull();
    expect(list.selection.empty).toBe(true);
  });

  it('does nothing for an act while nothing is selected', async () => {
    const write = vi.fn();
    await list.act('x', { write, done: () => '' });
    expect(write).not.toHaveBeenCalled();
  });
});
