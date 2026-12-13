import { describe, expect, it, vi } from 'vitest';
import type { FocusMap } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { FocusOverlayState } from '$lib/library/focusOverlay.svelte';

const MAP: FocusMap = {
  cols: 2,
  rows: 1,
  cells: [10, 200],
  regions: [],
  cause: null,
  legend: { soft: 'Soft', sharp: 'Sharp' },
};

describe('FocusOverlayState', () => {
  it('reads the map once, on the first time it is turned on', async () => {
    const get = vi.fn().mockResolvedValue(MAP);
    const state = new FocusOverlayState(get);
    await state.toggle('p1');
    expect([state.shown, state.status, state.map]).toEqual([true, 'ready', MAP]);
    await state.toggle('p1');
    expect(state.shown).toBe(false);
    await state.toggle('p1');
    expect(state.shown).toBe(true);
    expect(get).toHaveBeenCalledTimes(1);
  });

  it('says a photo has no grid yet in the served words and draws nothing', async () => {
    const body = {
      detail: { error: 'grid_absent', message: 'This photo has no focus grid.' },
    };
    const get = vi.fn().mockRejectedValue(new ApiError(404, '/focus', body));
    const state = new FocusOverlayState(get);
    await state.toggle('p1');
    expect([state.shown, state.status, state.map]).toEqual([false, 'absent', null]);
    expect(state.error).toContain('no focus grid');
  });

  it('starts again for the next photo', async () => {
    const state = new FocusOverlayState(vi.fn().mockResolvedValue(MAP));
    await state.toggle('p1');
    state.reset();
    expect([state.shown, state.status, state.map, state.error]).toEqual([
      false,
      'idle',
      null,
      null,
    ]);
  });
});
