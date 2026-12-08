import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { tileSizeStore } from '$lib/library/tileSize.svelte';
import { mountUi } from '$lib/test/mountUi';
import { uiPreferencesStore } from '$lib/uiPreferences.svelte';
import { keyboardStore } from '$stores/keyboard.svelte';
import TileSizeSlider from './TileSizeSlider.svelte';

const ok = (): Response =>
  new Response('{}', { status: 200, headers: { 'content-type': 'application/json' } });

const slider = (el: HTMLElement) =>
  el.querySelector<HTMLInputElement>('input[type="range"]')!;

function drag(el: HTMLInputElement, value: number, thenRelease = false): void {
  el.value = String(value);
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
  if (thenRelease) {
    el.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
  }
}

beforeEach(() => uiPreferencesStore.reset());
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('TileSizeSlider', () => {
  it('is a named range input that says its rung in words', () => {
    const el = mountUi(TileSizeSlider, { family: 'search' });
    const input = slider(el);
    expect(input.getAttribute('aria-label')).toBe('Tile size');
    expect([input.min, input.max, input.step]).toEqual(['0', '4', '1']);
    expect(input.value).toBe('2');
    expect(input.getAttribute('aria-valuetext')).toBe('Medium, 3 of 5');
  });

  it('has an icon at each end, drawn and hidden from a screen reader', () => {
    const el = mountUi(TileSizeSlider, { family: 'search' });
    expect(el.querySelectorAll('svg')).toHaveLength(2);
    for (const svg of el.querySelectorAll('svg')) {
      expect(svg.getAttribute('aria-hidden')).toBe('true');
    }
  });

  it('moves the grid while it is dragged and saves only when it is let go', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => ok());
    vi.stubGlobal('fetch', fetchMock);
    const el = mountUi(TileSizeSlider, { family: 'people' });
    drag(slider(el), 4);
    expect(tileSizeStore.rung('people')).toBe(4);
    expect(fetchMock).not.toHaveBeenCalled();
    drag(slider(el), 4, true);
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(slider(el).getAttribute('aria-valuetext')).toBe('Largest, 5 of 5');
  });

  it('shows the rung of its own family only', () => {
    tileSizeStore.preview('timeline', 0);
    const el = mountUi(TileSizeSlider, { family: 'duplicates' });
    expect(slider(el).value).toBe('2');
  });

  it('answers the keymap actions through the keyboard store, with no listener of its own', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => ok()),
    );
    const register = vi.spyOn(keyboardStore, 'registerAction');
    const keydown = vi.spyOn(window, 'addEventListener');
    mountUi(TileSizeSlider, { family: 'collections' });
    flushSync();
    const ids = register.mock.calls.map((c) => c[0]);
    expect(ids).toEqual(
      expect.arrayContaining(['global.tile_bigger', 'global.tile_smaller']),
    );
    expect(keydown.mock.calls.filter((c) => c[0] === 'keydown')).toHaveLength(0);
    const bigger = register.mock.calls.find((c) => c[0] === 'global.tile_bigger')![1];
    await bigger(new KeyboardEvent('keydown'));
    expect(tileSizeStore.rung('collections')).toBe(3);
  });

  it('takes its keys out again when it goes', () => {
    const offs: ReturnType<typeof vi.fn>[] = [];
    vi.spyOn(keyboardStore, 'registerAction').mockImplementation(() => {
      const off = vi.fn();
      offs.push(off);
      return off;
    });
    const target = document.createElement('div');
    document.body.appendChild(target);
    const instance = mount(TileSizeSlider, { target, props: { family: 'search' } });
    flushSync();
    unmount(instance);
    target.remove();
    expect(offs).toHaveLength(2);
    for (const off of offs) expect(off).toHaveBeenCalled();
  });
});

describe('TileSizeSlider for a guest', () => {
  it('moves the tiles for this visit and never saves what it is not allowed to keep', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => ok());
    vi.stubGlobal('fetch', fetchMock);
    const el = mountUi(TileSizeSlider, { family: 'timeline', persist: false });
    drag(slider(el), 4, true);
    expect(tileSizeStore.rung('timeline')).toBe(4);
    await new Promise((r) => setTimeout(r, 0));
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
