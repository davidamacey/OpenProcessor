import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { listenForFaceKeys } from '$lib/components/library/people/faceKeys';
import { keyboardStore } from '$stores/keyboard.svelte';
import { keymapStore } from '$stores/keymap.svelte';

const IDS = ['f1', 'f2', 'f3', 'f4', 'f5', 'f6'];
let off: () => void = () => undefined;

/** Six tiles in two rows of three, as the grid lays them out. */
function grid(): void {
  document.body.innerHTML = `<div data-testid="faces-grid">${IDS.map(
    (id) =>
      `<div data-face-id="${id}" class="t"><button id="b-${id}">${id}</button></div>`,
  ).join('')}</div>`;
  IDS.forEach((id, i) => {
    const tile = document.querySelector<HTMLElement>(`[data-face-id="${id}"]`)!;
    tile.getBoundingClientRect = () =>
      ({
        top: Math.floor(i / 3) * 100,
        left: (i % 3) * 100,
        width: 90,
        height: 90,
      }) as DOMRect;
    tile.scrollIntoView = () => undefined;
  });
}

const press = (init: KeyboardEventInit & { key: string }): KeyboardEvent => {
  const e = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  window.dispatchEvent(e);
  return e;
};
const focus = (id: string) => document.getElementById(`b-${id}`)!.focus();
const active = () => (document.activeElement as HTMLElement | null)?.id;

let selection: FaceSelection;
beforeEach(() => {
  grid();
  selection = new FaceSelection(
    () => 6,
    () => ({ source: 'faces', state: null }),
  );
  off = listenForFaceKeys(selection, () => IDS);
});
afterEach(() => {
  off();
  keymapStore.resetToFallback();
  keyboardStore.setScope('global');
  document.body.innerHTML = '';
});

describe('listenForFaceKeys', () => {
  it('Space chooses and unchooses the face that holds the focus', () => {
    focus('f2');
    press({ key: ' ' });
    expect(selection.has('f2')).toBe(true);
    press({ key: ' ' });
    expect(selection.has('f2')).toBe(false);
  });

  it('Shift+Arrow extends the choice and moves the focus; Shift+Down goes a row down', () => {
    focus('f1');
    press({ key: 'ArrowRight', shiftKey: true });
    press({ key: 'ArrowRight', shiftKey: true });
    expect(active()).toBe('b-f3');
    expect(IDS.filter((i) => selection.has(i))).toEqual(['f1', 'f2', 'f3']);
    press({ key: 'ArrowDown', shiftKey: true });
    expect(active()).toBe('b-f6');
    expect(IDS.filter((i) => selection.has(i))).toEqual([
      'f1',
      'f2',
      'f3',
      'f4',
      'f5',
      'f6',
    ]);
  });

  it('plain arrows only move the focus', () => {
    focus('f2');
    press({ key: 'ArrowLeft' });
    expect(active()).toBe('b-f1');
    expect(selection.empty).toBe(true);
  });

  it('leaves the key to the page when the focus is not on a face', () => {
    document.body.insertAdjacentHTML('beforeend', '<button id="other">x</button>');
    document.getElementById('other')!.focus();
    const e = press({ key: 'ArrowRight' });
    expect(e.defaultPrevented).toBe(false);
    const space = press({ key: ' ' });
    expect(space.defaultPrevented).toBe(false);
    expect(selection.empty).toBe(true);
  });

  it('Ctrl+A chooses the faces loaded, Escape clears the choice and is left alone when empty', () => {
    focus('f1');
    press({ key: 'a', ctrlKey: true });
    expect(selection.count).toBe(6);
    expect(press({ key: 'Escape' }).defaultPrevented).toBe(true);
    expect(selection.empty).toBe(true);
    expect(press({ key: 'Escape' }).defaultPrevented).toBe(false);
  });

  it('adds no listener of its own to window or document', () => {
    off();
    const add = vi.spyOn(window, 'addEventListener');
    const addDoc = vi.spyOn(document, 'addEventListener');
    off = listenForFaceKeys(selection, () => IDS);
    expect(add).not.toHaveBeenCalledWith('keydown', expect.anything());
    expect(addDoc).not.toHaveBeenCalledWith('keydown', expect.anything());
  });
});
