import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  barClearance,
  clearPadding,
  reserveBarSpace,
} from '$lib/library/barClearance.svelte';

let notify: () => void = () => undefined;
beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(cb: () => void) {
        notify = cb;
      }
      observe(): void {}
      disconnect(): void {}
    },
  );
});
afterEach(() => vi.unstubAllGlobals());

function bar(position: string, height: number): HTMLElement {
  const el = document.createElement('div');
  el.style.position = position;
  el.getBoundingClientRect = () => ({ height }) as DOMRect;
  document.body.append(el);
  return el;
}

describe('barClearance', () => {
  it('pads by the measured height of a fixed bar and by nothing for one in the page', () => {
    const fixed = bar('fixed', 57.4);
    const action = reserveBarSpace(fixed);
    expect(barClearance.height).toBe(58);
    expect(clearPadding()).toBe('calc(1.5rem + 58px)');
    expect(clearPadding('0px')).toBe('calc(0px + 58px)');
    action.destroy();
    expect(barClearance.height).toBe(0);
    expect(clearPadding()).toBeUndefined();

    const inPage = bar('static', 57);
    const second = reserveBarSpace(inPage);
    expect(barClearance.height).toBe(0);
    second.destroy();
  });

  it('follows the bar when it grows', () => {
    const el = bar('fixed', 56);
    const action = reserveBarSpace(el);
    el.getBoundingClientRect = () => ({ height: 112 }) as DOMRect;
    notify();
    expect(barClearance.height).toBe(112);
    action.destroy();
  });
});
