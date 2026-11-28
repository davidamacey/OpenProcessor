import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import DrawFace from '$lib/components/library/viewer/DrawFace.svelte';
import { DEFAULT_BOX } from '$lib/components/library/viewer/drawBox';
import { mountUi } from '$lib/test/mountUi';

function mount() {
  const onconfirm = vi.fn();
  const oncancel = vi.fn();
  const host = mountUi(DrawFace, { onconfirm, oncancel });
  return { host, onconfirm, oncancel };
}

const key = (host: HTMLElement, k: string, init: KeyboardEventInit = {}) => {
  host
    .querySelector('[data-testid=draw-face]')!
    .dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, ...init }));
  flushSync();
};

describe('DrawFace', () => {
  it('starts with a box the keys can move, and Enter names that box', () => {
    const { host, onconfirm } = mount();
    key(host, 'ArrowRight');
    key(host, 'ArrowDown');
    key(host, 'Enter');
    const box = onconfirm.mock.calls[0]![0] as number[];
    expect(box[0]).toBeCloseTo(DEFAULT_BOX[0] + 0.01);
    expect(box[1]).toBeCloseTo(DEFAULT_BOX[1] + 0.01);
    expect(box[2] - box[0]).toBeCloseTo(DEFAULT_BOX[2] - DEFAULT_BOX[0]);
  });

  it('resizes with Shift and the arrows', () => {
    const { host, onconfirm } = mount();
    key(host, 'ArrowRight', { shiftKey: true });
    key(host, 'Enter');
    const box = onconfirm.mock.calls[0]![0] as number[];
    expect(box[2]).toBeCloseTo(DEFAULT_BOX[2] + 0.01);
  });

  it('cancels with Escape', () => {
    const { host, oncancel } = mount();
    key(host, 'Escape');
    expect(oncancel).toHaveBeenCalledTimes(1);
  });

  it('offers the same two acts as buttons, named by what they do', () => {
    const { host, onconfirm, oncancel } = mount();
    host.querySelector<HTMLButtonElement>('[data-testid=draw-confirm]')!.click();
    host.querySelector<HTMLButtonElement>('[data-testid=draw-cancel]')!.click();
    expect(onconfirm).toHaveBeenCalledTimes(1);
    expect(oncancel).toHaveBeenCalledTimes(1);
    expect(host.querySelector('[data-testid=draw-confirm]')!.textContent).toContain(
      'Name this face',
    );
  });
});
