import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrintSlot } from '$contracts/ts/libraryWire';
import SlotCropEditor from './SlotCropEditor.svelte';

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);

// A 3:2 photo in a square box: the crop is the middle two thirds of the width.
const slot = (over: Partial<PrintSlot> = {}): PrintSlot => ({
  slot_id: 's1',
  box_mm: [0, 0, 100, 100],
  image_id: 'i1',
  thumb_url: '/t/i1',
  crop: [0.1, 0, 0.1 + 2 / 3, 1],
  fit: 'fill',
  ppi: 250,
  ppi_level: 'soft',
  ppi_words: 'Soft.',
  locked: false,
  stale: false,
  redact: [],
  redact_pending: false,
  ...over,
});
function open(props: Record<string, unknown> = {}) {
  const save = vi.fn().mockResolvedValue(null);
  const onclose = vi.fn();
  mountUi(SlotCropEditor, { slot: slot(), save, onclose, ...props });
  return { save, onclose };
}
const key = (k: string) => {
  q('crop-frame')!.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
  flushSync();
};
const rect = () => {
  const style = q('crop-rect')!.style;
  return [style.left, style.top, style.width, style.height];
};

afterEach(() => vi.restoreAllMocks());

describe('SlotCropEditor', () => {
  it('shows the whole photo with the served crop marked on it', () => {
    open();
    expect(q('crop-photo')!.getAttribute('src')).toContain('/t/i1');
    expect(rect()).toEqual(['10%', '0%', '66.6667%', '100%']);
  });

  it('moves the crop with the arrow keys and zooms with plus and minus, with no key bound outside the dialog', () => {
    const spy = vi.spyOn(window, 'addEventListener');
    open();
    key('ArrowRight');
    expect(rect()[0]).toBe('12%');
    key('ArrowLeft');
    key('ArrowLeft');
    expect(rect()[0]).toBe('8%');
    key('+');
    expect(parseFloat(rect()[2]!)).toBeCloseTo(66.6667 / 1.1, 3);
    key('-');
    expect(parseFloat(rect()[2]!)).toBeCloseTo(66.6667, 3);
    expect(spy.mock.calls.filter(([type]) => type === 'keydown')).toEqual([]);
  });

  it('moves the crop with a drag and does not scroll the page while a finger drags it', () => {
    open();
    const frame = q('crop-frame')!;
    expect(frame.className).toContain('touch-none');
    vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 300,
      height: 200,
      right: 300,
      bottom: 200,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    const fire = (type: string, x: number, y: number) =>
      frame.dispatchEvent(
        new MouseEvent(type, { clientX: x, clientY: y, bubbles: true }),
      );
    fire('pointerdown', 100, 100);
    fire('pointermove', 130, 100);
    fire('pointerup', 130, 100);
    flushSync();
    expect(rect()[0]).toBe('20%');
  });

  it('keeps the crop inside the photo', () => {
    open();
    for (let i = 0; i < 30; i += 1) key('ArrowRight');
    expect(parseFloat(rect()[0]!) + parseFloat(rect()[2]!)).toBeLessThanOrEqual(100.0001);
  });

  it('saves the crop as a rounded rectangle and closes when the server takes it', async () => {
    const { save, onclose } = open();
    const button = q<HTMLButtonElement>('crop-save')!;
    expect(button.getAttribute('aria-disabled')).toBe('true');
    key('ArrowRight');
    button.click();
    await settle();
    expect(save).toHaveBeenCalledExactlyOnceWith([0.12, 0, 0.78667, 1]);
    expect(onclose).toHaveBeenCalled();
  });

  it("shows the server's sentence when it refuses the crop, and stays open", async () => {
    const { onclose } = open({
      save: vi.fn().mockResolvedValue('That crop would cut a face.'),
    });
    key('ArrowRight');
    q<HTMLButtonElement>('crop-save')!.click();
    await settle();
    expect(q('crop-error')!.textContent).toContain('That crop would cut a face.');
    expect(onclose).not.toHaveBeenCalled();
  });

  it('zooms with its buttons too, so no change needs a key or a drag', () => {
    open();
    q<HTMLButtonElement>('crop-zoom-in')!.click();
    flushSync();
    expect(parseFloat(rect()[2]!)).toBeLessThan(66);
    q<HTMLButtonElement>('crop-zoom-out')!.click();
    flushSync();
    expect(parseFloat(rect()[2]!)).toBeCloseTo(66.6667, 3);
  });
});
