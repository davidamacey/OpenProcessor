import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { videoView } from '$lib/test/fixtures/processingVideo';
import DetectorPicker from './DetectorPicker.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function props(over: Record<string, unknown> = {}) {
  const v = videoView('custom_detector_classes');
  return {
    detectors: v.detectors,
    detector: v.detector,
    classes: v.classes,
    onpick: vi.fn(),
    onclass: vi.fn(),
    ...over,
  };
}

describe('DetectorPicker', () => {
  it('lists the served detectors by their served labels and marks the default', () => {
    const el = mountUi(DetectorPicker, props());
    const options = [...el.querySelectorAll('option')].map((o) => o.textContent?.trim());
    expect(options).toEqual(['Default detector (default)', 'Yolo11n']);
    expect(el.querySelector('select')!.value).toBe('yolo11n');
  });

  it('shows the served default when the choice names no detector', () => {
    const v = videoView('full');
    const el = mountUi(
      DetectorPicker,
      props({ detector: null, classes: [], detectors: v.detectors }),
    );
    expect(el.querySelector('select')!.value).toBe('default_detector');
    expect(q(el, 'detector-classes')!.textContent).toContain('widget');
  });

  it('draws one chip per served class of the picked detector, the kept ones pressed', () => {
    const el = mountUi(DetectorPicker, props());
    const chips = [...q(el, 'detector-classes')!.querySelectorAll('button')];
    expect(chips.map((c) => c.textContent?.trim())).toEqual([
      'person',
      'chair',
      'bottle',
      'cup',
    ]);
    expect(chips.map((c) => c.getAttribute('aria-pressed'))).toEqual([
      'false',
      'true',
      'false',
      'false',
    ]);
  });

  it('asks for a preview on a pick and on a chip, and decides nothing', () => {
    const p = props();
    const el = mountUi(DetectorPicker, p);
    const select = el.querySelector('select')!;
    select.value = 'default_detector';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    expect(p.onpick).toHaveBeenCalledWith('default_detector');
    const chips = q(el, 'detector-classes')!.querySelectorAll('button');
    chips[2]!.click();
    expect(p.onclass).toHaveBeenCalledWith('bottle', true);
    chips[1]!.click();
    expect(p.onclass).toHaveBeenCalledWith('chair', false);
    flushSync();
  });

  it('disables the controls while a save runs', () => {
    const el = mountUi(DetectorPicker, props({ disabled: true }));
    expect(el.querySelector('select')!.disabled).toBe(true);
    expect(q(el, 'detector-classes')!.querySelector('button')!.disabled).toBe(true);
  });

  it('says so when more detectors are allowed than the served list holds', () => {
    const el = mountUi(DetectorPicker, props({ moreNotListed: true }));
    expect(q(el, 'more-detectors-note')).not.toBeNull();
    const whole = mountUi(DetectorPicker, props());
    expect(q(whole, 'more-detectors-note')).toBeNull();
  });
});
