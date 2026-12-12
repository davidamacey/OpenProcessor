import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import IntervalPicker from './IntervalPicker.svelte';

describe('IntervalPicker', () => {
  it('offers exactly the served intervals and checks the served one', () => {
    const el = mountUi(IntervalPicker, {
      intervals: [1, 2, 5, 10],
      value: 2,
      onpick: vi.fn(),
    });
    const radios = [...el.querySelectorAll<HTMLElement>('[role="radio"]')];
    expect(radios.map((r) => r.textContent?.trim())).toEqual([
      '1 s',
      '2 s',
      '5 s',
      '10 s',
    ]);
    expect(radios.map((r) => r.getAttribute('aria-checked'))).toEqual([
      'false',
      'true',
      'false',
      'false',
    ]);
  });

  it('asks for a preview of the pressed interval in seconds', () => {
    const onpick = vi.fn();
    const el = mountUi(IntervalPicker, { intervals: [1, 2, 5, 10], value: 2, onpick });
    el.querySelector<HTMLElement>('[data-value="5"]')!.click();
    expect(onpick).toHaveBeenCalledWith(5);
  });

  it('is disabled while a save runs', () => {
    const el = mountUi(IntervalPicker, {
      intervals: [1, 2],
      value: 1,
      disabled: true,
      onpick: vi.fn(),
    });
    expect(el.querySelector<HTMLButtonElement>('[role="radio"]')!.disabled).toBe(true);
  });
});
