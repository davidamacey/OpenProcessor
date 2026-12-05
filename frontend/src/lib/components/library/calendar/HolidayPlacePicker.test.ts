import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';

const getHolidayCountries = vi.fn();
const getHolidayRegions = vi.fn();
vi.mock('$lib/api_librarySettings', () => ({
  getHolidayCountries: (...a: unknown[]) => getHolidayCountries(...a),
  getHolidayRegions: (...a: unknown[]) => getHolidayRegions(...a),
}));

import HolidayPlacePicker from './HolidayPlacePicker.svelte';

stubSentinels();
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const COUNTRIES = {
  countries: [
    { code: 'DE', name: 'Germany' },
    { code: 'PT', name: 'Portugal' },
    { code: 'US', name: 'United States' },
  ],
};
const input = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLInputElement>(`[data-testid="${id}-input"]`);
const rows = (el: HTMLElement, id: string) =>
  [...el.querySelectorAll(`[data-testid="${id}-option"]`)].map((o) =>
    o.textContent!.trim(),
  );

describe('HolidayPlacePicker', () => {
  beforeEach(() => {
    getHolidayCountries.mockReset();
    getHolidayRegions.mockReset().mockResolvedValue({ country: 'PT', regions: [] });
  });
  afterEach(() => vi.useRealTimers());
  it('lists the served countries by name and reports the one picked, with no region', async () => {
    getHolidayCountries.mockResolvedValue(COUNTRIES);
    const onchange = vi.fn();
    const el = mountUi(HolidayPlacePicker, { country: null, region: null, onchange });
    await settle();
    input(el, 'setting-holiday-country')!.focus();
    flushSync();
    expect(rows(el, 'setting-holiday-country')).toEqual([
      'No holidays',
      'Germany',
      'Portugal',
      'United States',
    ]);
    el.querySelectorAll<HTMLElement>(
      '[data-testid="setting-holiday-country-option"]',
    )[2]!.click();
    expect(onchange).toHaveBeenCalledExactlyOnceWith('PT', null);
  });

  it('searches the served names, as typed', async () => {
    vi.useFakeTimers();
    getHolidayCountries.mockResolvedValue(COUNTRIES);
    const onchange = vi.fn();
    const el = mountUi(HolidayPlacePicker, { country: 'PT', region: null, onchange });
    await vi.advanceTimersByTimeAsync(10);
    const box = input(el, 'setting-holiday-country')!;
    expect(box.value).toBe('Portugal');
    box.focus();
    box.value = 'ger';
    box.dispatchEvent(new Event('input', { bubbles: true }));
    await vi.advanceTimersByTimeAsync(300);
    expect(rows(el, 'setting-holiday-country')).toEqual(['Germany']);
  });

  it('reads the regions of the chosen country and offers them by name; a change keeps the country', async () => {
    getHolidayCountries.mockResolvedValue(COUNTRIES);
    getHolidayRegions.mockResolvedValue({
      country: 'DE',
      regions: [
        { code: 'BB', name: 'Brandenburg' },
        { code: 'BY', name: 'Bayern' },
      ],
    });
    const onchange = vi.fn();
    const el = mountUi(HolidayPlacePicker, { country: 'DE', region: 'BY', onchange });
    await settle();
    expect(getHolidayRegions).toHaveBeenCalledWith('DE', expect.any(AbortSignal));
    expect(input(el, 'setting-holiday-subdivision')!.value).toBe('Bayern');
    input(el, 'setting-holiday-subdivision')!.focus();
    flushSync();
    el.querySelectorAll<HTMLElement>(
      '[data-testid="setting-holiday-subdivision-option"]',
    )[1]!.click();
    expect(onchange).toHaveBeenCalledExactlyOnceWith('DE', 'BB');
  });

  it('leaves the region box out for a country with no regions, and says so when a read fails', async () => {
    getHolidayCountries.mockRejectedValue(new Error('down'));
    getHolidayRegions.mockResolvedValue({ country: 'AL', regions: [] });
    const el = mountUi(HolidayPlacePicker, {
      country: 'AL',
      region: null,
      onchange: vi.fn(),
    });
    await settle();
    expect(input(el, 'setting-holiday-subdivision')).toBeNull();
    expect(el.querySelector('[data-testid="holiday-place-error"]')).not.toBeNull();
  });
});
