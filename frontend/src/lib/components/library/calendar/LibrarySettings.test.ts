import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { LibrarySettings } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import LibrarySettingsPage from './LibrarySettings.svelte';

const getLibrarySettings = vi.fn();
vi.mock('$lib/api_librarySettings', () => ({
  getLibrarySettings: (...a: unknown[]) => getLibrarySettings(...a),
  patchLibrarySettings: vi.fn(),
}));
vi.mock('$lib/api_libraryThings', () => ({
  getThingsStatus: vi.fn().mockRejectedValue(new Error('off')),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('./RankingSection.svelte', () => ({ default: () => {} }));
vi.mock('./HomePlacePicker.svelte', () => ({ default: () => {} }));
vi.mock('$components/library/encoder/LibraryEncoderRow.svelte', () => ({
  default: () => {},
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const settings: LibrarySettings = {
  language: 'en',
  language_options: ['en'],
  home_place: null,
  home_place_suggestion: null,
  holiday_country: null,
  holiday_subdivision: null,
  memories_enabled: true,
  vlm_titles: 'off',
  calendar_store_descriptions: false,
  hide_low_quality: false,
  body_link: false,
  time_zone: null,
  time_zone_options: ['Europe/Lisbon'],
  revision: 1,
};
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLInputElement>(`[data-testid="${id}"]`)!;

beforeEach(() => getLibrarySettings.mockResolvedValue(settings));

describe('LibrarySettings fields', () => {
  it('the time zone shows the format with an example, the holiday fields say they are codes', async () => {
    const el = mountUiSettings();
    await settle();
    expect(q(el, 'setting-time-zone').placeholder).toBe('Europe/Lisbon');
    expect(el.textContent!.replace(/\s+/g, ' ')).toContain('for example Europe/Lisbon');
    expect(q(el, 'setting-holiday-country').placeholder).toBe('PT');
    expect(el.textContent).toContain('Holiday country code');
    expect(el.textContent).toContain('Holiday region code');
  });

  it('the loading state shows each section with its fields, not three bars', () => {
    getLibrarySettings.mockReturnValueOnce(new Promise(() => {}));
    const el = mountUiSettings();
    expect(el.querySelectorAll('[data-testid="settings-loading-section"]')).toHaveLength(
      4,
    );
  });

  it('Save holiday settings says why it waits', async () => {
    const el = mountUiSettings();
    await settle();
    const save = q(el, 'save-holidays');
    expect(save.getAttribute('aria-disabled')).toBe('true');
    expect(save.title).toBe('Change the country or the region first.');
  });

  it('the intro names checkboxes and choices, not switches', async () => {
    const el = mountUiSettings();
    await settle();
    const intro = el.querySelector('header p')!.textContent!;
    expect(intro).toContain('Checkboxes and choices save as soon as you change them');
    expect(intro).not.toContain('switch');
  });

  it('the Calendars section points to the Calendars page', async () => {
    const el = mountUiSettings();
    await settle();
    const link = el.querySelector<HTMLAnchorElement>(
      '[data-testid="settings-calendars-link"]',
    )!;
    expect(link.textContent!.trim()).toBe('Calendars page');
    expect(link.getAttribute('href')).toMatch(/\/library\/calendars$/);
  });
});

function mountUiSettings() {
  return mountUi(LibrarySettingsPage);
}
