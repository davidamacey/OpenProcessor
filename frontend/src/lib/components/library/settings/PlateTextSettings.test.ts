/**
 * The Privacy section of the library settings: the privacy table, why plates cannot be turned on
 * while the detector is not installed (the mode is then not offered to turn on), a confirm before
 * turning plates off (the stored readings are removed), the settings read again after a save, and
 * the note that PP-OCR reads alone.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({ getPrivacy: vi.fn(), putPrivacy: vi.fn() }));
vi.mock('$lib/api_privacy', () => api);
const words = vi.hoisted(() => ({ getPlateTextWords: vi.fn() }));
vi.mock('$lib/api_plateText', () => words);

import PlateTextSettings from '$components/library/settings/PlateTextSettings.svelte';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { mountUi } from '$lib/test/mountUi';
import { librarySettings } from '$lib/test/fixtures/libraryWire';
import type { PrivacySettings } from '$contracts/ts/libraryWire';

const PRIVACY: PrivacySettings = {
  plate_mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: null,
  faces: { in_app: 'show', shares: 'show', exports: 'show' },
  plates: { in_app: 'show', shares: 'show', exports: 'show' },
  faces_enabled: true,
  outbound_covers: false,
  revision: 4,
  purge_job_id: null,
};
const text = (el: Element) => (el.textContent ?? '').replace(/\s+/g, ' ').trim();

async function open(over = {}, privacy: Partial<PrivacySettings> = {}) {
  api.getPrivacy.mockResolvedValue({ ...PRIVACY, ...privacy });
  const onchanged = vi.fn().mockResolvedValue(undefined);
  const el = mountUi(PlateTextSettings, { settings: librarySettings(over), onchanged });
  await vi.waitFor(() =>
    expect(el.querySelector('[data-testid=privacy-table]')).not.toBeNull(),
  );
  return { el, onchanged };
}

beforeEach(async () => {
  vi.resetAllMocks();
  plateTextWords.reset();
  words.getPlateTextWords.mockResolvedValue(WORDS_FIXTURE);
  await plateTextWords.ensure();
});

describe('PlateTextSettings', () => {
  it('is the Privacy section and holds the privacy table', async () => {
    const { el } = await open({ plate_text_mode: 'raw' });
    expect(el.querySelector('h2')?.textContent?.trim()).toBe('Privacy');
    expect(el.querySelector('[data-testid=privacy-plates-in_app]')).not.toBeNull();
  });

  it('says why plates cannot be turned on, and does not offer the mode', async () => {
    const { el } = await open(
      {
        plate_text_mode: 'off',
        plate_text_available: false,
        plate_text_unavailable_reason: 'model_not_built',
      },
      { plate_mode: 'off', effective_mode: 'off' },
    );
    const word = WORDS_FIXTURE.unavailable.model_not_built!;
    expect(text(el.querySelector('[data-testid=plate-unavailable]')!)).toBe(
      `${word.label}. ${word.help}`,
    );
    const raw = [...el.querySelectorAll<HTMLButtonElement>('[role=radio]')].find(
      (r) => text(r) === 'Keep the text',
    )!;
    expect(raw.disabled).toBe(true);
  });

  it('ends a reason with no help line with one full stop', async () => {
    const { el } = await open(
      {
        plate_text_mode: 'off',
        plate_text_available: false,
        plate_text_unavailable_reason: 'ceiling_off',
      },
      { plate_mode: 'off', effective_mode: 'off' },
    );
    const said = text(el.querySelector('[data-testid=plate-unavailable]')!);
    expect(said).toBe(`${WORDS_FIXTURE.unavailable.ceiling_off!.label}.`);
  });

  it('asks before turning plates off, because the stored readings are removed, then reads the settings again', async () => {
    api.putPrivacy.mockResolvedValue({ ...PRIVACY, plate_mode: 'off', revision: 5 });
    const { el, onchanged } = await open({ plate_text_mode: 'raw' });
    [...el.querySelectorAll<HTMLButtonElement>('[role=radio]')]
      .find((r) => text(r) === 'Do not keep text')!
      .click();
    flushSync();
    el.querySelector<HTMLButtonElement>(
      '[data-testid=save-bar] button:last-child',
    )!.click();
    flushSync();
    expect(api.putPrivacy).not.toHaveBeenCalled();
    [...document.querySelectorAll<HTMLButtonElement>('button')]
      .find((b) => text(b) === 'Turn off and remove')!
      .click();
    await vi.waitFor(() =>
      expect(api.putPrivacy).toHaveBeenCalledWith(
        expect.objectContaining({ plate_mode: 'off', expected_revision: 4 }),
      ),
    );
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledOnce());
  });

  it('says PP-OCR reads alone when the plate reader is missing', async () => {
    const { el } = await open({ plate_text_mode: 'raw', plate_text_reader: 'ocr_only' });
    expect(el.querySelector('[data-testid=plate-single-reader]')).not.toBeNull();
  });
});
