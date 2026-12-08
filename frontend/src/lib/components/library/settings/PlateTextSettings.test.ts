/**
 * The Privacy section of the library settings: the plate switch as the settings serve it, turned
 * on through the library's text policy (read first for its revision), disabled with a reason when
 * the plate detector is not installed, the server's sentence when a write is refused, and a
 * confirm before turning it off (turning it off removes the stored readings).
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getIdentityTextPolicy: vi.fn(),
  putIdentityTextPolicy: vi.fn(),
  getIdentityTextWords: vi.fn(),
}));
vi.mock('$lib/api_identityText', () => api);

import PlateTextSettings from '$components/library/settings/PlateTextSettings.svelte';
import { ApiError } from '$lib/api_errors';
import { WORDS_FIXTURE } from '$lib/identityText/wordsFixture';
import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
import { mountUi } from '$lib/test/mountUi';
import { librarySettings } from '$lib/test/fixtures/libraryWire';

const POLICY = {
  mode: 'raw',
  ceiling: 'raw',
  effective_mode: 'raw',
  modes_offered: ['off', 'raw'],
  raw_retention_days: null,
  revision: 4,
  purge_job_id: null,
};
const box = (el: HTMLElement) =>
  el.querySelector<HTMLInputElement>('[data-testid=setting-plate-text]')!;

function open(over = {}, onchanged = vi.fn().mockResolvedValue(undefined)) {
  const el = mountUi(PlateTextSettings, { settings: librarySettings(over), onchanged });
  return { el, onchanged };
}

beforeEach(async () => {
  vi.resetAllMocks();
  identityTextWords.reset();
  api.getIdentityTextWords.mockResolvedValue(WORDS_FIXTURE);
  api.getIdentityTextPolicy.mockResolvedValue(POLICY);
  await identityTextWords.ensure();
});

describe('PlateTextSettings', () => {
  it('shows the switch as the settings have it, under Privacy', () => {
    const { el } = open({ identity_text_mode: 'raw' });
    expect(el.querySelector('h2')?.textContent?.trim()).toBe('Privacy');
    expect(box(el).checked).toBe(true);
    expect(box(el).disabled).toBe(false);
  });

  it('turns plate text on against the policy revision it just read, then reads the settings', async () => {
    api.putIdentityTextPolicy.mockResolvedValue({ ...POLICY, revision: 5 });
    const { el, onchanged } = open({ identity_text_mode: 'off' });
    expect(box(el).checked).toBe(false);
    box(el).click();
    await vi.waitFor(() =>
      expect(api.putIdentityTextPolicy).toHaveBeenCalledWith({
        mode: 'raw',
        raw_retention_days: null,
        expected_revision: 4,
      }),
    );
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledOnce());
  });

  it('is disabled while the detector is not installed and says why', () => {
    const { el } = open({
      identity_text_mode: 'off',
      identity_text_available: false,
      identity_text_unavailable_reason: 'model_not_built',
    });
    expect(box(el).disabled).toBe(true);
    const word = WORDS_FIXTURE.unavailable.model_not_built!;
    expect(el.textContent).toContain(`${word.label}. ${word.help}`);
    expect(el.textContent).not.toContain('..');
  });

  it('ends a reason with no help line with one full stop', () => {
    const { el } = open({
      identity_text_mode: 'off',
      identity_text_available: false,
      identity_text_unavailable_reason: 'ceiling_off',
    });
    expect(el.textContent).toContain(`${WORDS_FIXTURE.unavailable.ceiling_off!.label}.`);
    expect(el.textContent).not.toContain('..');
  });

  it('shows the server sentence when turning it on is refused, and keeps the switch off', async () => {
    api.putIdentityTextPolicy.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: {
          error: 'identity_text_unavailable',
          message: 'The plate detector is not installed.',
        },
      }),
    );
    const { el, onchanged } = open({ identity_text_mode: 'off' });
    box(el).click();
    await vi.waitFor(() =>
      expect(
        el.querySelector('[data-testid=plate-setting-error]')?.textContent?.trim(),
      ).toBe('The plate detector is not installed.'),
    );
    expect(onchanged).not.toHaveBeenCalled();
    expect(box(el).checked).toBe(false);
  });

  it('asks before turning it off, because the stored readings are removed', async () => {
    api.putIdentityTextPolicy.mockResolvedValue({ ...POLICY, mode: 'off', revision: 5 });
    const { el, onchanged } = open({ identity_text_mode: 'raw' });
    box(el).click();
    flushSync();
    expect(api.putIdentityTextPolicy).not.toHaveBeenCalled();
    const confirm = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (b) => b.textContent?.trim() === 'Turn off and remove',
    )!;
    confirm.click();
    await vi.waitFor(() =>
      expect(api.putIdentityTextPolicy).toHaveBeenCalledWith(
        expect.objectContaining({ mode: 'off', expected_revision: 4 }),
      ),
    );
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledOnce());
  });

  it('says PP-OCR reads alone when the plate reader is missing, and shows the keep days', async () => {
    api.getIdentityTextPolicy.mockResolvedValue({ ...POLICY, raw_retention_days: 90 });
    const { el } = open({ identity_text_mode: 'raw', identity_text_reader: 'ocr_only' });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=plate-keep-days]')?.textContent).toContain(
        '90 days',
      ),
    );
    expect(el.querySelector('[data-testid=plate-single-reader]')).not.toBeNull();
  });
});
