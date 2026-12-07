/**
 * "Plate text" in the photo info panel: the served words for agreement and tier, the one-click
 * "Use this reading" when the readers disagree, an edit that sticks, "Not a plate" after a
 * confirm, and the sentence of each state that holds no reading.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getPhotoReadings: vi.fn(),
  correctReading: vi.fn(),
  rejectReading: vi.fn(),
  drawReading: vi.fn(),
  getIdentityTextWords: vi.fn(),
}));
vi.mock('$lib/api_libraryPlates', () => api);
vi.mock('$lib/api_identityText', () => ({
  getIdentityTextWords: api.getIdentityTextWords,
}));

import PlateTextInPhoto from '$components/library/plates/PlateTextInPhoto.svelte';
import type { IdentityTextReading } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
import { WORDS_FIXTURE } from '$lib/identityText/wordsFixture';
import { plateReadings } from '$lib/library/plateReadings.svelte';
import { mountUi } from '$lib/test/mountUi';

const AGREE = { label: 'Both readers agree', help: 'Two readers read the same text.' };
const DISAGREE = {
  label: 'The readers disagree: check it',
  help: 'The two readers read different text.',
};
const SINGLE = { label: 'Read by PP-OCR alone', help: 'Install the plate reader.' };

const reading = (over: Partial<IdentityTextReading> = {}): IdentityTextReading => ({
  vehicle_item: 'v1',
  box_id: 'b1',
  bbox_norm: [0.1, 0.1, 0.2, 0.2],
  text: 'AB-123-CD',
  tier: 'confident',
  agreement: 'agree',
  texts: null,
  reader: 'line_reader',
  source: 'machine',
  ...over,
});
const answer = (...readings: IdentityTextReading[]) => ({ image_id: 'p1', readings });
const photo = (state: string) =>
  ({ image_id: 'p1', identity_text: { state, count: 1, to_check: 0 } }) as never;

const text = (el: HTMLElement, id: string) =>
  el.querySelector(`[data-testid=${id}]`)?.textContent?.trim();

async function mounted(
  readings: IdentityTextReading[],
  state = 'done',
): Promise<HTMLElement> {
  api.getPhotoReadings.mockResolvedValue(answer(...readings));
  const el = mountUi(PlateTextInPhoto, { photo: photo(state) });
  if (state === 'done') {
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=plate-readings]')).not.toBeNull(),
    );
  }
  return el;
}

beforeEach(async () => {
  vi.resetAllMocks();
  plateReadings.reset();
  identityTextWords.reset();
  api.getIdentityTextWords.mockResolvedValue({
    ...WORDS_FIXTURE,
    agreements: { agree: AGREE, disagree: DISAGREE, single: SINGLE },
  });
  await identityTextWords.ensure();
});

describe('PlateTextInPhoto', () => {
  it('shows each reading with the served tier and agreement words', async () => {
    const el = await mounted([reading()]);
    expect(el.querySelector('h2')?.textContent?.trim()).toBe('Plate text');
    expect(text(el, 'plate-text')).toBe('AB-123-CD');
    expect(text(el, 'plate-agreement')).toBe('Both readers agree');
    expect(el.textContent).toContain('Sure');
    expect(api.getPhotoReadings).toHaveBeenCalledWith('p1', expect.anything());
  });

  it('marks a person-typed reading and shows no agreement for it', async () => {
    const el = await mounted([
      reading({ source: 'person', tier: null, agreement: 'single' }),
    ]);
    expect(el.querySelector('[data-testid=plate-corrected]')?.textContent).toContain(
      'Corrected by you',
    );
    expect(el.querySelector('[data-testid=plate-agreement]')).toBeNull();
  });

  it('asks to check a reading the readers disagree on and takes the chosen text', async () => {
    const r = reading({
      agreement: 'disagree',
      reader: 'ocr',
      text: 'A8-123-CD',
      texts: { line_reader: 'AB-123-CD', ocr: 'A8-123-CD' },
    });
    api.correctReading.mockResolvedValue(
      answer(reading({ source: 'person', tier: null, agreement: 'single' })),
    );
    const el = await mounted([r]);
    expect(text(el, 'plate-agreement')).toBe('The readers disagree: check it');
    const offers = el.querySelectorAll<HTMLButtonElement>(
      '[data-testid=plate-use-reading]',
    );
    expect(offers).toHaveLength(2);
    el.querySelector<HTMLButtonElement>(
      'button[aria-label="Use this reading: AB-123-CD"]',
    )!.click();
    await vi.waitFor(() =>
      expect(api.correctReading).toHaveBeenCalledWith('p1', 'v1', 'b1', {
        text: 'AB-123-CD',
      }),
    );
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=plate-corrected]')).not.toBeNull(),
    );
  });

  it('says what the single reader is when PP-OCR reads alone', async () => {
    const el = await mounted([reading({ agreement: 'single', reader: 'ocr' })]);
    expect(el.textContent).toContain('Read by PP-OCR alone');
    expect(el.textContent).toContain('Install the plate reader.');
  });

  it('edits the text inline and shows what the server answers', async () => {
    api.correctReading.mockResolvedValue(
      answer(
        reading({ text: 'AB-124-CD', source: 'person', tier: null, agreement: 'single' }),
      ),
    );
    const el = await mounted([reading()]);
    el.querySelector<HTMLButtonElement>('[data-testid=plate-edit]')!.click();
    flushSync();
    const input = el.querySelector<HTMLInputElement>('[data-testid=plate-edit-input]')!;
    expect(input.value).toBe('AB-123-CD');
    input.value = 'AB-124-CD';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    el.querySelector<HTMLButtonElement>('[data-testid=plate-edit-save]')!.click();
    await vi.waitFor(() => expect(text(el, 'plate-text')).toBe('AB-124-CD'));
    expect(api.correctReading).toHaveBeenCalledWith('p1', 'v1', 'b1', {
      text: 'AB-124-CD',
    });
    expect(el.querySelector('[data-testid=plate-edit-input]')).toBeNull();
  });

  it('keeps the editor open and shows the server sentence when the text is refused', async () => {
    api.correctReading.mockRejectedValue(
      new ApiError(422, '/x', {
        detail: { error: 'text_charset', message: 'Use letters and digits only.' },
      }),
    );
    const el = await mounted([reading()]);
    el.querySelector<HTMLButtonElement>('[data-testid=plate-edit]')!.click();
    flushSync();
    const input = el.querySelector<HTMLInputElement>('[data-testid=plate-edit-input]')!;
    input.value = 'AB#123';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    el.querySelector<HTMLButtonElement>('[data-testid=plate-edit-save]')!.click();
    await vi.waitFor(() =>
      expect(text(el, 'plate-error')).toBe('Use letters and digits only.'),
    );
    expect(el.querySelector('[data-testid=plate-edit-input]')).not.toBeNull();
  });

  it('removes a reading after the person confirms "Not a plate"', async () => {
    api.rejectReading.mockResolvedValue(answer());
    const el = await mounted([reading()]);
    el.querySelector<HTMLButtonElement>('[data-testid=plate-not-a-plate]')!.click();
    flushSync();
    expect(api.rejectReading).not.toHaveBeenCalled();
    const confirm = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (b) => b.textContent?.trim() === 'Not a plate' && b.closest('[role=dialog]'),
    )!;
    confirm.click();
    await vi.waitFor(() =>
      expect(api.rejectReading).toHaveBeenCalledWith('p1', 'v1', 'b1'),
    );
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=plate-reading]')).toBeNull(),
    );
  });

  it('says plate reading is off in the served sentence and reads nothing', async () => {
    const el = await mounted([], 'off');
    expect(text(el, 'plate-state')).toBe(WORDS_FIXTURE.off_sentence);
    expect(api.getPhotoReadings).not.toHaveBeenCalled();
  });

  it('holds no reading while the photo is pending or has none', async () => {
    for (const state of ['pending', 'none_found'] as const) {
      const el = await mounted([], state);
      expect(el.querySelector('[data-testid=plate-readings]')).toBeNull();
      expect(text(el, 'plate-state')).toBe(
        WORDS_FIXTURE.states[state]!.label.replace('{kind}', 'photo'),
      );
      expect(el.querySelector(`[data-state=${state}]`)).not.toBeNull();
    }
    expect(api.getPhotoReadings).not.toHaveBeenCalled();
  });

  it('puts the media kind into the served state sentence', async () => {
    api.getPhotoReadings.mockResolvedValue(answer());
    for (const [kind, noun] of [
      ['video', 'video'],
      ['photo', 'photo'],
    ] as const) {
      const el = mountUi(PlateTextInPhoto, {
        photo: {
          image_id: 'p1',
          media_kind: kind,
          identity_text: { state: 'pending', count: 0, to_check: 0 },
        } as never,
      });
      await vi.waitFor(() =>
        expect(text(el, 'plate-state')).toBe(`Not read in this ${noun} yet`),
      );
    }
  });

  it('offers "Add a plate" in its served words and asks the viewer for a box', async () => {
    const el = await mounted([reading()]);
    const add = el.querySelector<HTMLButtonElement>('[data-testid=plate-add]')!;
    expect(add.textContent?.trim()).toBe(WORDS_FIXTURE.controls.add_plate!.label);
    expect(plateReadings.drawing).toBe(false);
    add.click();
    flushSync();
    expect(plateReadings.drawing).toBe(true);
  });

  it('offers "Add a plate" on a photo with no plate found, and not while reading is off', async () => {
    const none = await mounted([], 'none_found');
    expect(none.querySelector('[data-testid=plate-add]')).not.toBeNull();
    const off = await mounted([], 'off');
    expect(off.querySelector('[data-testid=plate-add]')).toBeNull();
  });

  it('shows the server sentence when the readings could not be read', async () => {
    api.getPhotoReadings.mockRejectedValue(
      new ApiError(500, '/x', { detail: 'Plates are down.' }),
    );
    const el = mountUi(PlateTextInPhoto, { photo: photo('done') });
    await vi.waitFor(() => expect(text(el, 'plate-failed')).toBe('Plates are down.'));
  });
});
