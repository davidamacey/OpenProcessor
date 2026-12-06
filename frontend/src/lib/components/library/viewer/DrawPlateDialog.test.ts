/**
 * "Add a plate": the box just drawn gets its text. The text goes to the readings store with the
 * box; a refusal (a box on no vehicle, a text the server cannot keep) shows as the server worded
 * it and the dialog stays open so the text can be fixed.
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

import DrawPlateDialog from '$components/library/viewer/DrawPlateDialog.svelte';
import { ApiError } from '$lib/api_errors';
import { WORDS_FIXTURE } from '$lib/identityText/wordsFixture';
import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
import { plateReadings } from '$lib/library/plateReadings.svelte';
import { mountUi } from '$lib/test/mountUi';

const BOX: [number, number, number, number] = [0.4, 0.5, 0.5, 0.6];
const field = () =>
  document.querySelector<HTMLInputElement>('[data-testid=draw-plate-text]')!;
const save = () =>
  document.querySelector<HTMLButtonElement>('[data-testid=draw-plate-save]')!;

async function open() {
  const onclose = vi.fn();
  const onsaved = vi.fn();
  mountUi(DrawPlateDialog, { imageId: 'p1', box: BOX, onclose, onsaved });
  flushSync();
  return { onclose, onsaved };
}

beforeEach(async () => {
  vi.resetAllMocks();
  plateReadings.reset();
  identityTextWords.reset();
  api.getIdentityTextWords.mockResolvedValue(WORDS_FIXTURE);
  api.getPhotoReadings.mockResolvedValue({ image_id: 'p1', readings: [] });
  await identityTextWords.ensure();
  await plateReadings.ensure('p1');
});

describe('DrawPlateDialog', () => {
  it('is named in the served words and cannot save an empty text', async () => {
    await open();
    expect(document.querySelector('h3')?.textContent?.trim()).toBe(
      WORDS_FIXTURE.controls.add_plate!.label,
    );
    expect(save().disabled).toBe(true);
  });

  it('sends the box and the typed text, then reports it saved and closes', async () => {
    api.drawReading.mockResolvedValue({ image_id: 'p1', readings: [] });
    const { onclose, onsaved } = await open();
    field().value = 'ZZ-99';
    field().dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    save().click();
    await vi.waitFor(() => expect(onsaved).toHaveBeenCalledOnce());
    expect(api.drawReading).toHaveBeenCalledWith('p1', { bbox_norm: BOX, text: 'ZZ-99' });
    expect(onclose).toHaveBeenCalledOnce();
  });

  it('shows the server sentence and stays open when the box lies on no vehicle', async () => {
    api.drawReading.mockRejectedValue(
      new ApiError(422, '/x', {
        detail: {
          error: 'box_outside_vehicle',
          message: 'The box is outside every vehicle.',
        },
      }),
    );
    const { onclose, onsaved } = await open();
    field().value = 'ZZ99';
    field().dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    save().click();
    await vi.waitFor(() =>
      expect(
        document.querySelector('[data-testid=draw-plate-error]')?.textContent?.trim(),
      ).toBe('The box is outside every vehicle.'),
    );
    expect(onsaved).not.toHaveBeenCalled();
    expect(onclose).not.toHaveBeenCalled();
  });
});
