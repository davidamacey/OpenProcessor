/**
 * The two parts of Settings, Privacy that act on all of a library's plate text: the estimate shown
 * before reading is turned on (the server's own sentence) and "Remove all plate text" (a confirm
 * in the served words, one Idempotency-Key per click, the server's sentence on a refusal).
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getPlateEstimate: vi.fn(),
  purgePlateText: vi.fn(),
}));
const words = vi.hoisted(() => ({ getPlateTextWords: vi.fn() }));
vi.mock('$lib/api_libraryPlateAdmin', () => api);
vi.mock('$lib/api_plateText', () => words);

import { deferredJob } from '$lib/test/jobFixture';
import PlateTextRemove from '$components/library/settings/PlateTextRemove.svelte';
import PlateTurnOnEstimate from '$components/library/settings/PlateTurnOnEstimate.svelte';
import { ApiError } from '$lib/api_errors';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { mountUi } from '$lib/test/mountUi';

const LABEL = WORDS_FIXTURE.controls.remove_all!.label;
const dialogButton = (label: string) =>
  [...document.querySelectorAll<HTMLButtonElement>('[role=dialog] button')].find(
    (b) => b.textContent?.trim() === label,
  )!;

beforeEach(async () => {
  vi.resetAllMocks();
  plateTextWords.reset();
  words.getPlateTextWords.mockResolvedValue(WORDS_FIXTURE);
  await plateTextWords.ensure();
});

describe('the turn-on estimate', () => {
  it('shows the served sentence', async () => {
    api.getPlateEstimate.mockResolvedValue({
      photos: 1204,
      sentence: '1,204 photos hold a vehicle.',
    });
    const el = mountUi(PlateTurnOnEstimate, {});
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=plate-estimate]')?.textContent).toBe(
        '1,204 photos hold a vehicle.',
      ),
    );
  });

  it('shows nothing when the count cannot be read: it is a hint, not a gate', async () => {
    api.getPlateEstimate.mockRejectedValue(new ApiError(500, '/x', { detail: 'down' }));
    const el = mountUi(PlateTurnOnEstimate, {});
    await vi.waitFor(() => expect(api.getPlateEstimate).toHaveBeenCalled());
    expect(el.querySelector('[data-testid=plate-estimate]')).toBeNull();
  });
});

const jobs = vi.hoisted(() => ({ getJob: vi.fn() }));
vi.mock('$lib/api_jobs', () => ({ getJob: jobs.getJob }));

describe('Remove all plate text', () => {
  it('asks first in the served words and removes nothing until it is confirmed', () => {
    const el = mountUi(PlateTextRemove, { onchanged: vi.fn() });
    const open = el.querySelector<HTMLButtonElement>('[data-testid=plate-remove-open]')!;
    expect(open.textContent?.trim()).toBe(LABEL);
    open.click();
    flushSync();
    expect(document.querySelector('[role=dialog]')?.textContent).toContain(
      WORDS_FIXTURE.controls.remove_all!.help,
    );
    expect(api.purgePlateText).not.toHaveBeenCalled();
  });

  it('starts the removal with an Idempotency-Key once confirmed', async () => {
    api.purgePlateText.mockResolvedValue({ job_id: 'j1' });
    const el = mountUi(PlateTextRemove, { onchanged: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid=plate-remove-open]')!.click();
    flushSync();
    dialogButton(LABEL).click();
    await vi.waitFor(() => expect(api.purgePlateText).toHaveBeenCalledOnce());
    expect(String(api.purgePlateText.mock.calls[0]![0]).length).toBeGreaterThanOrEqual(8);
  });

  it('follows the removal and reads the settings again only once it ends', async () => {
    const job = deferredJob();
    jobs.getJob.mockReturnValue(job.read);
    api.purgePlateText.mockResolvedValue({ job_id: 'j1' });
    const onchanged = vi.fn();
    const el = mountUi(PlateTextRemove, { onchanged });
    el.querySelector<HTMLButtonElement>('[data-testid=plate-remove-open]')!.click();
    flushSync();
    dialogButton(LABEL).click();
    await vi.waitFor(() => expect(jobs.getJob).toHaveBeenCalled());
    flushSync();
    expect(el.querySelector('[data-testid=followed-job]')).not.toBeNull();
    expect(onchanged).not.toHaveBeenCalled();
    job.end('failed', 'The text store is read only.');
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledOnce());
    expect(
      el.querySelector('[data-testid=followed-job] [role=alert]')?.textContent,
    ).toContain('The text store is read only.');
  });

  it('shows the server sentence when reading is still on and keeps the dialog open', async () => {
    api.purgePlateText.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: {
          error: 'plate_text_still_on',
          message: 'Turn plate text off first.',
        },
      }),
    );
    const el = mountUi(PlateTextRemove, { onchanged: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid=plate-remove-open]')!.click();
    flushSync();
    dialogButton(LABEL).click();
    await vi.waitFor(() =>
      expect(
        document.querySelector('[data-testid=plate-remove-error]')?.textContent?.trim(),
      ).toBe('Turn plate text off first.'),
    );
    expect(document.querySelector('[role=dialog]')).not.toBeNull();
  });
});
