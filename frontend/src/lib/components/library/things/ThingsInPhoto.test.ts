/**
 * "Things in this photo": the served matches with their labels and no score, "Not this" taking a
 * match away before the write answers and putting it back when the write fails, and the failed
 * read in the served sentence.
 */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getPhotoThings: vi.fn(),
  removeThingFromPhoto: vi.fn(),
}));
vi.mock('$lib/api_libraryThings', () => api);

import ThingsInPhoto from '$components/library/things/ThingsInPhoto.svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

const photo = { image_id: 'p1', media_kind: 'photo' };
const clip = { image_id: 'v1', media_kind: 'video' };
const match = (id: string, label: string, score: number) => ({
  meaning_id: id,
  name: id,
  label,
  kind: 'theme',
  score,
});
const BEACH = match('m-beach', 'Beach', 0.31);
const DOGS = match('m-dogs', 'Dogs', 0.27);

const labels = (el: HTMLElement) =>
  [...el.querySelectorAll('[data-testid=thing-match] a')].map((a) =>
    a.textContent?.trim(),
  );

const heading = (el: HTMLElement) => el.querySelector('h2')?.textContent?.trim();

async function mounted(): Promise<HTMLElement> {
  const el = mountUi(ThingsInPhoto, { photo });
  await vi.waitFor(() =>
    expect(el.querySelector('[data-testid=things-list]')).not.toBeNull(),
  );
  return el;
}

beforeEach(() => {
  api.getPhotoThings.mockReset();
  api.removeThingFromPhoto.mockReset();
  api.getPhotoThings.mockResolvedValue({ meanings: [BEACH, DOGS] });
  toastStore.toasts.length = 0;
});

describe('ThingsInPhoto heading', () => {
  beforeEach(() => {
    api.getPhotoThings.mockReset().mockResolvedValue({ meanings: [BEACH] });
  });

  it('names a photo a photo', () => {
    expect(heading(mountUi(ThingsInPhoto, { photo }))).toBe('Things in this photo');
  });

  it('names a video a video', () => {
    expect(heading(mountUi(ThingsInPhoto, { photo: clip }))).toBe('Things in this video');
  });
});

describe('ThingsInPhoto', () => {
  it('lists the served labels under its heading and shows no score', async () => {
    const el = await mounted();
    expect(el.querySelector('h2')?.textContent?.trim()).toBe('Things in this photo');
    expect(labels(el)).toEqual(['Beach', 'Dogs']);
    const href =
      el.querySelector('[data-testid=thing-match] a')?.getAttribute('href') ?? '';
    expect(href).toMatch(/\/things\/m-beach$/);
    expect(el.textContent).not.toMatch(/0\.31|31|%/);
    expect(api.getPhotoThings).toHaveBeenCalledWith('p1', expect.anything());
  });

  it('says nothing was recognized when the photo has no match', async () => {
    api.getPhotoThings.mockResolvedValue({ meanings: [] });
    const el = mountUi(ThingsInPhoto, { photo });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=things-none]')?.textContent).toBe(
        'Nothing recognized',
      ),
    );
  });

  it('takes a match away before the write answers, then reads the list again', async () => {
    let answer: (v: unknown) => void = () => {};
    api.removeThingFromPhoto.mockReturnValue(new Promise((r) => (answer = r)));
    const el = await mounted();
    el.querySelector<HTMLButtonElement>('button[aria-label="Not this: Beach"]')!.click();
    flushSync();
    expect(labels(el)).toEqual(['Dogs']);
    expect(api.removeThingFromPhoto).toHaveBeenCalledWith('m-beach', 'p1');
    api.getPhotoThings.mockResolvedValue({ meanings: [DOGS] });
    answer({ dry_run: false, n_photos: 1, changes: {}, op_id: 'op-1', job_id: null });
    await vi.waitFor(() => expect(api.getPhotoThings).toHaveBeenCalledTimes(2));
    const toast = toastStore.toasts[0];
    expect(toast.text).toBe('1 photo removed from Beach');
    expect(toast.action?.label).toBe('Undo');
  });

  it('puts the match back and shows the served reason when the write fails', async () => {
    api.removeThingFromPhoto.mockRejectedValue(new Error('It could not be removed.'));
    const el = await mounted();
    el.querySelector<HTMLButtonElement>('button[aria-label="Not this: Dogs"]')!.click();
    await vi.waitFor(() => expect(toastStore.toasts.length).toBe(1));
    expect(labels(el)).toEqual(['Beach', 'Dogs']);
    expect(toastStore.toasts[0].kind).toBe('error');
  });

  it('shows the served sentence of a failed read', async () => {
    api.getPhotoThings.mockRejectedValue(
      new Error('What this photo shows could not be read.'),
    );
    const el = mountUi(ThingsInPhoto, { photo });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid=things-failed]')?.textContent?.trim()).toBe(
        'What this photo shows could not be read.',
      ),
    );
  });
});
