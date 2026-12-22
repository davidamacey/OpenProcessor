import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import { feature, testCapabilities } from '$lib/test/fixtures/capabilities';
import MemoryPage from './MemoryPage.svelte';

const api = {
  getMemory: vi.fn(),
  getTimeline: vi.fn(),
  listMusic: vi.fn(),
  getSuggestedMusic: vi.fn(),
  patchMemory: vi.fn(),
  finishMemory: vi.fn(),
  refreshMemory: vi.fn(),
  removeMemoryPhotos: vi.fn(),
  addMemoryPhotos: vi.fn(),
  listMemoryRenders: vi.fn(),
};
vi.mock('$lib/api_libraryMemories', () => ({
  getMemory: (...a: unknown[]) => api.getMemory(...a),
  getTimeline: (...a: unknown[]) => api.getTimeline(...a),
  listMusic: (...a: unknown[]) => api.listMusic(...a),
  getSuggestedMusic: (...a: unknown[]) => api.getSuggestedMusic(...a),
  patchMemory: (...a: unknown[]) => api.patchMemory(...a),
  finishMemory: (...a: unknown[]) => api.finishMemory(...a),
  refreshMemory: (...a: unknown[]) => api.refreshMemory(...a),
  removeMemoryPhotos: (...a: unknown[]) => api.removeMemoryPhotos(...a),
  addMemoryPhotos: (...a: unknown[]) => api.addMemoryPhotos(...a),
  listMemoryRenders: (...a: unknown[]) => api.listMemoryRenders(...a),
  getCandidates: vi.fn(),
}));
const getCapabilities = vi.fn();
vi.mock('$lib/api_capabilities', () => ({
  getCapabilities: (...a: unknown[]) => getCapabilities(...a),
}));
const followJob = vi.fn();
vi.mock('$lib/jobs/followJob', () => ({
  followJob: (...a: unknown[]) => followJob(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('./MemoryPlayer.svelte', () => ({ default: () => {} }));
vi.mock('./RenderDialog.svelte', () => ({ default: () => {} }));
const openPrint = vi.fn();
vi.mock('$components/library/prints/openPrintCreate', async (orig) => ({
  ...(await orig<object>()),
  openPrintCreate: (...a: unknown[]) => openPrint(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const photo = (id: string) => ({
  image_id: id,
  alt: `Photo ${id}`,
  thumbnail_url: `/t/${id}`,
  aspect: 1.5,
  role: 'member',
  caption: null,
});
function memory(over: Record<string, unknown> = {}) {
  return {
    memory_id: 'm1',
    title: 'Lisbon',
    subtitle: null,
    state: 'saved',
    stage: 'ready',
    n_new_photos: 0,
    surfaced: null,
    note: null,
    facts: [],
    about: [],
    why: [],
    revision: 3,
    period_start: '2026-06-10',
    period_end: '2026-06-14',
    photo_count: 2,
    chapters: [
      { idx: 0, title: 'Arrival', caption: null, photos: [photo('p1'), photo('p2')] },
    ],
    reasons: [],
    meanings: [],
    ...over,
  };
}
const timeline = () => ({
  timeline: {
    version: 1,
    preset: 'landscape_1080p',
    fps: 30,
    music: null,
    title_card: null,
    end_card: null,
    items: [{ image_id: 'p1' }, { image_id: 'p2' }],
  },
  beats: [],
  preview_urls: {},
  revision: 1,
});
const byId = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

function open(over: Record<string, unknown> = {}, renders: object[] = []) {
  api.getMemory.mockResolvedValue(memory(over));
  api.getTimeline.mockResolvedValue(timeline());
  api.listMusic.mockResolvedValue({ tracks: [] });
  api.getSuggestedMusic.mockResolvedValue({ track: null });
  api.listMemoryRenders.mockResolvedValue({ renders });
  return mountUi(MemoryPage, { memoryId: 'm1' });
}

beforeEach(() => {
  for (const f of [...Object.values(api), followJob]) f.mockReset();
  toastStore.toasts = [];
  capabilitiesStore.reset();
  getCapabilities.mockReset().mockResolvedValue(testCapabilities());
});

describe('the memory page', () => {
  it('turns Make video off with the served sentence when slideshow videos are off', async () => {
    const words = 'Slideshow videos are not installed: run the installer again.';
    getCapabilities.mockResolvedValue(
      testCapabilities({
        features: [
          feature({
            name: 'slideshow_render',
            available: false,
            reason: 'tier_off',
            words,
          }),
        ],
      }),
    );
    const el = open();
    await settle();
    expect(byId(el, 'memory-render')!.disabled).toBe(true);
    expect(byId(el, 'memory-render')!.title).toBe(words);
    expect(
      el.querySelector('[data-testid="memory-render-off"]')!.textContent!.trim(),
    ).toBe(words);
  });

  it('offers a finished video the server holds, also where new ones cannot be made', async () => {
    getCapabilities.mockResolvedValue(
      testCapabilities({
        features: [
          feature({
            name: 'slideshow_render',
            available: false,
            reason: 'tier_off',
            words: 'Off',
          }),
        ],
      }),
    );
    const el = open({}, [{ status: 'failed' }, { status: 'done' }]);
    await settle();
    expect(api.listMemoryRenders.mock.calls[0]![0]).toBe('m1');
    expect(byId(el, 'memory-render')!.textContent).toContain('Watch video');
    expect(byId(el, 'memory-render')!.disabled).toBe(false);
  });

  it('offers to make a video when none is finished', async () => {
    const el = open({}, [{ status: 'stale' }]);
    await settle();
    expect(byId(el, 'memory-render')!.textContent).toContain('Make video');
  });

  it('goes back to the list by the same back link an album page has', async () => {
    const el = open();
    await settle();
    expect(byId(el, 'page-back')!.textContent).toContain('Memories');
  });

  it('offers Make a book or calendar with the memory as the source, beside Make video', async () => {
    const el = open();
    await settle();
    const act = byId(el, 'memory-print')!;
    expect(act.textContent!.trim()).toBe('Make a book or calendar');
    expect(byId(el, 'memory-render')).not.toBeNull();
    act.click();
    expect(openPrint).toHaveBeenCalledWith(
      { memory_id: 'm1', album_id: null, range: null, selection: null },
      'Lisbon',
    );
  });

  it('explains Dismiss on a saved memory and Finish now on a draft in their tooltips', async () => {
    const saved = open({ state: 'saved' });
    await settle();
    expect(byId(saved, 'memory-dismiss')!.title).toBe(
      'Take this memory out of your Saved list; you can restore it later',
    );
    const draft = open({ stage: 'draft', state: 'suggested' });
    await settle();
    expect(byId(draft, 'memory-dismiss')!.title).toBe(
      'Hide this memory from your suggestions; you can restore it later',
    );
    expect(byId(draft, 'memory-finish')!.title).toBe(
      'Stop waiting for more photos and make this memory from the photos it has now',
    );
  });

  it('words keeping a suggestion as Keep, so Save is only for the title and the slideshow', async () => {
    const el = open({ stage: 'ready', state: 'suggested' });
    await settle();
    expect(byId(el, 'memory-save')!.textContent!.trim()).toBe('Keep this memory');
  });

  it('offers Finish now on a draft, once, and shows the finished memory', async () => {
    const el = open({ stage: 'draft', state: 'suggested' });
    await settle();
    expect(el.textContent).toContain('Still collecting');
    let done: (m: unknown) => void = () => {};
    api.finishMemory.mockImplementation(() => new Promise((r) => (done = r)));
    byId(el, 'memory-finish')!.click();
    byId(el, 'memory-finish')!.click();
    await settle();
    expect(api.finishMemory).toHaveBeenCalledTimes(1);
    done(memory({ stage: 'ready', state: 'suggested' }));
    await settle();
    expect(byId(el, 'memory-finish')).toBeNull();
  });

  it('offers no Finish now on a ready memory and no Refresh without new photos', async () => {
    const el = open();
    await settle();
    expect(byId(el, 'memory-finish')).toBeNull();
    expect(byId(el, 'memory-refresh')).toBeNull();
  });

  it('refreshes a saved memory as a job: busy until the job ends, then reads it again', async () => {
    const el = open({ n_new_photos: 3 });
    await settle();
    expect(byId(el, 'memory-refresh')!.textContent).toContain(
      'Refresh with 3 new photos',
    );
    api.refreshMemory.mockResolvedValue({ id: 'job-1' });
    let end: (j: unknown) => void = () => {};
    followJob.mockImplementation(() => new Promise((r) => (end = r)));
    byId(el, 'memory-refresh')!.click();
    await settle();
    expect(byId(el, 'memory-refresh')!.disabled).toBe(true);
    byId(el, 'memory-refresh')!.click();
    expect(api.refreshMemory).toHaveBeenCalledTimes(1);
    api.getMemory.mockResolvedValue(memory({ n_new_photos: 0 }));
    end({ status: 'completed' });
    await settle();
    await settle();
    expect(api.getMemory).toHaveBeenCalledTimes(2);
    expect(byId(el, 'memory-refresh')).toBeNull();
  });

  it('shows why it is shown today, as the server worded it', async () => {
    const el = open({
      surfaced: { label: 'Shown today', value: '5 years ago this week' },
    });
    await settle();
    expect(el.querySelector('[data-testid="memory-surfaced"]')!.textContent!.trim()).toBe(
      'Shown today: 5 years ago this week',
    );
  });

  it('says why the memory was made and what it is about, as the server worded it', async () => {
    const el = open({
      why: ['Made from one trip.'],
      about: [{ kind: 'person', id: 'p1', label: 'Ana' }],
      reasons: [{ label: 'Photos from one trip', value: '92%' }],
    });
    await settle();
    expect(byId(el, 'memory-why')!.textContent).toContain('Made from one trip.');
    expect(byId(el, 'memory-about')!.textContent!.trim()).toBe('Ana');
    expect(byId(el, 'memory-reasons')!.textContent).toContain('92%');
    expect(
      [...el.querySelectorAll('h2')].filter((h) => h.textContent === 'Why this memory'),
    ).toHaveLength(1);
  });

  it('saves the note against the revision on screen', async () => {
    const el = open({ note: 'Grandma came' });
    await settle();
    const area = el.querySelector<HTMLTextAreaElement>('[data-testid="note-text"]')!;
    expect(area.value).toBe('Grandma came');
    api.patchMemory.mockResolvedValue(memory({ note: 'Grandma and Ana', revision: 4 }));
    area.value = 'Grandma and Ana';
    area.dispatchEvent(new Event('input', { bubbles: true }));
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(api.patchMemory).toHaveBeenCalledWith('m1', {
      title: null,
      subtitle: null,
      state: null,
      note: 'Grandma and Ana',
      expected_revision: 3,
    });
  });

  it('takes a photo out of the memory and Undo puts it back', async () => {
    const el = open();
    await settle();
    byId(el, 'memory-edit')!.click();
    await settle();
    api.removeMemoryPhotos.mockResolvedValue(memory());
    api.addMemoryPhotos.mockResolvedValue(memory());
    const remove = el.querySelectorAll<HTMLButtonElement>(
      '[data-testid="shot-remove"]',
    )[1]!;
    expect(remove.querySelector('svg.lucide-image-minus')).not.toBeNull();
    remove.click();
    await settle();
    await settle();
    expect(api.removeMemoryPhotos).toHaveBeenCalledWith('m1', ['p2']);
    const toast = toastStore.toasts.find((t) => t.action?.label === 'Undo')!;
    expect(toast.text).toBe('1 photo taken out of the memory');
    toast.action!.run();
    await settle();
    expect(api.addMemoryPhotos).toHaveBeenCalledWith('m1', ['p2']);
  });
});
