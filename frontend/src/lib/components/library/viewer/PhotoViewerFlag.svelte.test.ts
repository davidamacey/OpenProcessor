/**
 * A flag that changes on the open photo (Favourite) hands the viewer a new detail of the same
 * photo. The picture is the same bytes at the same address, so it must stay shown (a browser
 * fires no second load for an unchanged src) and the layers the person opened over it stay.
 */
import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PhotoDetail } from '$contracts/ts/libraryWire';
import type { PhotoViewerState } from '$lib/library/photoViewerState.svelte';
import { mountUi } from '$lib/test/mountUi';
import { librarySettings } from '$lib/test/fixtures/libraryWire';

const settings = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock('$lib/api_librarySettings', () => ({ getLibrarySettings: settings.get }));

const dwell = vi.hoisted(() => ({ left: vi.fn(), noted: vi.fn() }));
vi.mock('$lib/library/viewBeacon', () => ({
  viewBeacon: {
    noteAfterDwell: (id: string) => {
      dwell.noted(id);
      return dwell.left;
    },
  },
}));

// The text layer reads its own route; its lines are what the person selects.
const text = vi.hoisted(() => ({ read: vi.fn() }));
vi.mock('$lib/api_libraryViewer', () => ({ getPhotoTextLines: text.read }));
// The clip plays the address its served plan gives.
const motion = vi.hoisted(() => ({
  get: vi.fn(async () => ({
    mode: 'direct',
    state: 'ready',
    media: 'video',
    url: '/p/m',
    mime: 'video/quicktime',
    ready_s: null,
    duration_s: 2,
    retry_after_s: null,
    can_retry: false,
    note: '',
    image_id: 'p1',
    probe_types: [],
  })),
}));
vi.mock('$lib/api_libraryVideo', () => ({
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getMotionPlayback: motion.get,
  analyseVideos: vi.fn(),
  previewAnalyseVideos: vi.fn(),
  postMotionPlayback: vi.fn(),
}));
import PhotoViewer from '$components/library/viewer/PhotoViewer.svelte';

const detail = (favourite: boolean, over: Partial<PhotoDetail> = {}) =>
  ({
    image_id: 'p1',
    file_name: 'IMG_1.JPG',
    title: null,
    width: 4000,
    height: 2000,
    preview_url: '/p/preview?c=abc',
    file_url: '/p/file',
    files: [],
    faces: [],
    annotations: { favourite },
    excluded_by: [],
    plate_text: { state: 'off', count: 0, to_check: 0 },
    has_text_lines: true,
    panorama: null,
    motion: null,
    ...over,
  }) as unknown as PhotoDetail;

function open(first: PhotoDetail) {
  const viewer = $state({
    detail: first,
    preloadUrls: [] as string[],
    status: 'ready',
    error: null,
    contextFailed: false,
    strip: [],
    activeId: first.image_id,
    reach: 3,
    position: null,
    total: null,
    totalCapped: false,
    previousId: null,
    nextId: null,
    setReach: vi.fn(),
    refresh: vi.fn(),
  });
  mountUi(PhotoViewer, {
    viewer: viewer as unknown as PhotoViewerState,
    onclose: vi.fn(),
    onstep: vi.fn(),
    onact: vi.fn(),
    busy: null,
    onretry: vi.fn(),
  });
  return viewer;
}
const image = () =>
  document.querySelector<HTMLImageElement>('[data-testid=viewer-image]')!;
const click = (testid: string) =>
  document.querySelector<HTMLElement>(`[data-testid=${testid}]`)!.click();

beforeEach(() => {
  text.read.mockReset().mockResolvedValue({
    lines: [{ seq: 1, text: 'OPEN', box: [0.1, 0.1, 0.5, 0.2] }],
  });
  dwell.left.mockReset();
  dwell.noted.mockReset();
  settings.get.mockReset().mockResolvedValue(librarySettings());
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: query.includes('min-width'),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe('the open photo after a flag changes', () => {
  it('keeps the loaded picture shown', () => {
    const viewer = open(detail(false));
    image().dispatchEvent(new Event('load'));
    flushSync();
    expect(image().classList.contains('opacity-100')).toBe(true);

    viewer.detail = detail(true);
    flushSync();

    expect(image().getAttribute('src')).toBe('/p/preview?c=abc');
    expect(image().classList.contains('opacity-100')).toBe(true);
  });

  it('keeps the text layer the person opened', async () => {
    const viewer = open(detail(false));
    click('viewer-text');
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=text-layer]')).not.toBeNull(),
    );

    viewer.detail = detail(true);
    flushSync();

    expect(document.querySelector('[data-testid=text-layer]')).not.toBeNull();
    expect(document.querySelectorAll('[data-testid=text-line]')).toHaveLength(1);
    expect(text.read).toHaveBeenCalledTimes(1);
  });

  it('keeps the zoom and counts one view, not one per flag', () => {
    const viewer = open(detail(false));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '+' }));
    flushSync();
    const zoom = document.querySelector('[data-testid=viewer-zoom]')!.textContent;
    expect(zoom).toBe('150%');

    viewer.detail = detail(true);
    flushSync();

    expect(document.querySelector('[data-testid=viewer-zoom]')!.textContent).toBe(zoom);
    expect(dwell.noted).toHaveBeenCalledTimes(1);
    expect(dwell.left).not.toHaveBeenCalled();
  });

  it('keeps a Live Photo clip playing', async () => {
    const live = {
      files: [
        {
          role: 'motion',
          display_name: 'm.mov',
          size_bytes: 1,
          format: 'MOV',
          path: '/p/m',
        },
      ],
    };
    const viewer = open(detail(false, live as Partial<PhotoDetail>));
    document
      .querySelector('[data-testid=motion-player]')!
      .dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
    flushSync();
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=motion-video]')).not.toBeNull(),
    );

    viewer.detail = detail(true, live as Partial<PhotoDetail>);
    flushSync();

    expect(document.querySelector('[data-testid=motion-video]')).not.toBeNull();
  });

  it('starts again for another photo', () => {
    const viewer = open(detail(false));
    image().dispatchEvent(new Event('load'));
    click('viewer-text');
    flushSync();
    expect(document.querySelector('[data-testid=text-loading]')).not.toBeNull();

    viewer.detail = detail(false, { image_id: 'p2', preview_url: '/p/other?c=def' });
    flushSync();

    expect(image().classList.contains('opacity-100')).toBe(false);
    expect(document.querySelector('[data-testid=text-loading]')).toBeNull();
    expect(dwell.noted).toHaveBeenCalledTimes(2);
  });
});
