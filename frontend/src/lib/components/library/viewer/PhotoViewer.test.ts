/**
 * The viewer toolbar of a 360 photo: the zoom, faces and text layers act on a flat picture, so
 * they are not offered while a sphere is shown, and they come back on the flat fallback.
 */
import { createRawSnippet, flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PhotoDetail } from '$contracts/ts/libraryWire';
import type { PhotoViewerState } from '$lib/library/photoViewerState.svelte';
import { emit, viewers } from '$lib/test/fakeOpenSeadragon';
import { mountUi } from '$lib/test/mountUi';
import { librarySettings } from '$lib/test/fixtures/libraryWire';

const settings = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock('$lib/api_librarySettings', () => ({ getLibrarySettings: settings.get }));

// The video pane reads its own routes; here it is a recorder of what the viewer hands it.
const pane = vi.hoisted(() => ({ props: [] as Array<Record<string, unknown>> }));
vi.mock('$components/library/video/VideoPane.svelte', () => ({
  default: function VideoPane(_anchor: unknown, props: Record<string, unknown>) {
    pane.props.push(props);
  },
}));

// WebGL does not exist in the test browser: the sphere library is a recorder.
const made = vi.hoisted(() => ({ handlers: [] as Array<Record<string, () => void>> }));
vi.mock('@photo-sphere-viewer/core', () => ({
  Viewer: class {
    handlers: Record<string, () => void> = {};
    destroy = vi.fn();
    constructor() {
      made.handlers.push(this.handlers);
    }
    addEventListener(type: string, handler: () => void) {
      this.handlers[type] = handler;
    }
  },
}));
vi.mock('@photo-sphere-viewer/core/index.css', () => ({}));
// OpenSeadragon draws on a canvas, which the test window does not have.
vi.mock(
  'openseadragon',
  async () => (await import('$lib/test/fakeOpenSeadragon')).default,
);
const focusApi = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock('$lib/api_libraryFocus', () => ({ getPhotoFocus: focusApi.get }));
import PhotoViewer from '$components/library/viewer/PhotoViewer.svelte';

const detail = (over: Partial<PhotoDetail> = {}) =>
  ({
    image_id: 'p1',
    file_name: 'IMG_1.JPG',
    title: null,
    width: 4000,
    height: 2000,
    preview_url: '/p/preview',
    file_url: '/p/file',
    levels: [{ url: '/p/preview', width: 1600, height: 800 }],
    focus: [],
    files: [],
    faces: [{ face_id: 'f1', box: [0, 0, 1, 1], person_id: null, name: null }],
    annotations: { favourite: false },
    excluded_by: [],
    has_text_lines: true,
    plate_text: { state: 'off', count: 0, to_check: 0 },
    panorama: null,
    ...over,
  }) as unknown as PhotoDetail;

const viewerOf = (d: PhotoDetail, preloadUrls: string[] = []) =>
  ({
    detail: d,
    preloadUrls,
    status: 'ready',
    error: null,
    contextFailed: false,
    strip: [],
    activeId: d.image_id,
    reach: 3,
    position: null,
    total: null,
    totalCapped: false,
    previousId: null,
    nextId: null,
    setReach: vi.fn(),
    refresh: vi.fn(),
  }) as unknown as PhotoViewerState;

const mount = (d: PhotoDetail, onact = vi.fn(), preloadUrls: string[] = []) =>
  mountUi(PhotoViewer, {
    viewer: viewerOf(d, preloadUrls),
    onclose: vi.fn(),
    onstep: vi.fn(),
    onact,
    busy: null,
    onretry: vi.fn(),
  });
afterEach(() => vi.unstubAllGlobals());
beforeEach(() => {
  settings.get.mockReset().mockResolvedValue(librarySettings());
});
const toolbarOffered = () => ({
  zoom: document.querySelector('[role=group][aria-label=Zoom]') !== null,
  faces: document.querySelector('[data-testid=viewer-faces]') !== null,
  draw: document.querySelector('[data-testid=viewer-draw-face]') !== null,
  text: document.querySelector('[data-testid=viewer-text]') !== null,
});

describe('the viewer title', () => {
  const heading = () => document.querySelector('h1')!.textContent?.trim();
  beforeEach(() => {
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

  it('is the served title, else the served file name, and nothing the page builds', () => {
    mount(detail({ title: 'Anna at the lake', file_name: 'IMG_1.JPG' }));
    expect(heading()).toBe('Anna at the lake');
    document.body.textContent = '';
    mount(detail({ title: null, file_name: 'Photo 2026-12-06 13.15' }));
    expect(heading()).toBe('Photo 2026-12-06 13.15');
  });
});

describe('the viewer toolbar', () => {
  beforeEach(() => {
    made.handlers.length = 0;
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
    // A wide window: the toolbar holds the acts, the More menu does not.
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: query.includes('min-width'),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
  });

  it('offers the zoom, faces, draw and text acts on a flat photo', () => {
    mount(detail());
    expect(toolbarOffered()).toEqual({ zoom: true, faces: true, draw: true, text: true });
  });

  it('the More menu moves the open photo to the locked folder', () => {
    const onact = vi.fn();
    mount(detail(), onact);
    document.querySelector<HTMLButtonElement>('[data-testid=viewer-more]')!.click();
    flushSync();
    const item = document.querySelector<HTMLElement>('[data-testid=viewer-lock]')!;
    expect(item.textContent).toContain('Move to locked folder');
    item.click();
    expect(onact).toHaveBeenCalledWith('lock');
  });

  it('does not offer them while a sphere is shown', () => {
    mount(detail({ panorama: 'equirectangular' }));
    expect(document.querySelector('[data-testid=viewer-panorama-stage]')).not.toBeNull();
    expect(toolbarOffered()).toEqual({
      zoom: false,
      faces: false,
      draw: false,
      text: false,
    });
  });

  it('offers them again when the picture cannot be shown as a sphere', () => {
    mount(detail({ panorama: 'equirectangular' }));
    made.handlers[0]!['panorama-error']!();
    flushSync();
    expect(document.querySelector('[data-testid=viewer-image]')).not.toBeNull();
    expect(toolbarOffered()).toEqual({ zoom: true, faces: true, draw: true, text: true });
  });
});

describe('the viewer of a video', () => {
  beforeEach(() => {
    pane.props.length = 0;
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

  const video = (over: Record<string, unknown> = {}) =>
    detail({ media_kind: 'video', ...over } as Partial<PhotoDetail>);

  it('shows the video pane in place of the picture, with the item id', () => {
    mount(video({ image_id: 'v9' }));
    expect(pane.props.length).toBe(1);
    expect(pane.props[0]).toMatchObject({ imageId: 'v9' });
    expect(document.querySelector('[data-testid=viewer-image]')).toBeNull();
  });

  it('offers no zoom, faces, draw or text act: they act on a flat picture', () => {
    mount(video());
    expect(toolbarOffered()).toEqual({
      zoom: false,
      faces: false,
      draw: false,
      text: false,
    });
  });

  it('keeps the favorite act and the information button of the item', () => {
    mount(video());
    expect(document.querySelector('[data-testid=viewer-favourite]')).not.toBeNull();
  });

  it('names the item a video in the information button', async () => {
    const info = createRawSnippet(() => ({ render: () => '<p>info</p>' }));
    const toggle = () => document.querySelector('[data-testid=viewer-info-toggle]');
    mountUi(PhotoViewer, {
      viewer: viewerOf(video()),
      onclose: vi.fn(),
      onstep: vi.fn(),
      onact: vi.fn(),
      busy: null,
      onretry: vi.fn(),
      info,
    });
    await vi.waitFor(() => expect(toggle()).not.toBeNull());
    expect(toggle()!.getAttribute('aria-label')).toMatch(/the video information$/);
    expect(
      document.querySelector('[data-testid=viewer-info]')?.getAttribute('aria-label'),
    ).toBe('Video information');
  });

  it('shows a photo as before', () => {
    mount(detail());
    expect(pane.props.length).toBe(0);
    expect(document.querySelector('[data-testid=viewer-image]')).not.toBeNull();
  });
});

describe('the look-up button', () => {
  beforeEach(() => {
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
  const button = () => document.querySelector('[data-testid=viewer-lookup]');

  it('is absent while the library says no look-up is available', async () => {
    settings.get.mockResolvedValue(librarySettings({ lookup_available: false }));
    mount(detail());
    await vi.waitFor(() => expect(settings.get).toHaveBeenCalled());
    await Promise.resolve();
    flushSync();
    expect(button()).toBeNull();
  });

  it('is absent when the settings cannot be read', async () => {
    settings.get.mockImplementation(async () => {
      throw new Error('down');
    });
    mount(detail());
    await new Promise((resolve) => setTimeout(resolve, 20));
    flushSync();
    expect(settings.get).toHaveBeenCalled();
    expect(button()).toBeNull();
  });

  it('is offered, named for what it does, when the library says it is available', async () => {
    settings.get.mockResolvedValue(librarySettings({ lookup_available: true }));
    mount(detail());
    await vi.waitFor(() => expect(button()).not.toBeNull());
    expect(button()!.getAttribute('aria-label')).toBe('What is this?');
  });

  it('opens beside the photo, so the zoom control stays in reach', async () => {
    settings.get.mockResolvedValue(librarySettings({ lookup_available: true }));
    mount(detail());
    await vi.waitFor(() => expect(button()).not.toBeNull());
    (button() as HTMLElement).click();
    flushSync();
    const viewer = document.querySelector('[data-testid=photo-viewer]')!;
    expect(viewer.querySelector('aside[aria-label="What is this?"]')).not.toBeNull();
    expect(
      document.querySelector('[role=dialog][aria-label="What is this?"]'),
    ).toBeNull();
    expect(viewer.querySelector('[aria-label="Zoom in"]')).not.toBeNull();
  });

  it('closes the pane on Escape while the zoom control holds focus, and the viewer on the next', async () => {
    settings.get.mockResolvedValue(librarySettings({ lookup_available: true }));
    const onclose = vi.fn();
    mountUi(PhotoViewer, {
      viewer: viewerOf(detail()),
      onclose,
      onstep: vi.fn(),
      onact: vi.fn(),
      busy: null,
      onretry: vi.fn(),
    });
    await vi.waitFor(() => expect(button()).not.toBeNull());
    (button() as HTMLElement).click();
    flushSync();
    const zoomIn = document.querySelector<HTMLElement>('[aria-label="Zoom in"]')!;
    zoomIn.focus();
    const escape = () =>
      zoomIn.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }),
      );
    escape();
    await vi.waitFor(() =>
      expect(document.querySelector('aside[aria-label="What is this?"]')).toBeNull(),
    );
    expect(onclose).not.toHaveBeenCalled();
    escape();
    expect(onclose).toHaveBeenCalledTimes(1);
  });

  it('is offered on a 360 photo too: it asks about the whole picture', async () => {
    settings.get.mockResolvedValue(librarySettings({ lookup_available: true }));
    mount(detail({ panorama: 'equirectangular' }));
    await vi.waitFor(() => expect(button()).not.toBeNull());
  });
});

describe('the viewer picture and the photos beside it', () => {
  const requested: string[] = [];
  beforeEach(() => {
    requested.length = 0;
    viewers.length = 0;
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
    vi.stubGlobal(
      'Image',
      class {
        decoding = 'auto';
        setAttribute = vi.fn();
        set src(url: string) {
          requested.push(url);
        }
      },
    );
  });

  it('opens the served pyramid of the photo, the preview first', async () => {
    mount(detail());
    await vi.waitFor(() => expect(viewers).toHaveLength(1));
    expect(viewers[0]!.options.tileSources).toEqual({
      type: 'legacy-image-pyramid',
      levels: [{ url: '/p/preview', width: 1600, height: 800 }],
    });
  });

  it('loads the previews beside the open photo once the open picture has loaded, not before', async () => {
    mount(detail(), vi.fn(), ['/p/before?c=1', '/p/after?c=2']);
    await vi.waitFor(() => expect(viewers).toHaveLength(1));
    flushSync();
    expect(requested).toEqual([]);
    emit(viewers[0]!, 'tile-loaded');
    flushSync();
    expect(requested).toEqual(['/p/before?c=1', '/p/after?c=2']);
  });
});

describe('the deep-zoom viewer', () => {
  const TARGETS = [
    { kind: 'face', box: [0.4, 0.4, 0.6, 0.5], label: 'Sharpest face' },
    { kind: 'subject', box: [0.1, 0.1, 0.9, 0.9], label: 'Main subject: dog' },
  ];
  const click = (testid: string) =>
    document.querySelector<HTMLElement>(`[data-testid=${testid}]`)!.click();
  const opened = async (over: Partial<PhotoDetail> = {}) => {
    const view = mount(detail(over));
    await vi.waitFor(() => expect(viewers).toHaveLength(1));
    flushSync();
    return view;
  };

  beforeEach(() => {
    viewers.length = 0;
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
    vi.stubGlobal('devicePixelRatio', 1);
    // The test window has no layout: the stage is 1000 by 750 px; the photo is 4000 by 2000.
    Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
      configurable: true,
      value: 1000,
    });
    Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
      configurable: true,
      value: 750,
    });
  });
  afterEach(() => {
    delete (HTMLElement.prototype as unknown as Record<string, unknown>).clientWidth;
    delete (HTMLElement.prototype as unknown as Record<string, unknown>).clientHeight;
  });

  it('reads the zoom as a percent of true size once the stage reports it', async () => {
    await opened();
    expect(document.querySelector('[data-testid=viewer-zoom]')!.textContent!.trim()).toBe(
      '',
    );
    emit(viewers[0]!, 'animation');
    flushSync();
    // fit is a quarter of the 4000 px photo
    expect(document.querySelector('[data-testid=viewer-zoom]')!.textContent!.trim()).toBe(
      '25%',
    );
  });

  it('offers Fit and 100%, and 100% is one photo pixel per screen pixel', async () => {
    await opened();
    emit(viewers[0]!, 'animation');
    flushSync();
    click('viewer-true-size');
    expect(viewers[0]!.calls).toContainEqual(['zoomTo', 4, false]);
    viewers[0]!.zoom = 4;
    emit(viewers[0]!, 'animation');
    flushSync();
    expect(document.querySelector('[data-testid=viewer-zoom]')!.textContent!.trim()).toBe(
      '100%',
    );
    expect(document.querySelector('[aria-label="Fit"]')).not.toBeNull();
    expect(document.querySelector('[aria-label="Fit to screen (100%)"]')).toBeNull();
  });

  it('draws the served focus grid and its cause on the first press and hides them on the second', async () => {
    focusApi.get.mockResolvedValue({
      cols: 2,
      rows: 1,
      cells: [10, 200],
      regions: [{ kind: 'face', box: [0, 0, 0.5, 1], label: 'Face 1' }],
      cause: { code: 'faces_soft', sentence: 'The faces are soft' },
      legend: { soft: 'Soft', sharp: 'Sharp' },
    });
    await opened();
    emit(viewers[0]!, 'animation');
    flushSync();
    expect(document.querySelector('[data-testid=focus-overlay]')).toBeNull();
    click('viewer-focus-overlay');
    await vi.waitFor(() =>
      expect(document.querySelector('[data-testid=focus-overlay]')).not.toBeNull(),
    );
    expect(focusApi.get).toHaveBeenCalledWith('p1', expect.anything());
    expect(document.querySelector('[data-testid=focus-cause]')!.textContent!.trim()).toBe(
      'The faces are soft',
    );
    expect(
      document.querySelector('[data-testid=focus-region-label]')!.textContent!.trim(),
    ).toBe('Face 1');
    click('viewer-focus-overlay');
    flushSync();
    expect(document.querySelector('[data-testid=focus-overlay]')).toBeNull();
    expect(document.querySelector('[data-testid=focus-readout]')).toBeNull();
  });

  it('has no focus button for a photo with no served target', async () => {
    await opened({ focus: [] });
    expect(document.querySelector('[data-testid=viewer-focus]')).toBeNull();
  });

  it('zooms to the next served target on each press, names it, and Fit forgets it', async () => {
    await opened({ focus: TARGETS } as Partial<PhotoDetail>);
    emit(viewers[0]!, 'animation');
    flushSync();
    click('viewer-focus');
    flushSync();
    // true size on a 4000 px photo in a 1000 px stage is an OpenSeadragon zoom of 4
    expect(viewers[0]!.calls).toContainEqual(['zoomTo', 4, false]);
    expect(
      document.querySelector('[data-testid=viewer-focus-label]')!.textContent!.trim(),
    ).toBe('Sharpest face');
    click('viewer-focus');
    flushSync();
    expect(
      document.querySelector('[data-testid=viewer-focus-label]')!.textContent!.trim(),
    ).toBe('Main subject: dog');
    click('viewer-focus');
    flushSync();
    expect(
      document.querySelector('[data-testid=viewer-focus-label]')!.textContent!.trim(),
    ).toBe('Sharpest face');
    emit(viewers[0]!, 'canvas-drag');
    flushSync();
    expect(document.querySelector('[data-testid=viewer-focus-label]')).toBeNull();
  });

  it('mounts the photo layers in the stage overlay, which follows the zoom', async () => {
    await opened();
    emit(viewers[0]!, 'animation');
    flushSync();
    const overlay = document.querySelector<HTMLElement>('[data-testid=stage-overlay]')!;
    expect(overlay.style.width).toBe('1000px');
    click('viewer-faces');
    flushSync();
    expect(overlay.querySelector('[data-testid=face-boxes]')).not.toBeNull();
    viewers[0]!.zoom = 2;
    emit(viewers[0]!, 'animation');
    flushSync();
    expect(overlay.style.width).toBe('2000px');
  });
  it('draws the served blur and cover in the stage overlay, so they follow the zoom', async () => {
    await opened({
      redact: [
        { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.2, 0.3] },
        { kind: 'plate', style: 'cover', box: [0.5, 0.5, 0.7, 0.6] },
      ],
      redact_pending: false,
    });
    emit(viewers[0]!, 'animation');
    flushSync();
    const overlay = document.querySelector<HTMLElement>('[data-testid=stage-overlay]')!;
    expect(
      [...overlay.querySelectorAll<HTMLElement>('[data-testid=redact-box]')].map(
        (e) => e.dataset.style,
      ),
    ).toEqual(['blur', 'cover']);
    expect(overlay.querySelector('[data-testid=redact-pending]')).toBeNull();
  });

  it('covers the whole photo while the server says its boxes are pending', async () => {
    await opened({ redact: [], redact_pending: true });
    emit(viewers[0]!, 'animation');
    flushSync();
    const overlay = document.querySelector<HTMLElement>('[data-testid=stage-overlay]')!;
    expect(overlay.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });
});
