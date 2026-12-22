import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { HOVER_DELAY_MS } from '$lib/library/hoverPlay.svelte';
import { livePlayback } from '$lib/library/livePlayback.svelte';
import { photoTile } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import type { MotionPlayback } from '$contracts/ts/libraryWire';
import { getMotionPlayback, postMotionPlayback } from '$lib/api_libraryVideo';
import PhotoTile from './PhotoTile.svelte';

vi.mock('$lib/api_libraryVideo', () => ({
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getMotionPlayback: vi.fn(),
  postMotionPlayback: vi.fn(),
}));

const MOTION_READY: MotionPlayback = {
  mode: 'direct',
  state: 'ready',
  media: 'video',
  url: '/curation/projects/p/library/photos/l1/files/motion',
  mime: 'video/quicktime',
  ready_s: null,
  duration_s: 2.5,
  retry_after_s: null,
  can_retry: false,
  note: '',
  image_id: 'l1',
  probe_types: [],
};

const box = { top: 0, left: 0, width: 240, height: 160 };
const video = (over: Parameters<typeof photoTile>[1] = {}) =>
  photoTile('v1', {
    media_kind: 'video',
    duration_s: 62,
    duration_words: '1:02',
    preview_url: '/curation/projects/p/library/videos/v1/preview',
    alt: 'Video, 1 minute 2 seconds',
    ...over,
  });

function mountTile(photo = video()): HTMLElement {
  return mountUi(PhotoTile, {
    photo,
    box,
    month: '2026-06',
    selected: false,
    selecting: false,
    onpress: () => undefined,
    oncheck: () => undefined,
  });
}

const button = (el: HTMLElement) =>
  el.querySelector<HTMLElement>('[data-testid="photo-tile"]')!;

describe('PhotoTile of a video', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('shows the served length in words on the tile, and none on a photo', () => {
    const el = mountTile();
    expect(el.querySelector('[data-testid="tile-duration"]')!.textContent).toContain(
      '1:02',
    );
    const photo = mountTile(photoTile('p1'));
    expect(photo.querySelector('[data-testid="tile-duration"]')).toBeNull();
  });

  it('plays the served preview muted after a rest of the pointer, and stops on leave', () => {
    const el = mountTile();
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    flushSync();
    const clip = el.querySelector<HTMLVideoElement>('[data-testid="tile-clip"]')!;
    expect(clip.getAttribute('src')).toContain('/videos/v1/preview');
    expect(clip.muted).toBe(true);
    expect(clip.hasAttribute('autoplay')).toBe(true);
    button(el).dispatchEvent(new PointerEvent('pointerleave', { pointerType: 'mouse' }));
    flushSync();
    expect(el.querySelector('[data-testid="tile-clip"]')).toBeNull();
  });

  it('plays nothing while no preview is served', () => {
    const el = mountTile(video({ preview_url: null }));
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    flushSync();
    expect(el.querySelector('[data-testid="tile-clip"]')).toBeNull();
  });

  it('shows a video mark, not a broken picture, when the poster is not there yet', () => {
    const el = mountTile();
    expect(el.querySelector('[data-testid="tile-pending"]')).toBeNull();
    el.querySelector('img')!.dispatchEvent(new Event('error'));
    flushSync();
    expect(el.querySelector('[data-testid="tile-pending"]')).not.toBeNull();
  });

  it('asks for no picture and shows the mark with the served words while there is no poster', () => {
    const el = mountTile(video({ analysis_words: 'Waiting to be analyzed' }));
    expect(el.querySelector('img')).toBeNull();
    // on the tile itself: a touch screen shows no title
    expect(el.querySelector('[data-testid="tile-pending"]')!.textContent!.trim()).toBe(
      'Waiting to be analyzed',
    );
    expect(
      el.querySelector('[data-testid="photo-tile"]')!.getAttribute('aria-label'),
    ).toBe('Video, 1 minute 2 seconds. Waiting to be analyzed');
  });

  it('plays a Live Photo clip from the address its served plan gives, not the member file', async () => {
    const REMUX = '/curation/projects/p/library/videos/l1/remux';
    const remux = { ...MOTION_READY, mode: 'remux', url: REMUX };
    vi.mocked(getMotionPlayback).mockResolvedValue(remux);
    vi.mocked(postMotionPlayback).mockResolvedValue(remux);
    const el = mountTile(
      photoTile('l1', {
        motion_url: '/curation/projects/p/library/photos/l1/files/motion',
      }),
    );
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'pen' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    await vi.advanceTimersByTimeAsync(0);
    flushSync();
    const src = el.querySelector('[data-testid="tile-clip"]')!.getAttribute('src')!;
    expect(src).toContain(REMUX);
    expect(src).not.toContain('/files/motion');
  });

  it('plays nothing for a Live Photo clip the plan says no browser path exists for', async () => {
    vi.mocked(getMotionPlayback).mockResolvedValue({
      ...MOTION_READY,
      mode: 'none',
      state: 'unavailable',
      url: null,
    });
    const el = mountTile(
      photoTile('l1', {
        motion_url: '/curation/projects/p/library/photos/l1/files/motion',
      }),
    );
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'pen' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    await vi.advanceTimersByTimeAsync(0);
    flushSync();
    expect(el.querySelector('[data-testid="tile-clip"]')).toBeNull();
  });

  it('says the served time and reason of the matched moment of a search hit, and nothing otherwise', () => {
    const hit = {
      ...video(),
      moment: {
        t_s: 41,
        time_words: '0:41',
        start_s: 40,
        end_s: 42,
        why: 'picture',
        why_words: 'What is in the picture matches.',
        frame: {
          sheet_url: '/curation/projects/p/library/videos/v1/storyboard/0.jpg',
          x: 160,
          y: 90,
          w: 160,
          h: 90,
          sheet_w: 1600,
          sheet_h: 900,
        },
      },
    };
    const el = mountTile(hit);
    const band = el.querySelector('[data-testid="tile-moment"]')!;
    expect(band.textContent).toContain('0:41');
    expect(band.textContent).toContain('What is in the picture matches.');
    expect(button(el).getAttribute('title')).toContain('What is in the picture matches.');
    expect(mountTile(video()).querySelector('[data-testid="tile-moment"]')).toBeNull();
  });

  it('keeps the reason of a moment out of a narrow tile and still names it to a screen reader', () => {
    const hit = {
      ...video(),
      moment: {
        t_s: 41,
        time_words: '0:41',
        start_s: 40,
        end_s: 42,
        why: 'picture' as const,
        why_words: 'An object in the picture matches.',
        frame: null,
      },
    };
    const el = mountTile(hit);
    // jsdom does not lay out a container query: the reason is its own element, shown by the tile's width, never cut by ellipsis
    const reason = el.querySelector('[data-testid="tile-moment-why"]')!;
    expect(reason.className).toContain('hidden');
    expect(reason.className).toContain('@[');
    expect(el.querySelector('[data-testid="tile-moment"]')!.className).not.toContain(
      'truncate',
    );
    expect(button(el).getAttribute('aria-label')).toContain('0:41');
    expect(button(el).getAttribute('aria-label')).toContain(
      'An object in the picture matches.',
    );
  });

  it('shows the storyboard tile of the matched frame over the poster, and the poster alone for a plain video', () => {
    const sheet = '/curation/projects/p/library/videos/v1/storyboard/0.jpg';
    const hit = {
      ...video(),
      moment: {
        t_s: 41,
        time_words: '0:41',
        start_s: 40,
        end_s: 42,
        why: 'text' as const,
        why_words: 'Words shown match.',
        frame: {
          sheet_url: sheet,
          x: 160,
          y: 90,
          w: 160,
          h: 90,
          sheet_w: 1600,
          sheet_h: 900,
        },
      },
    };
    const el = mountTile(hit);
    expect(el.querySelector('img')!.getAttribute('src')).toContain('/t/v1');
    const tile = el.querySelector<HTMLElement>('[data-testid="frame-tile"] > span')!;
    expect(tile.getAttribute('style')).toContain(sheet);
    expect(mountTile(video()).querySelector('[data-testid="frame-tile"]')).toBeNull();
  });
});

describe('PhotoTile of a Live Photo', () => {
  const live = () =>
    photoTile('l1', {
      badges: ['live'],
      motion_url: '/curation/projects/p/library/photos/l1/files/motion',
    });
  const hover = (el: HTMLElement) => {
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    flushSync();
  };
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
    livePlayback.set(true);
  });
  afterEach(() => {
    livePlayback.set(true);
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('wears a small LIVE badge in words, not only an icon', () => {
    const badge = mountTile(live()).querySelector('[data-badge="live"]')!;
    expect(badge.textContent).toContain('LIVE');
  });

  it('plays nothing on hover while Live is off, and still plays a video preview', () => {
    livePlayback.set(false);
    const el = mountTile(live());
    hover(el);
    expect(el.querySelector('[data-testid="tile-clip"]')).toBeNull();
    const preview = mountTile();
    hover(preview);
    expect(preview.querySelector('[data-testid="tile-clip"]')).not.toBeNull();
  });
});

describe('PhotoTile thumbnail loading', () => {
  afterEach(() => vi.restoreAllMocks());
  const thumb = (el: HTMLElement) => el.querySelector('img')!;

  it('fetches the thumbnail of a tile on the first screen at once and with high priority', () => {
    vi.spyOn(HTMLImageElement.prototype, 'getBoundingClientRect').mockReturnValue({
      top: 100,
      bottom: 300,
    } as DOMRect);
    const img = thumb(mountTile(photoTile('p1')));
    expect(img.getAttribute('loading')).toBe('eager');
    expect(img.getAttribute('fetchpriority')).toBe('high');
    expect(img.getAttribute('decoding')).toBe('async');
  });

  it('leaves a tile far below the first screen lazy', () => {
    vi.spyOn(HTMLImageElement.prototype, 'getBoundingClientRect').mockReturnValue({
      top: 5000,
      bottom: 5200,
    } as DOMRect);
    const img = thumb(mountTile(photoTile('p1')));
    expect(img.getAttribute('loading')).toBe('lazy');
    expect(img.hasAttribute('fetchpriority')).toBe(false);
  });
});

describe('PhotoTile picture', () => {
  const photo = photoTile('a1', {
    aspect: 1.5,
    thumbnail_url: '/curation/projects/p/images/a1/thumbnail?c=k1',
  });

  it('offers the stored renditions and says how wide the tile is drawn', () => {
    const img = mountTile(photo).querySelector('img')!;
    expect(img.getAttribute('src')).toBe('/curation/projects/p/images/a1/thumbnail?c=k1');
    expect(img.getAttribute('sizes')).toBe('240px');
    const entries = img.getAttribute('srcset')!.split(', ');
    expect(entries.map((e) => e.split(' ')[1])).toEqual(['360w', '720w', '1600w']);
    expect(entries[1]).toContain('size=720');
    expect(entries[1]).toContain('c=k1');
  });

  it('is lazy and decoded off the main thread', () => {
    const img = mountTile(photo).querySelector('img')!;
    expect(img.getAttribute('decoding')).toBe('async');
    expect(img.getAttribute('loading')).toBe('lazy');
  });
});

describe('PhotoTile redaction', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('draws one blur or cover per served box over the picture', () => {
    const el = mountTile(
      photoTile('p1', {
        redact: [
          { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] },
          { kind: 'plate', style: 'cover', box: [0.5, 0.6, 0.8, 0.7] },
        ],
      }),
    );
    expect(
      [...el.querySelectorAll<HTMLElement>('[data-testid=redact-box]')].map(
        (e) => e.dataset.style,
      ),
    ).toEqual(['blur', 'cover']);
  });

  it('covers the whole tile while the server says the boxes are pending', () => {
    const el = mountTile(photoTile('p1', { redact_pending: true }));
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });

  it('draws no layer for a photo with nothing to cover', () => {
    const el = mountTile(photoTile('p1'));
    expect(el.querySelector('[data-testid=redact-box]')).toBeNull();
    expect(el.querySelector('[data-testid=redact-pending]')).toBeNull();
  });

  it('plays no preview of a video that carries a served cover', () => {
    const el = mountTile(
      video({ redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }] }),
    );
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'mouse' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    flushSync();
    expect(el.querySelector('[data-testid="tile-clip"]')).toBeNull();
  });
});
