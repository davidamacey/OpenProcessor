import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { HOVER_DELAY_MS } from '$lib/library/hoverPlay.svelte';
import { photoTile } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import PhotoTile from './PhotoTile.svelte';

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

  it('keeps a Live Photo clip playing from its own motion address', () => {
    const el = mountTile(
      photoTile('l1', { motion_url: '/curation/projects/p/library/photos/l1/motion' }),
    );
    button(el).dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'pen' }));
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    flushSync();
    expect(el.querySelector('[data-testid="tile-clip"]')!.getAttribute('src')).toContain(
      '/photos/l1/motion',
    );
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
      },
    };
    const el = mountTile(hit);
    const band = el.querySelector('[data-testid="tile-moment"]')!;
    expect(band.textContent).toContain('0:41');
    expect(band.textContent).toContain('What is in the picture matches.');
    expect(button(el).getAttribute('title')).toContain('What is in the picture matches.');
    expect(mountTile(video()).querySelector('[data-testid="tile-moment"]')).toBeNull();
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
