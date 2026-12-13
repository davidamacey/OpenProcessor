import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MotionPlayback } from '$contracts/ts/libraryWire';
import { flushSync } from 'svelte';
import { livePlayback } from '$lib/library/livePlayback.svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { getMotionPlayback, postMotionPlayback } from '$lib/api_libraryVideo';
import MotionPlayer from './MotionPlayer.svelte';

vi.mock('$lib/api_libraryVideo', () => ({
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getMotionPlayback: vi.fn(),
  postMotionPlayback: vi.fn(),
}));

const CLIP = '/curation/projects/p/library/photos/live-1/files/motion';
const PROBES = [
  {
    key: 'original',
    mime: 'hevc-mov',
    alt_mime: null,
    decoding_type: 'file',
    video: null,
    audio: null,
  },
  {
    key: 'remux',
    mime: 'hevc-mp4',
    alt_mime: null,
    decoding_type: 'file',
    video: null,
    audio: null,
  },
];
const plan = (over: Partial<MotionPlayback> = {}): MotionPlayback => ({
  mode: 'direct',
  state: 'ready',
  media: 'video',
  url: CLIP,
  mime: 'video/quicktime',
  ready_s: null,
  duration_s: 2.5,
  retry_after_s: null,
  can_retry: false,
  note: '',
  image_id: 'live-1',
  probe_types: PROBES as MotionPlayback['probe_types'],
  ...over,
});

const photo = (files: Array<{ role: string }> = [{ role: 'motion' }]) =>
  ({
    image_id: 'live-1',
    files: files.map((f) => ({
      role: f.role,
      display_name: `${f.role}.mov`,
      size_bytes: 1,
      format: 'MOV',
      path: `/curation/projects/p/library/photos/live-1/files/${f.role}`,
    })),
  }) as never;

const area = (el: HTMLElement) =>
  el.querySelector<HTMLElement>('[data-testid="motion-player"]')!;
const video = (el: HTMLElement) => el.querySelector('[data-testid="motion-video"]');
const toggle = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid="motion-toggle"]')!;
const off = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid="motion-live-off"]')!;
const pointer = (el: HTMLElement, type: string, pointerType: string) => {
  area(el).dispatchEvent(new PointerEvent(type, { pointerType, bubbles: true }));
  flushSync();
};
const clipShown = (el: HTMLElement) => vi.waitFor(() => expect(video(el)).not.toBeNull());

describe('MotionPlayer', () => {
  beforeEach(() => {
    livePlayback.set(true);
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
    vi.mocked(getMotionPlayback).mockReset().mockResolvedValue(plan());
    vi.mocked(postMotionPlayback).mockReset();
  });
  afterEach(() => {
    livePlayback.set(true);
    vi.unstubAllGlobals();
  });

  it('plays nothing and loads nothing until the pointer is over the picture', async () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    expect(video(el)).toBeNull();
    expect(getMotionPlayback).not.toHaveBeenCalled();
    pointer(el, 'pointerenter', 'mouse');
    await clipShown(el);
    const clip = video(el) as HTMLVideoElement;
    expect(clip.muted).toBe(true);
    expect(clip.getAttribute('src')).toContain('/files/motion');
    pointer(el, 'pointerleave', 'mouse');
    expect(video(el)).toBeNull();
  });

  it('plays while a finger is held on the picture and stops when it lifts', async () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerdown', 'touch');
    await clipShown(el);
    pointer(el, 'pointerup', 'touch');
    expect(video(el)).toBeNull();
  });

  it('draws nothing for a photo with no motion file', () => {
    expect(
      mountUi(MotionPlayer, { photo: photo([{ role: 'raw' }]) }).innerHTML,
    ).not.toContain('motion-player');
  });

  it('does not play from a hover or a press when less motion was asked for, but the Live button still plays', async () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerenter', 'mouse');
    pointer(el, 'pointerdown', 'touch');
    expect(video(el)).toBeNull();
    pointer(el, 'pointerup', 'touch');
    toggle(el).click();
    flushSync();
    await clipShown(el);
  });

  it('turns hover and press off with Live off, and the choice holds for the next photo', async () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    expect(off(el).getAttribute('aria-pressed')).toBe('false');
    off(el).click();
    flushSync();
    expect(off(el).getAttribute('aria-pressed')).toBe('true');
    expect(livePlayback.on).toBe(false);
    pointer(el, 'pointerenter', 'mouse');
    pointer(el, 'pointerdown', 'touch');
    expect(video(el)).toBeNull();
    toggle(el).click();
    flushSync();
    await clipShown(el);
    off(el).click();
    flushSync();
    expect(livePlayback.on).toBe(true);
  });

  it('stops a clip the hover already started when Live is turned off under the pointer', async () => {
    // The button sits inside the picture, so reaching it is a hover: the clip is already playing.
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerenter', 'mouse');
    await clipShown(el);
    off(el).click();
    flushSync();
    expect(video(el)).toBeNull();
  });

  describe('a plan the server refuses', () => {
    const refusal = () =>
      new ApiError(
        409,
        'motion/playback',
        {
          detail: {
            error: 'clip_missing',
            message: 'The motion clip is not stored yet.',
          },
        },
        'refused',
      );

    it('says the served sentence, not a generic line', async () => {
      vi.mocked(getMotionPlayback).mockRejectedValue(refusal());
      const el = mountUi(MotionPlayer, { photo: photo() });
      pointer(el, 'pointerenter', 'mouse');
      await vi.waitFor(() =>
        expect(el.querySelector('[data-testid="motion-failed"]')).not.toBeNull(),
      );
      expect(el.querySelector('[data-testid="motion-failed"]')?.textContent).toContain(
        'The motion clip is not stored yet.',
      );
    });

    it('asks again with a fresh request when Live is pressed, and plays once it is served', async () => {
      vi.mocked(getMotionPlayback).mockRejectedValueOnce(refusal());
      const el = mountUi(MotionPlayer, { photo: photo() });
      pointer(el, 'pointerenter', 'mouse');
      await vi.waitFor(() =>
        expect(el.querySelector('[data-testid="motion-failed"]')).not.toBeNull(),
      );
      const asked = vi.mocked(getMotionPlayback).mock.calls.length;
      toggle(el).click();
      flushSync();
      await clipShown(el);
      expect(vi.mocked(getMotionPlayback).mock.calls.length).toBeGreaterThan(asked);
      expect(el.querySelector('[data-testid="motion-failed"]')).toBeNull();
    });
  });

  describe('an HEVC clip in a browser that plays it only as mp4', () => {
    const REMUX = '/curation/projects/p/library/videos/live-1/remux';
    const remux = (over: Partial<MotionPlayback>) =>
      plan({ mode: 'remux', url: REMUX, mime: 'video/mp4', ...over });

    beforeEach(() => {
      vi.spyOn(HTMLMediaElement.prototype, 'canPlayType').mockImplementation((mime) =>
        mime === 'hevc-mp4' ? 'probably' : '',
      );
      vi.mocked(getMotionPlayback).mockImplementation(async (_id, q) =>
        q.supported.includes('remux')
          ? remux({})
          : plan({ mode: 'none', state: 'unavailable', url: null, note: 'No.' }),
      );
      vi.mocked(postMotionPlayback).mockResolvedValue(remux({}));
    });
    afterEach(() => vi.restoreAllMocks());

    it('plays the url the plan gives, never the member file', async () => {
      const el = mountUi(MotionPlayer, { photo: photo() });
      pointer(el, 'pointerenter', 'mouse');
      await clipShown(el);
      const src = video(el)!.getAttribute('src')!;
      expect(src).toContain(REMUX);
      expect(src).not.toContain('/files/motion');
    });

    it('says what the server says while the copy is prepared, and plays nothing', async () => {
      const note = 'Preparing this clip for your browser.';
      vi.mocked(getMotionPlayback).mockResolvedValue(
        remux({ state: 'preparing', url: null, retry_after_s: 60, note }),
      );
      vi.mocked(postMotionPlayback).mockResolvedValue(
        remux({ state: 'preparing', url: null, retry_after_s: 60, note }),
      );
      const el = mountUi(MotionPlayer, { photo: photo() });
      pointer(el, 'pointerenter', 'mouse');
      await vi.waitFor(() =>
        expect(el.querySelector('[data-testid="motion-note"]')?.textContent).toContain(
          note,
        ),
      );
      expect(video(el)).toBeNull();
    });

    it('says the refusal in the served words', async () => {
      const note = 'This clip cannot be played in this browser.';
      vi.mocked(getMotionPlayback).mockResolvedValue(
        plan({ mode: 'none', state: 'unavailable', url: null, note }),
      );
      const el = mountUi(MotionPlayer, { photo: photo() });
      pointer(el, 'pointerenter', 'mouse');
      await vi.waitFor(() =>
        expect(el.querySelector('[data-testid="motion-note"]')?.textContent).toContain(
          note,
        ),
      );
      expect(video(el)).toBeNull();
    });
  });
});
