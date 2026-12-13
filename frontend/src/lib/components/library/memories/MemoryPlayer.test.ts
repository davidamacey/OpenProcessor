import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import MemoryPlayer from './MemoryPlayer.svelte';
import { getVideoRedaction } from '$lib/api_libraryVideo';
import { clipSources } from './clipSources';
import { warmPictures } from './pictureWarmup';
import { cropTransform } from './timelineFrames';
import type { TimelineDocument } from '$contracts/ts/libraryWire';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('./pictureWarmup', () => ({ warmPictures: vi.fn() }));
vi.mock('$lib/api_libraryVideo', () => ({ getVideoRedaction: vi.fn() }));
vi.mock('./clipSources', () => ({
  clipSources: vi.fn().mockResolvedValue({ v1: { hls: null, file: '/v1/file.mp4' } }),
}));

/** The served spans of a video with nothing to cover. */
const NO_SPANS = { interval_s: 2, spans: [], pending: false, next_from_s: null };

beforeEach(() => {
  vi.mocked(getVideoRedaction).mockResolvedValue(NO_SPANS);
});

/** Lets the files and the spans of the clip shots arrive. */
const settleClips = async () => {
  for (let i = 0; i < 6; i++) {
    await tick();
    await Promise.resolve();
  }
};

/** The served cover of the clip's video: nothing to blur, nothing pending. */
const CLEAR_V1 = new Map([['v1', { redact: [], redact_pending: false }]]);

const timeline: TimelineDocument = {
  version: 1,
  preset: 'landscape_1080p',
  fps: 30,
  music: null,
  title_card: { title: 'Lisbon', subtitle: null, duration_s: 3 },
  end_card: null,
  items: [
    {
      image_id: 'p1',
      start_s: 0,
      duration_s: 3,
      transition: 'cut',
      transition_s: 0,
      motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
      chapter_title: null,
      chapter_card_s: null,
      split: null,
      clip: null,
      caption: null,
    },
  ],
};

describe('MemoryPlayer', () => {
  const props = {
    timeline,
    previewUrls: {},
    aspects: new Map(),
    alts: new Map(),
    covers: new Map(),
    musicLabel: null,
  };

  it('has one play control, and it is not a filled button', () => {
    const el = mountUi(MemoryPlayer, props);
    expect(el.querySelector('[data-testid="player-start"]')).toBeNull();
    expect(el.querySelectorAll('[data-testid="player-toggle"]')).toHaveLength(1);
    expect(el.querySelector('.btn-primary')).toBeNull();
  });

  it('offers Choose music beside "No music chosen"', () => {
    const choose = vi.fn();
    const el = mountUi(MemoryPlayer, { ...props, onchoosemusic: choose });
    expect(el.querySelector('[data-testid="player-music"]')?.textContent).toContain(
      'No music chosen',
    );
    const button = el.querySelector<HTMLButtonElement>(
      '[data-testid="player-choose-music"]',
    )!;
    expect(button.textContent).toContain('Choose music');
    button.click();
    expect(choose).toHaveBeenCalledOnce();
  });

  it('does not offer Choose music when a track is chosen', () => {
    const el = mountUi(MemoryPlayer, { ...props, musicLabel: 'Dawn, A. Artist' });
    expect(el.querySelector('[data-testid="player-choose-music"]')).toBeNull();
  });
});

describe('MemoryPlayer with a clip shot', () => {
  const clipTimeline = {
    ...timeline,
    music: { track_id: 't1', start_s: 0, gain_db: -6, fade_in_s: 0, fade_out_s: 0 },
    items: [
      timeline.items[0]!,
      {
        ...timeline.items[0]!,
        image_id: 'v1',
        start_s: 3,
        duration_s: 4,
        clip: { image_id: 'v1', start_s: 10, end_s: 14, with_sound: true },
      },
      { ...timeline.items[0]!, image_id: 'p2', start_s: 7, duration_s: 3 },
    ],
  };
  const props = {
    timeline: clipTimeline,
    previewUrls: {},
    aspects: new Map([['v1', 1.5]]),
    alts: new Map(),
    covers: CLEAR_V1,
    musicLabel: 'Dawn',
  };

  beforeEach(() => {
    HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
    HTMLMediaElement.prototype.pause = vi.fn();
  });

  const seekTo = async (el: HTMLElement, seconds: number) => {
    const slider = el.querySelector<HTMLInputElement>('[data-testid="player-position"]')!;
    slider.value = String(seconds);
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    await tick();
  };

  it('shows the clip only during its shot and sets it to the span at the playhead', async () => {
    const el = mountUi(MemoryPlayer, props);
    await settleClips();
    expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
    await seekTo(el, 5);
    const clip = el.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
    expect(clip.getAttribute('src')).toBe('/v1/file.mp4');
    expect(clip.currentTime).toBeCloseTo(12);
    expect(clip.muted).toBe(false);
    await seekTo(el, 8);
    expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
  });

  it('plays no clip while the cover of the video is pending or its aspect is unknown', async () => {
    for (const changed of [
      { covers: new Map([['v1', { redact: [], redact_pending: true }]]) },
      { aspects: new Map() },
      { covers: new Map() },
    ]) {
      const el = mountUi(MemoryPlayer, { ...props, ...changed });
      await settleClips();
      await seekTo(el, 5);
      expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
    }
  });

  it('plays no clip until every span of its video is read, and none when they are pending or fail', async () => {
    const reads: (() => void)[] = [
      () =>
        vi.mocked(getVideoRedaction).mockResolvedValue({ ...NO_SPANS, pending: true }),
      () => vi.mocked(getVideoRedaction).mockRejectedValue(new Error('down')),
      () => vi.mocked(getVideoRedaction).mockReturnValue(new Promise(() => undefined)),
    ];
    for (const arrange of reads) {
      arrange();
      const el = mountUi(MemoryPlayer, props);
      await settleClips();
      await seekTo(el, 5);
      expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
    }
  });

  it('draws the served spans over the playing clip at its own time, and covers it until the frame is there', async () => {
    const face = {
      kind: 'face',
      style: 'blur',
      t0_s: 11,
      t1_s: 13,
      box: [0.2, 0.2, 0.4, 0.4],
    };
    const late = {
      kind: 'plate',
      style: 'cover',
      t0_s: 13,
      t1_s: 14,
      box: [0.5, 0.5, 0.7, 0.6],
    };
    vi.mocked(getVideoRedaction).mockResolvedValue({ ...NO_SPANS, spans: [face, late] });
    const el = mountUi(MemoryPlayer, props);
    await settleClips();
    await seekTo(el, 5);
    const clip = el.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
    expect(clip.currentTime).toBeCloseTo(12);
    // the frame asked for has not been shown yet: the whole clip is covered
    expect(el.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
    expect(el.querySelectorAll('[data-testid="redact-box"]')).toHaveLength(0);
    clip.dispatchEvent(new Event('seeked'));
    await tick();
    expect(el.querySelector('[data-testid="redact-pending"]')).toBeNull();
    const drawn = [...el.querySelectorAll<HTMLElement>('[data-testid="redact-box"]')];
    expect(drawn.map((d) => d.dataset.kind)).toEqual(['face']);
    // the playhead moves on inside the shot: the later span replaces the earlier one
    await seekTo(el, 6.5);
    clip.dispatchEvent(new Event('seeked'));
    await tick();
    const later = [...el.querySelectorAll<HTMLElement>('[data-testid="redact-box"]')];
    expect(later.map((d) => d.dataset.kind)).toEqual(['plate']);
  });

  it('plays and pauses the clip with the slideshow', async () => {
    const el = mountUi(MemoryPlayer, props);
    await settleClips();
    await seekTo(el, 5);
    el.querySelector<HTMLButtonElement>('[data-testid="player-toggle"]')!.click();
    await tick();
    const clip = el.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
    expect(clip.play).toHaveBeenCalled();
    el.querySelector<HTMLButtonElement>('[data-testid="player-toggle"]')!.click();
    await tick();
    expect(clip.pause).toHaveBeenCalled();
  });

  it('ducks the music while a clip with sound plays and restores it after', async () => {
    vi.useFakeTimers({
      toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'],
    });
    try {
      const el = mountUi(MemoryPlayer, props);
      await tick();
      const music = el.querySelector<HTMLAudioElement>('[data-testid="player-audio"]')!;
      expect(music.volume).toBeCloseTo(10 ** (-6 / 20));
      await seekTo(el, 5);
      el.querySelector<HTMLButtonElement>('[data-testid="player-toggle"]')!.click();
      await tick();
      vi.advanceTimersByTime(300);
      await tick();
      expect(music.volume).toBeCloseTo(0.2 * 10 ** (-6 / 20), 2);
      el.querySelector<HTMLButtonElement>('[data-testid="player-toggle"]')!.click();
      await tick();
      vi.advanceTimersByTime(1000);
      expect(music.volume).toBeCloseTo(10 ** (-6 / 20), 2);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('MemoryPlayer with a served motion plan', () => {
  const WIDE = 16 / 9;
  const item = (n: number, start: number, over: Record<string, unknown> = {}) => ({
    image_id: `p${n}`,
    start_s: start,
    duration_s: 4,
    transition: 'cut',
    transition_s: 0,
    motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
    chapter_title: null,
    chapter_card_s: null,
    caption: null,
    split: null,
    ...over,
  });
  const plan = (items: ReturnType<typeof item>[]) => ({
    ...timeline,
    title_card: null,
    items,
  });
  const propsFor = (tl: ReturnType<typeof plan>, aspects?: [string, number][]) => ({
    timeline: tl,
    previewUrls: Object.fromEntries(
      tl.items.map((i) => [i.image_id, `/${i.image_id}.jpg`]),
    ),
    aspects: new Map(
      aspects ?? tl.items.map((i) => [i.image_id, WIDE] as [string, number]),
    ),
    alts: new Map(),
    covers: new Map(),
    musicLabel: null,
  });
  const seekTo = async (el: HTMLElement, seconds: number) => {
    const slider = el.querySelector<HTMLInputElement>('[data-testid="player-position"]')!;
    slider.value = String(seconds);
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    await tick();
  };
  // The way the DOM reads back a transform (it drops a repeated scale argument).
  const asRead = (transform: string) => {
    const probe = document.createElement('div');
    probe.style.transform = transform;
    return probe.style.transform;
  };
  const crop = (el: HTMLElement) =>
    el.querySelector<HTMLImageElement>('img[data-fit="crop"]')!;

  const MOTIONS = {
    still: { from: [0.1, 0.1, 0.9, 0.9], to: [0.1, 0.1, 0.9, 0.9] },
    push_in: { from: [0, 0, 1, 1], to: [0.25, 0.25, 0.75, 0.75] },
    pull_out: { from: [0.25, 0.25, 0.75, 0.75], to: [0, 0, 1, 1] },
    pan: { from: [0, 0, 0.5, 0.5], to: [0.5, 0.5, 1, 1] },
  } as const;

  for (const [kind, rects] of Object.entries(MOTIONS)) {
    it(`draws a served ${kind} as the transform of its rectangles at the playhead`, async () => {
      const tl = plan([item(1, 0, { motion: { ...rects, kind } })]);
      const el = mountUi(MemoryPlayer, propsFor(tl));
      await tick();
      expect(crop(el).dataset.motion).toBe(kind);
      const at = (progress: number) =>
        asRead(cropTransform(tl.items[0]!.motion, progress));
      expect(crop(el).style.transform).toBe(at(0));
      await seekTo(el, 2);
      expect(crop(el).style.transform).toBe(at(0.5));
      await seekTo(el, 4);
      expect(crop(el).style.transform).toBe(at(1));
    });
  }

  it('holds every motion still under reduced motion', async () => {
    const original = window.matchMedia;
    window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as never;
    try {
      const tl = plan([item(1, 0, { motion: { ...MOTIONS.push_in, kind: 'push_in' } })]);
      const el = mountUi(MemoryPlayer, propsFor(tl));
      await tick();
      const first = crop(el).style.transform;
      await seekTo(el, 2);
      expect(crop(el).style.transform).toBe(first);
      expect(first).toBe(asRead(cropTransform(tl.items[0]!.motion, 0)));
    } finally {
      window.matchMedia = original;
    }
  });

  it('crossfades instead of sliding under reduced motion', async () => {
    const original = window.matchMedia;
    const items = [item(1, 0), item(2, 4, { transition: 'slide', transition_s: 1 })];
    try {
      const sliding = mountUi(MemoryPlayer, propsFor(plan(items)));
      await tick();
      await seekTo(sliding, 4.5);
      const moved = [...sliding.querySelectorAll<HTMLElement>('[data-layer="shot"]')].map(
        (l) => l.style.transform,
      );
      expect(moved).toEqual(['translateX(-50%)', 'translateX(50%)']);
      window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as never;
      const calm = mountUi(MemoryPlayer, propsFor(plan(items)));
      await tick();
      await seekTo(calm, 4.5);
      const layers = [...calm.querySelectorAll<HTMLElement>('[data-layer="shot"]')];
      expect(layers.map((l) => l.style.transform)).toEqual(['', '']);
      expect(layers[1]!.style.opacity).toBe('0.5');
    } finally {
      window.matchMedia = original;
    }
  });

  it('draws a shot that shares its frame as one cell for each photo, side by side', async () => {
    const items = [
      item(1, 0, {
        split: { slot: 0, of: 2 },
        motion: { from: [0, 0.2, 0.5, 0.8], to: [0, 0.2, 0.5, 0.8], kind: 'still' },
      }),
      item(2, 4, {
        split: { slot: 1, of: 2 },
        motion: { from: [0, 0.2, 0.5, 0.8], to: [0, 0.2, 0.5, 0.8], kind: 'still' },
      }),
    ];
    const el = mountUi(
      MemoryPlayer,
      propsFor(plan(items), [
        ['p1', 0.75],
        ['p2', 0.75],
      ]),
    );
    await tick();
    await seekTo(el, 6);
    expect(el.querySelectorAll('[data-testid="stage-cell"]')).toHaveLength(2);
    const srcs = [...el.querySelectorAll('[data-testid="stage-cell"] img')].map((i) =>
      i.getAttribute('src'),
    );
    expect(srcs.some((s) => s?.includes('p1.jpg'))).toBe(true);
    expect(srcs.some((s) => s?.includes('p2.jpg'))).toBe(true);
  });

  it('stands the chapter title over the first shot of the chapter, as served', async () => {
    const tl = plan([
      item(1, 0, { chapter_title: 'Day 1', chapter_card_s: 2 }),
      item(2, 4),
    ]);
    const el = mountUi(MemoryPlayer, propsFor(tl));
    await tick();
    await seekTo(el, 1);
    expect(el.querySelector('[data-testid="stage-chapter-card"]')?.textContent).toContain(
      'Day 1',
    );
    await seekTo(el, 3);
    expect(el.querySelector('[data-testid="stage-chapter-card"]')).toBeNull();
  });
});

describe('MemoryPlayer fetches the pictures ahead', () => {
  it('asks for every shot picture once, in shot order, and stops when it is destroyed', async () => {
    const shots = ['p1', 'p2', 'p1'].map((id, n) => ({
      ...timeline.items[0]!,
      image_id: id,
      start_s: n * 3,
    }));
    const target = document.createElement('div');
    document.body.appendChild(target);
    const instance = mount(MemoryPlayer, {
      target,
      props: {
        timeline: { ...timeline, items: shots },
        previewUrls: { p1: '/img/p1', p2: '/img/p2' },
        aspects: new Map(),
        alts: new Map(),
        covers: CLEAR_V1,
        musicLabel: null,
      },
    });
    flushSync();
    await tick();
    const call = vi.mocked(warmPictures).mock.calls.at(-1)!;
    expect(call[0].map((u) => u.replace(/^https?:\/\/[^/]+/, ''))).toEqual([
      '/img/p1',
      '/img/p2',
      '/img/p1',
    ]);
    expect(call[1].aborted).toBe(false);
    await unmount(instance);
    target.remove();
    expect(call[1].aborted).toBe(true);
  });
});

describe('MemoryPlayer plays a clip from the prepared stream, and falls back', () => {
  const streamTimeline = {
    ...timeline,
    music: null,
    items: [
      {
        ...timeline.items[0]!,
        chapter_card_s: null,
        split: null,
        motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
        image_id: 'v1',
        start_s: 0,
        duration_s: 4,
        clip: { image_id: 'v1', start_s: 10, end_s: 14, with_sound: false },
      },
    ],
  };
  const props = {
    timeline: streamTimeline,
    previewUrls: {},
    aspects: new Map([['v1', 1.5]]),
    alts: new Map(),
    covers: CLEAR_V1,
    musicLabel: null,
  };
  const clipEl = (el: HTMLElement) =>
    el.querySelector<HTMLElement>('[data-testid="stage-clip"]');

  beforeEach(() => {
    vi.mocked(clipSources).mockResolvedValue({
      v1: { hls: '/v1/hls/index.m3u8', file: '/v1/file.mp4' },
    });
    HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
    HTMLMediaElement.prototype.pause = vi.fn();
    HTMLMediaElement.prototype.load = vi.fn();
  });

  it('puts the prepared stream on the stage, not the original file', async () => {
    const el = mountUi(MemoryPlayer, props);
    await settleClips();
    const slider = el.querySelector<HTMLInputElement>('[data-testid="player-position"]')!;
    slider.value = '1';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    await tick();
    const clip = clipEl(el)!;
    expect(clip.tagName.toLowerCase()).toBe('hlsjs-video');
    expect(clip.getAttribute('src')).toBe('/v1/hls/index.m3u8');
  });

  it('turns to the plain file when the stream fails, and to the still when the file fails', async () => {
    const el = mountUi(MemoryPlayer, props);
    await settleClips();
    const slider = el.querySelector<HTMLInputElement>('[data-testid="player-position"]')!;
    slider.value = '1';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    await tick();
    clipEl(el)!.dispatchEvent(new Event('error'));
    await tick();
    const file = clipEl(el)!;
    expect(file.tagName.toLowerCase()).toBe('video');
    expect(file.getAttribute('src')).toBe('/v1/file.mp4');
    file.dispatchEvent(new Event('error'));
    await tick();
    expect(clipEl(el)).toBeNull();
  });
});

describe('MemoryPlayer leaves nothing playing', () => {
  const live = new WeakSet<HTMLMediaElement>();
  const loads: HTMLMediaElement[] = [];
  const endTimeline = {
    ...timeline,
    music: { track_id: 't1', start_s: 0, gain_db: -6, fade_in_s: 0, fade_out_s: 0 },
    items: [
      {
        ...timeline.items[0]!,
        chapter_card_s: null,
        split: null,
        motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
        image_id: 'v1',
        start_s: 0,
        duration_s: 4,
        clip: { image_id: 'v1', start_s: 10, end_s: 14, with_sound: false },
      },
    ],
  };
  const props = {
    timeline: endTimeline,
    previewUrls: {},
    aspects: new Map([['v1', 1.5]]),
    alts: new Map(),
    covers: CLEAR_V1,
    musicLabel: 'Dawn',
  };

  beforeEach(() => {
    vi.mocked(clipSources).mockResolvedValue({
      v1: { hls: null, file: '/v1/file.mp4' },
    });
    loads.length = 0;
    HTMLMediaElement.prototype.play = function (this: HTMLMediaElement) {
      live.add(this);
      return Promise.resolve();
    };
    HTMLMediaElement.prototype.pause = function (this: HTMLMediaElement) {
      live.delete(this);
    };
    HTMLMediaElement.prototype.load = function (this: HTMLMediaElement) {
      loads.push(this);
    };
    Object.defineProperty(HTMLMediaElement.prototype, 'paused', {
      configurable: true,
      get(this: HTMLMediaElement) {
        return !live.has(this);
      },
    });
  });

  const toggle = async (el: HTMLElement) => {
    el.querySelector<HTMLButtonElement>('[data-testid="player-toggle"]')!.click();
    await tick();
  };

  it('pauses the music and the clip when the edit ends, and fades the music out', async () => {
    vi.useFakeTimers({
      toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'],
    });
    try {
      const el = mountUi(MemoryPlayer, props);
      await tick();
      await Promise.resolve();
      const music = el.querySelector<HTMLAudioElement>('[data-testid="player-audio"]')!;
      const slider = el.querySelector<HTMLInputElement>(
        '[data-testid="player-position"]',
      )!;
      slider.value = '3.9';
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      await tick();
      await toggle(el);
      const clip = el.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
      expect(music.paused).toBe(false);
      expect(clip.paused).toBe(false);
      vi.advanceTimersByTime(150);
      await tick();
      vi.advanceTimersByTime(250);
      await tick();
      expect(el.querySelector('[data-testid="player-time"]')!.textContent).toContain(
        '4s / 4s',
      );
      expect(clip.paused).toBe(true);
      expect(music.volume).toBeLessThan(10 ** (-6 / 20));
      vi.advanceTimersByTime(1500);
      await tick();
      expect(music.paused).toBe(true);
      expect(music.volume).toBeCloseTo(0, 2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('plays the music at its own volume again when the edit is played anew', async () => {
    vi.useFakeTimers({
      toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'],
    });
    try {
      const el = mountUi(MemoryPlayer, props);
      await tick();
      const music = el.querySelector<HTMLAudioElement>('[data-testid="player-audio"]')!;
      const slider = el.querySelector<HTMLInputElement>(
        '[data-testid="player-position"]',
      )!;
      slider.value = '3.9';
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      await tick();
      await toggle(el);
      vi.advanceTimersByTime(150);
      await tick();
      vi.advanceTimersByTime(1500);
      await tick();
      expect(music.paused).toBe(true);
      await toggle(el);
      vi.advanceTimersByTime(1000);
      await tick();
      expect(music.paused).toBe(false);
      expect(music.volume).toBeCloseTo(10 ** (-6 / 20), 2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('pauses and releases the music and the clip when the player is destroyed', async () => {
    const target = document.createElement('div');
    document.body.appendChild(target);
    const instance = mount(MemoryPlayer, { target, props });
    flushSync();
    await settleClips();
    const music = target.querySelector<HTMLAudioElement>('[data-testid="player-audio"]')!;
    const slider = target.querySelector<HTMLInputElement>(
      '[data-testid="player-position"]',
    )!;
    slider.value = '1';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    await tick();
    await toggle(target);
    const clip = target.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
    expect(music.paused).toBe(false);
    expect(clip.paused).toBe(false);
    await unmount(instance);
    target.remove();
    expect(music.paused).toBe(true);
    expect(clip.paused).toBe(true);
    expect(music.hasAttribute('src')).toBe(false);
    expect(clip.hasAttribute('src')).toBe(false);
    expect(loads).toContain(music);
    expect(loads).toContain(clip);
  });
});

describe('MemoryPlayer redaction', () => {
  const BLUR = { kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] };
  const shot = (id: string, motion: Record<string, unknown>) =>
    ({
      ...timeline.items[0]!,
      image_id: id,
      motion,
    }) as unknown as TimelineDocument['items'][number];
  const propsFor = (
    items: TimelineDocument['items'],
    covers: Map<string, { redact: unknown[]; redact_pending: boolean }>,
    aspect = 16 / 9,
  ) => ({
    timeline: { ...timeline, title_card: null, items },
    previewUrls: Object.fromEntries(items.map((i) => [i.image_id, `/${i.image_id}.jpg`])),
    aspects: new Map(items.map((i) => [i.image_id, aspect] as [string, number])),
    alts: new Map(),
    covers,
    musicLabel: null,
  });
  const boxes = (el: HTMLElement) => el.querySelectorAll('[data-testid="redact-box"]');
  const pending = (el: HTMLElement) => el.querySelector('[data-testid="redact-pending"]');

  it('draws the served blur over a photo shown whole, in the photo rectangle', () => {
    const items = [shot('p1', { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' })];
    const el = mountUi(
      MemoryPlayer,
      propsFor(items, new Map([['p1', { redact: [BLUR], redact_pending: false }]]), 1),
    );
    expect(boxes(el)).toHaveLength(1);
    expect(el.querySelector('[data-testid="redact-picture"]')).not.toBeNull();
    expect(pending(el)).toBeNull();
  });

  it('draws the served blur over a panned photo through the picture transform', () => {
    const items = [
      shot('p1', { from: [0, 0, 0.5, 0.5], to: [0.5, 0.5, 1, 1], kind: 'pan' }),
    ];
    const el = mountUi(
      MemoryPlayer,
      propsFor(items, new Map([['p1', { redact: [BLUR], redact_pending: false }]])),
    );
    expect(boxes(el)).toHaveLength(1);
    const img = el.querySelector<HTMLElement>('img[data-fit="crop"]')!;
    const holder = boxes(el)[0]!.parentElement!;
    expect(holder.style.transform).toBe(img.style.transform);
  });

  it('covers a photo whose boxes are pending and a photo nobody described', () => {
    const items = [shot('p1', { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' })];
    const waiting = mountUi(
      MemoryPlayer,
      propsFor(items, new Map([['p1', { redact: [], redact_pending: true }]])),
    );
    expect(pending(waiting)).not.toBeNull();
    const unknown = mountUi(MemoryPlayer, propsFor(items, new Map()));
    expect(pending(unknown)).not.toBeNull();
  });

  it('draws nothing for a photo with nothing to cover', () => {
    const items = [shot('p1', { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' })];
    const el = mountUi(
      MemoryPlayer,
      propsFor(items, new Map([['p1', { redact: [], redact_pending: false }]])),
    );
    expect(boxes(el)).toHaveLength(0);
    expect(pending(el)).toBeNull();
  });
});
