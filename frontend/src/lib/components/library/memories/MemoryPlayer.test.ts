import { beforeEach, describe, expect, it, vi } from 'vitest';
import { tick } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import MemoryPlayer from './MemoryPlayer.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('./clipSources', () => ({
  clipSources: vi.fn().mockResolvedValue({ v1: '/v1/file.mp4' }),
}));

const timeline = {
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
      motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1] },
      chapter_title: null,
      caption: null,
    },
  ],
};

describe('MemoryPlayer', () => {
  it("Play preview on the stage is a plain button: Make video is the page's one filled act", () => {
    const el = mountUi(MemoryPlayer, {
      timeline,
      previewUrls: {},
      aspects: new Map(),
      alts: new Map(),
      musicLabel: null,
    });
    const start = el.querySelector('[data-testid="player-start"]')!;
    expect(start.textContent).toContain('Play preview');
    expect(el.querySelector('.btn-primary')).toBeNull();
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
    aspects: new Map(),
    alts: new Map(),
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
    await tick();
    await Promise.resolve();
    expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
    await seekTo(el, 5);
    const clip = el.querySelector<HTMLVideoElement>('[data-testid="stage-clip"]')!;
    expect(clip.getAttribute('src')).toBe('/v1/file.mp4');
    expect(clip.currentTime).toBeCloseTo(12);
    expect(clip.muted).toBe(false);
    await seekTo(el, 8);
    expect(el.querySelector('[data-testid="stage-clip"]')).toBeNull();
  });

  it('plays and pauses the clip with the slideshow', async () => {
    const el = mountUi(MemoryPlayer, props);
    await tick();
    await Promise.resolve();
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
