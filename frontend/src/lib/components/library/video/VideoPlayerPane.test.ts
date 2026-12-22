/**
 * The video player with its served blur and cover: the player gets a source only once every span
 * is read, the spans are drawn at the playhead, and the video stays covered while the boxes are
 * pending, the read failed, or the player has not yet said where it is.
 */
import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { RedactSpan, VideoDetail } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getVideoRedaction: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => api);

// The Video.js elements are not under test: the player is a recorder of what the pane hands it.
const players = vi.hoisted(() => ({ props: [] as Array<Record<string, unknown>> }));
vi.mock('$components/ui/VideoPlayer.svelte', () => ({
  default: function VideoPlayer(_anchor: unknown, props: Record<string, unknown>) {
    players.props.push(props);
    return { seek: vi.fn(), play: vi.fn(), pause: vi.fn() };
  },
}));
import VideoPlayerPane from './VideoPlayerPane.svelte';

const video = {
  image_id: 'i1',
  file_name: 'beach.mp4',
  duration_s: 60,
  probe_types: [],
  captions: [],
} as unknown as VideoDetail;
const span = (style: string, t0_s: number, t1_s: number): RedactSpan => ({
  kind: 'face',
  style,
  t0_s,
  t1_s,
  box: [0.1, 0.1, 0.3, 0.4],
});
const redaction = (over = {}) => ({
  interval_s: 2,
  spans: [],
  pending: false,
  next_from_s: null,
  ...over,
});
const settle = async () => {
  for (let i = 0; i < 6; i++) await Promise.resolve();
  flushSync();
};
const tick = (t: number) => {
  (players.props.at(-1)!.ontime as (t: number) => void)(t);
  flushSync();
};
const drawn = (el: HTMLElement) =>
  [...el.querySelectorAll<HTMLElement>('[data-testid=redact-box]')].map(
    (e) => e.dataset.style,
  );

beforeEach(() => {
  players.props.length = 0;
  for (const fn of Object.values(api)) fn.mockReset();
  api.getPlayback.mockResolvedValue({
    mode: 'direct',
    state: 'ready',
    media: 'video',
    url: '/curation/projects/p/library/videos/i1/file',
    mime: 'video/mp4',
    ready_s: null,
    duration_s: 60,
    retry_after_s: null,
    can_retry: false,
    note: '',
  });
  api.getVideoRedaction.mockResolvedValue(redaction());
});

const mountPane = () => mountUi(VideoPlayerPane, { video, imageId: 'i1' });

describe('VideoPlayerPane redaction', () => {
  it('gives the player no source until the spans are read, then gives it', async () => {
    let release!: (v: unknown) => void;
    api.getVideoRedaction.mockReturnValue(new Promise((r) => (release = r)));
    mountPane();
    await settle();
    expect(players.props.at(-1)!.src).toBeNull();
    release(redaction());
    await settle();
    expect(players.props.at(-1)!.src).toContain('/videos/i1/file');
  });

  it('draws a span only while the playhead is inside it', async () => {
    api.getVideoRedaction.mockResolvedValue(
      redaction({ spans: [span('blur', 2, 4), span('cover', 8, 10)] }),
    );
    const el = mountPane();
    await settle();
    tick(1);
    expect(drawn(el)).toEqual([]);
    tick(3);
    expect(drawn(el)).toEqual(['blur']);
    tick(9);
    expect(drawn(el)).toEqual(['cover']);
    tick(12);
    expect(drawn(el)).toEqual([]);
  });

  it('covers the poster of a video with spans until the player has said where it is', async () => {
    api.getVideoRedaction.mockResolvedValue(redaction({ spans: [span('blur', 2, 4)] }));
    const el = mountPane();
    await settle();
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
    tick(0);
    expect(el.querySelector('[data-testid=redact-pending]')).toBeNull();
  });

  it('draws no cover for a video with nothing to cover', async () => {
    const el = mountPane();
    await settle();
    expect(el.querySelector('[data-testid=redact-pending]')).toBeNull();
    expect(players.props.at(-1)!.src).not.toBeNull();
  });

  it('keeps the video covered and unplayable while the server says it is pending, and reads again on request', async () => {
    api.getVideoRedaction.mockResolvedValueOnce(redaction({ pending: true }));
    const el = mountPane();
    await settle();
    expect(players.props.at(-1)!.src).toBeNull();
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
    el.querySelector<HTMLButtonElement>(
      '[data-testid=redaction-pending] button',
    )!.click();
    await settle();
    expect(api.getVideoRedaction).toHaveBeenCalledTimes(2);
    expect(players.props.at(-1)!.src).not.toBeNull();
  });

  it('fails closed when the spans cannot be read: covered, no source, the retry reads again', async () => {
    api.getVideoRedaction.mockRejectedValueOnce(new Error('boom'));
    const el = mountPane();
    await settle();
    expect(players.props.at(-1)!.src).toBeNull();
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
    expect(el.textContent).toContain('boom');
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await settle();
    expect(players.props.at(-1)!.src).not.toBeNull();
  });
});

describe('VideoPlayerPane preparation that takes too long', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it('stops the spinner, says so and asks again on Retry', async () => {
    api.getPlayback.mockResolvedValue({
      mode: 'transcode',
      state: 'preparing',
      media: 'hls',
      url: null,
      mime: null,
      ready_s: 0,
      duration_s: 60,
      retry_after_s: 2,
      can_retry: false,
      note: 'Served: preparing.',
    });
    const el = mountPane();
    await vi.advanceTimersByTimeAsync(200_000);
    flushSync();
    const note = el.querySelector('[data-testid=playback-note]')!;
    expect(note.textContent).toContain('Served: preparing.');
    expect(note.textContent).toContain('no longer being checked');
    expect(note.querySelector('.animate-spin')).toBeNull();

    const asked = api.getPlayback.mock.calls.length;
    el.querySelector<HTMLElement>('[data-testid=playback-retry]')!.click();
    await vi.advanceTimersByTimeAsync(100);
    flushSync();
    expect(api.getPlayback.mock.calls.length).toBe(asked + 1);
    expect(note.textContent).not.toContain('no longer being checked');
  });
});
