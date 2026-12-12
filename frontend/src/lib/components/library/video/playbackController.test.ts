import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  PlaybackPlan,
  PlaybackQuery,
  ProbeType,
  VideoDetail,
} from '$contracts/ts/libraryWire';
import {
  PlaybackController,
  probeSupport,
  type PlaybackApi,
  type ProbeEnv,
} from './playbackController.svelte';

const probe = (over: Partial<ProbeType> & { key: string }): ProbeType => ({
  mime: `video/mp4; codecs="${over.key}"`,
  alt_mime: null,
  decoding_type: 'file',
  video: null,
  audio: null,
  ...over,
});

const withVideo = (key: string): ProbeType =>
  probe({
    key,
    video: {
      content_type: 'video/mp4; codecs="hvc1.2.4.L153.B0"',
      width: 3840,
      height: 2160,
      bitrate: 40_000_000,
      framerate: 29.97,
      transfer_function: 'hlg',
    },
    audio: { content_type: 'audio/mp4; codecs="mp4a.40.2"' },
  });

const env = (over: Partial<ProbeEnv> = {}): ProbeEnv => ({
  decodingInfo: undefined,
  canPlayType: () => '',
  isTypeSupported: () => false,
  ...over,
});

const detail = (over: Partial<VideoDetail> = {}): VideoDetail => ({
  image_id: 'v1',
  file_name: 'walk.mp4',
  folder: 'Trips',
  taken_local: null,
  start_utc: null,
  duration_s: 100,
  start_offset_s: null,
  width: 1920,
  height: 1080,
  rotation_deg: 0,
  frame_rate: 30,
  bitrate_bps: 1,
  codec_label: null,
  file_path: '/curation/projects/p/library/videos/v1/file',
  probe_types: [probe({ key: 'original' })],
  has_track: true,
  track_id: 't1',
  analysis: null,
  analysed_with: null,
  poster_url: null,
  storyboard_url: null,
  captions: [],
  trim: null,
  highlight: null,
  objects: [],
  transcript: { state: 'none', words: '' },
  ...over,
});

const plan = (over: Partial<PlaybackPlan> = {}): PlaybackPlan => ({
  mode: 'direct',
  state: 'ready',
  media: 'video',
  url: '/curation/projects/p/library/videos/v1/file',
  mime: 'video/mp4',
  ready_s: null,
  duration_s: 100,
  retry_after_s: null,
  can_retry: false,
  note: '',
  ...over,
});

interface Rig {
  get: ReturnType<typeof vi.fn<PlaybackApi['get']>>;
  post: ReturnType<typeof vi.fn<PlaybackApi['post']>>;
  reload: ReturnType<typeof vi.fn<() => void>>;
}

function rig(plans: PlaybackPlan[], postPlans: PlaybackPlan[] = []): Rig {
  const get = vi.fn<PlaybackApi['get']>();
  const post = vi.fn<PlaybackApi['post']>();
  for (const p of plans) get.mockResolvedValueOnce(p);
  for (const p of postPlans) post.mockResolvedValueOnce(p);
  return { get, post, reload: vi.fn<() => void>() };
}

function make(
  r: Rig,
  video: VideoDetail = detail(),
  probeEnv: ProbeEnv = env({ canPlayType: () => 'probably' }),
): PlaybackController {
  return new PlaybackController({
    video,
    imageId: 'v1',
    api: { get: r.get, post: r.post },
    env: probeEnv,
    player: () => ({ reload: r.reload }),
  });
}

const askedWith = (r: Rig, n: number): PlaybackQuery => r.get.mock.calls[n]![1];

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe('probeSupport', () => {
  it('asks Media Capabilities with the served video and audio, and does not call canPlayType', async () => {
    const decodingInfo = vi.fn().mockResolvedValue({ supported: true });
    const canPlayType = vi.fn(() => '');
    const got = await probeSupport(
      [withVideo('original')],
      env({ decodingInfo, canPlayType }),
    );
    expect(got).toEqual(['original']);
    expect(canPlayType).not.toHaveBeenCalled();
    expect(decodingInfo).toHaveBeenCalledWith({
      type: 'file',
      video: {
        contentType: 'video/mp4; codecs="hvc1.2.4.L153.B0"',
        width: 3840,
        height: 2160,
        bitrate: 40_000_000,
        framerate: 29.97,
        transferFunction: 'hlg',
      },
      audio: { contentType: 'audio/mp4; codecs="mp4a.40.2"' },
    });
  });

  it('leaves out a key Media Capabilities says no to', async () => {
    const decodingInfo = vi.fn().mockResolvedValue({ supported: false });
    expect(await probeSupport([withVideo('original')], env({ decodingInfo }))).toEqual(
      [],
    );
  });

  it('uses canPlayType when the served probe has no video, and probably or maybe is yes', async () => {
    const canPlayType = vi.fn((mime: string) =>
      mime.includes('"remux"') ? 'maybe' : mime.includes('"original"') ? '' : 'probably',
    );
    const decodingInfo = vi.fn().mockResolvedValue({ supported: true });
    const got = await probeSupport(
      [probe({ key: 'original' }), probe({ key: 'remux' })],
      env({ decodingInfo, canPlayType }),
    );
    expect(got).toEqual(['remux']);
    expect(decodingInfo).not.toHaveBeenCalled();
  });

  it('falls back to canPlayType when Media Capabilities is absent or refuses the configuration', async () => {
    const canPlayType = vi.fn(() => 'probably');
    expect(await probeSupport([withVideo('original')], env({ canPlayType }))).toEqual([
      'original',
    ]);
    const decodingInfo = vi.fn().mockRejectedValue(new TypeError('bad configuration'));
    expect(
      await probeSupport([withVideo('original')], env({ decodingInfo, canPlayType })),
    ).toEqual(['original']);
  });

  it('counts transcode as yes through the HLS mime alone, with no Media Source', async () => {
    const canPlayType = vi.fn((mime: string) =>
      mime === 'application/vnd.apple.mpegurl' ? 'maybe' : '',
    );
    const transcode = probe({
      key: 'transcode',
      mime: 'video/mp4; codecs="avc1.640028"',
      alt_mime: 'application/vnd.apple.mpegurl',
      decoding_type: 'media-source',
    });
    expect(await probeSupport([transcode], env({ canPlayType }))).toEqual(['transcode']);
    expect(await probeSupport([transcode], env({ isTypeSupported: () => true }))).toEqual(
      ['transcode'],
    );
    expect(await probeSupport([transcode], env())).toEqual([]);
  });
});

describe('PlaybackController', () => {
  it('sends the probes as answered, and the plan picks the media element and the address', async () => {
    const r = rig([plan({ mode: 'direct', media: 'video' })]);
    const video = detail({
      probe_types: [probe({ key: 'original' }), probe({ key: 'remux' })],
    });
    const c = make(
      r,
      video,
      env({ canPlayType: (m) => (m.includes('remux') ? '' : 'probably') }),
    );
    await c.start();
    expect(askedWith(r, 0)).toEqual({ supported: ['original'], failed: [] });
    expect(c.media).toBe('video');
    expect(c.src).toBe('/curation/projects/p/library/videos/v1/file');
    expect(c.clampTo).toBeNull();
  });

  it('mounts hls for a transcode plan', async () => {
    const r = rig([
      plan({
        mode: 'transcode',
        state: 'preparing',
        media: 'hls',
        ready_s: 12,
        retry_after_s: 2,
        url: '/h/index.m3u8',
      }),
    ]);
    const c = make(r);
    await c.start();
    expect(c.media).toBe('hls');
    expect(c.src).toBe('/h/index.m3u8');
    expect(c.clampTo).toBe(12);
    c.destroy();
  });

  it('waits for the first ready part before a transcode plays', async () => {
    const r = rig([
      plan({
        mode: 'transcode',
        state: 'preparing',
        media: 'hls',
        ready_s: 0,
        retry_after_s: 2,
        url: '/h/index.m3u8',
        note: 'Preparing this video for your browser',
      }),
    ]);
    const c = make(r);
    await c.start();
    expect(c.src).toBeNull();
    expect(c.note).toBe('Preparing this video for your browser');
    c.destroy();
  });

  it('adds original to failed once on a direct error and asks again', async () => {
    const r = rig([plan(), plan({ mode: 'remux', state: 'ready', url: '/r' })]);
    const c = make(r);
    await c.start();
    c.onfailed();
    c.onfailed();
    await vi.advanceTimersByTimeAsync(0);
    expect(r.get).toHaveBeenCalledTimes(2);
    expect(askedWith(r, 1).failed).toEqual(['original']);
  });

  it('adds original to failed when the picture is 0 wide though the served width is above 0', async () => {
    const r = rig([plan(), plan({ mode: 'remux', state: 'ready', url: '/r' })]);
    const c = make(r);
    await c.start();
    c.onmetadata({ duration: 100, videoWidth: 0 });
    await vi.advanceTimersByTimeAsync(0);
    expect(askedWith(r, 1).failed).toEqual(['original']);
  });

  it('does not call a 0 wide picture a failure when the served width is unknown', async () => {
    const r = rig([plan()]);
    const c = make(r, detail({ width: null }));
    await c.start();
    c.onmetadata({ duration: 100, videoWidth: 0 });
    await vi.advanceTimersByTimeAsync(0);
    expect(r.get).toHaveBeenCalledTimes(1);
  });

  it('follows the next plan after a remux fails, adding remux to failed', async () => {
    const r = rig(
      [
        plan({ mode: 'remux', state: 'ready', url: '/r' }),
        plan({
          mode: 'transcode',
          state: 'not_started',
          media: 'hls',
          url: '/h/index.m3u8',
        }),
      ],
      [
        plan({ mode: 'remux', state: 'ready', url: '/r' }),
        plan({
          mode: 'transcode',
          state: 'preparing',
          media: 'hls',
          ready_s: 0,
          retry_after_s: 2,
          url: '/h/index.m3u8',
        }),
      ],
    );
    const c = make(r);
    await c.start();
    c.onfailed();
    await vi.advanceTimersByTimeAsync(0);
    expect(askedWith(r, 1).failed).toEqual(['remux']);
    expect(c.plan?.mode).toBe('transcode');
    expect(r.post).toHaveBeenCalledWith('v1', { mode: 'remux' }, expect.anything());
    expect(r.post).toHaveBeenCalledWith('v1', { mode: 'transcode' }, expect.anything());
    c.destroy();
  });

  it('posts for not_started and for ready, never for direct, and not again for the same mode', async () => {
    const direct = rig([plan()]);
    await make(direct).start();
    expect(direct.post).not.toHaveBeenCalled();

    const fresh = rig(
      [plan({ mode: 'remux', state: 'not_started', url: null, media: null })],
      [plan({ mode: 'remux', state: 'not_started', url: null, media: null })],
    );
    await make(fresh).start();
    expect(fresh.post).toHaveBeenCalledTimes(1);
    expect(fresh.post).toHaveBeenCalledWith('v1', { mode: 'remux' }, expect.anything());

    const ready = rig(
      [plan({ mode: 'remux', state: 'ready', url: '/r' })],
      [plan({ mode: 'remux', state: 'ready', url: '/r' })],
    );
    await make(ready).start();
    expect(ready.post).toHaveBeenCalledTimes(1);
  });

  it('posts for a failed version only after the served retry is pressed', async () => {
    const failed = plan({
      mode: 'remux',
      state: 'failed',
      can_retry: true,
      url: null,
      media: null,
      note: 'The conversion stopped',
    });
    const r = rig(
      [failed],
      [
        plan({
          mode: 'remux',
          state: 'preparing',
          retry_after_s: 2,
          url: null,
          media: null,
        }),
      ],
    );
    const c = make(r);
    await c.start();
    expect(r.post).not.toHaveBeenCalled();
    expect(c.canRetry).toBe(true);
    c.retry();
    await vi.advanceTimersByTimeAsync(0);
    expect(r.post).toHaveBeenCalledWith('v1', { mode: 'remux' }, expect.anything());
    c.destroy();
  });

  it('offers no retry for a failed version the server does not allow again', async () => {
    const r = rig([
      plan({ mode: 'remux', state: 'failed', can_retry: false, url: null, media: null }),
    ]);
    const c = make(r);
    await c.start();
    expect(c.canRetry).toBe(false);
    c.retry();
    await vi.advanceTimersByTimeAsync(0);
    expect(r.post).not.toHaveBeenCalled();
  });

  it('polls every served interval while preparing, until it is ready', async () => {
    const preparing = plan({
      mode: 'remux',
      state: 'preparing',
      retry_after_s: 3,
      url: null,
      media: null,
    });
    const ready = plan({ mode: 'remux', state: 'ready', url: '/r' });
    const r = rig([preparing, preparing, ready], [ready]);
    const c = make(r);
    await c.start();
    expect(r.get).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2999);
    expect(r.get).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(r.get).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(3000);
    expect(r.get).toHaveBeenCalledTimes(3);
    expect(c.src).toBe('/r');
    await vi.advanceTimersByTimeAsync(30_000);
    expect(r.get).toHaveBeenCalledTimes(3);
  });

  it('stops polling when the page is left', async () => {
    const preparing = plan({
      mode: 'remux',
      state: 'preparing',
      retry_after_s: 2,
      url: null,
      media: null,
    });
    const r = rig([preparing, preparing, preparing]);
    const c = make(r);
    await c.start();
    c.destroy();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(r.get).toHaveBeenCalledTimes(1);
  });

  it('stops polling after three times the duration, with the served sentence', async () => {
    const preparing = plan({
      mode: 'remux',
      state: 'preparing',
      retry_after_s: 2,
      duration_s: 10,
      url: null,
      media: null,
      note: 'Preparing this video: 0:05 of 0:10 ready',
    });
    const r = rig([]);
    r.get.mockResolvedValue(preparing);
    const c = make(r);
    await c.start();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(c.timedOut).toBe(true);
    expect(c.note).toBe('Preparing this video: 0:05 of 0:10 ready');
    const calls = r.get.mock.calls.length;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(r.get.mock.calls.length).toBe(calls);
    expect(calls).toBeLessThanOrEqual(16);
  });

  it('never polls longer than 30 minutes', async () => {
    const preparing = plan({
      mode: 'remux',
      state: 'preparing',
      retry_after_s: 60,
      duration_s: 7200,
      url: null,
      media: null,
    });
    const r = rig([]);
    r.get.mockResolvedValue(preparing);
    const c = make(r);
    await c.start();
    await vi.advanceTimersByTimeAsync(31 * 60_000);
    expect(c.timedOut).toBe(true);
  });

  it('reloads a transcode that is still preparing after a fatal error, once per 30 seconds', async () => {
    const preparing = plan({
      mode: 'transcode',
      state: 'preparing',
      media: 'hls',
      ready_s: 20,
      retry_after_s: 2,
      url: '/h/index.m3u8',
    });
    const r = rig([]);
    r.get.mockResolvedValue(preparing);
    const c = make(r);
    await c.start();
    c.onfailed();
    c.onfailed();
    expect(r.reload).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(29_000);
    c.onfailed();
    expect(r.reload).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1000);
    c.onfailed();
    expect(r.reload).toHaveBeenCalledTimes(2);
    expect(askedWith(r, 0).failed).toEqual([]);
    c.destroy();
  });

  it('shows a failed request with its error and asks again on retry', async () => {
    const r = rig([]);
    r.get.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(plan());
    const c = make(r);
    await c.start();
    expect(c.status).toBe('failed');
    expect(String(c.error)).toContain('offline');
    c.retry();
    await vi.advanceTimersByTimeAsync(0);
    expect(c.status).toBe('ready');
    expect(c.src).not.toBeNull();
  });
});
