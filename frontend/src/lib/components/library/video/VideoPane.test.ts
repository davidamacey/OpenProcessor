/**
 * The viewer's video pane: loading, failed with retry, the player with its served poster and
 * tracks, the analysis words, the moments only when a search opened it, the people, and the map
 * link only for a video with a track.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoAnalysis, VideoDetail } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import VideoPane from './VideoPane.svelte';

const opened = vi.hoisted(() => vi.fn());
vi.mock('./openAnalyseWith', () => ({
  ANALYSE_WITH_LABEL: 'Analyze videos again with...',
  openAnalyseWith: opened,
}));

const api = vi.hoisted(() => ({
  getVideo: vi.fn(),
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getVideoMoments: vi.fn(),
  getVideoPeople: vi.fn(),
  getVideoPlates: vi.fn(),
  getVideoRedaction: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => api);
const jobs = vi.hoisted(() => ({ getJob: vi.fn() }));
vi.mock('$lib/api_jobs', () => jobs);

const detail = (over: Partial<VideoDetail> = {}): VideoDetail => ({
  image_id: 'i1',
  file_name: 'beach.mp4',
  folder: 'Trips',
  taken_local: null,
  start_utc: null,
  duration_s: 62,
  start_offset_s: null,
  width: 1920,
  height: 1080,
  rotation_deg: 0,
  frame_rate: 30,
  bitrate_bps: 1,
  codec_label: null,
  file_path: '/curation/projects/p/library/videos/i1/file',
  probe_types: [],
  has_track: false,
  track_id: null,
  analysis: null,
  analysed_with: null,
  poster_url: '/curation/projects/p/images/i1/thumbnail',
  storyboard_url: '/curation/projects/p/library/videos/i1/storyboard.vtt',
  captions: [],
  trim: null,
  highlight: null,
  objects: [],
  transcript: { state: 'none', words: '' },
  ...over,
});
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`);

const analysis = (
  state: string,
  progress: number | null = null,
  words = `Served: ${state}.`,
): VideoAnalysis => ({
  state,
  words,
  progress,
  windows_done: 0,
  windows_total: null,
  refusal: null,
  analysed_at: null,
  eta_words: null,
  poster_t_s: null,
});
const job = (status: string, error_message: string | null = null) => ({
  id: 'j1',
  status,
  error_message,
});
const started = { id: 'j1', kind_label: 'Video analysis', videos: 1 };

beforeEach(() => {
  opened.mockReset();
  jobs.getJob.mockReset();
  for (const fn of Object.values(api)) fn.mockReset();
  api.getPlayback.mockResolvedValue({
    mode: 'none',
    state: 'unavailable',
    media: null,
    url: null,
    mime: null,
    ready_s: null,
    duration_s: null,
    retry_after_s: null,
    can_retry: false,
    note: 'This video cannot be played here.',
  });
  api.getVideoRedaction.mockResolvedValue({
    interval_s: 2,
    spans: [],
    pending: false,
    next_from_s: null,
  });
  api.getVideoPeople.mockResolvedValue({ image_id: 'i1', people: [], note: '' });
  api.getVideoPlates.mockResolvedValue({ tracks: [] });
  api.getVideoMoments.mockResolvedValue({
    image_id: 'i1',
    q: 'x',
    moments: [],
    note: 'None.',
  });
});

describe('VideoPane', () => {
  // The first mount of the real player can take over 5 s on a loaded test host.
  it('shows a skeleton of the player while the video is read, then the player', async () => {
    api.getVideo.mockResolvedValue(detail());
    const el = mountUi(VideoPane, { imageId: 'i1' });
    expect(q(el, 'video-pane-loading')).not.toBeNull();
    await vi.waitFor(() => expect(q(el, 'video-player')).not.toBeNull());
    expect(api.getVideo.mock.calls[0]![0]).toBe('i1');
    expect(q(el, 'video-pane-loading')).toBeNull();
  }, 20_000);

  it('shows the failure with a retry that reads the video again', async () => {
    api.getVideo.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(el.textContent).toContain('This video did not load'));
    api.getVideo.mockResolvedValue(detail());
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await vi.waitFor(() => expect(q(el, 'video-player')).not.toBeNull());
  });

  it('says the served analysis words while the video is analyzed', async () => {
    api.getVideo.mockResolvedValue(
      detail({
        analysis: {
          state: 'analysing',
          words: 'Analyzing this video.',
          progress: 0.5,
          windows_done: 1,
          windows_total: 2,
          eta_words: null,
          poster_t_s: null,
          refusal: null,
          analysed_at: null,
        },
      }),
    );
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() =>
      expect(q(el, 'video-analysis-words')!.textContent).toBe('Analyzing this video.'),
    );
  });

  it('lists the plates read in the video under the player', async () => {
    api.getVideo.mockResolvedValue(detail());
    api.getVideoPlates.mockResolvedValue({
      tracks: [
        {
          track_no: 1,
          class_name: 'truck',
          start_s: 5,
          end_s: 9,
          reading: {
            text: 'AB-123-CD',
            tier: 'confident',
            agreement: 'agree',
            texts: null,
            reader: null,
          },
          still_url: null,
          box: [0.1, 0.1, 0.2, 0.2],
        },
      ],
    });
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(el, 'video-plates')).not.toBeNull());
    expect(api.getVideoPlates.mock.calls[0]![0]).toBe('i1');
    expect(q(el, 'video-plates')!.textContent).toContain('AB-123-CD');
  });

  it('lists the moments only for the words of a search', async () => {
    api.getVideo.mockResolvedValue(detail());
    const plain = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(plain, 'video-player')).not.toBeNull());
    expect(q(plain, 'video-moments')).toBeNull();
    const searched = mountUi(VideoPane, { imageId: 'i1', q: 'kids on the beach' });
    await vi.waitFor(() => expect(q(searched, 'video-moments')).not.toBeNull());
    expect(api.getVideoMoments.mock.calls[0]!.slice(0, 2)).toEqual([
      'i1',
      'kids on the beach',
    ]);
  });

  it('links to the map page only for a video with a track', async () => {
    api.getVideo.mockResolvedValue(detail({ has_track: true, track_id: 't1' }));
    const mapped = mountUi(VideoPane, { imageId: 'i 1' });
    await vi.waitFor(() => expect(q(mapped, 'video-on-map-link')).not.toBeNull());
    expect(q(mapped, 'video-on-map-link')!.getAttribute('href')).toContain(
      '/library/videos/i%201',
    );
    api.getVideo.mockResolvedValue(detail());
    const plain = mountUi(VideoPane, { imageId: 'i2' });
    await vi.waitFor(() => expect(q(plain, 'video-player')).not.toBeNull());
    expect(q(plain, 'video-on-map-link')).toBeNull();
  });

  it('shows what the stored analysis ran, in the served words, and the served note', async () => {
    api.getVideo.mockResolvedValue(
      detail({
        analysed_with: {
          stages: ['Objects', 'Text in pictures'],
          detector: 'yolo26_small_trt',
          sample_every_s: 2,
          keep_stills: true,
          differs_from_library: true,
          note: 'Served: analyzed before choices were recorded.',
        },
      }),
    );
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(el, 'video-analysed-with')).not.toBeNull());
    const line = q(el, 'video-analysed-with-line')!.textContent!;
    expect(line).toContain('Objects, Text in pictures');
    expect(line).toContain('yolo26_small_trt');
    expect(line).toContain('stills kept');
    expect(q(el, 'video-analysed-differs')).not.toBeNull();
    expect(q(el, 'video-analysed-note')!.textContent).toContain(
      'Served: analyzed before',
    );
  });

  it('shows no analysed-with line for a video not analyzed yet', async () => {
    api.getVideo.mockResolvedValue(detail());
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(el, 'video-player')).not.toBeNull());
    expect(q(el, 'video-analysed-with')).toBeNull();
  });

  it('opens Analyze again with on this video and reads it again once a run started', async () => {
    api.getVideo.mockResolvedValue(detail());
    jobs.getJob.mockResolvedValue(job('running'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(el, 'video-analyse-with')).not.toBeNull());
    (q(el, 'video-analyse-with') as HTMLElement).click();
    expect(opened).toHaveBeenCalledWith(
      { image_ids: ['i1'], filter: null, buckets: null },
      expect.any(Function),
    );
    api.getVideo.mockResolvedValue(detail({ analysis: analysis('waiting') }));
    opened.mock.calls[0]![1](started);
    await vi.waitFor(() => expect(q(el, 'video-analysis')).not.toBeNull());
    expect(q(el, 'video-player')).not.toBeNull();
  });
});

describe('VideoPane while the video is analyzed', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
  const bar = (el: HTMLElement) =>
    q(el, 'video-analysis-progress')?.getAttribute('aria-valuenow');

  it('moves the bar, then reads the panels again without remounting the player', async () => {
    api.getVideo.mockResolvedValue(detail({ analysis: analysis('analysing', 0.12) }));
    api.getVideoRedaction.mockResolvedValue({
      interval_s: 2,
      spans: [],
      pending: true,
      next_from_s: null,
    });
    const el = mountUi(VideoPane, { imageId: 'i1', q: 'kids' });
    await tick(100);
    expect(bar(el)).toBe('12');
    const player = q(el, 'video-player');
    expect(q(el, 'redaction-pending')).not.toBeNull();

    api.getVideo.mockResolvedValue(detail({ analysis: analysis('analysing', 0.6) }));
    await tick(5000);
    expect(bar(el)).toBe('60');
    expect(api.getVideoPeople).toHaveBeenCalledTimes(1);

    api.getVideo.mockResolvedValue(detail({ analysis: analysis('done', 1) }));
    api.getVideoPeople.mockResolvedValue({
      image_id: 'i1',
      people: [],
      note: 'Served: no one.',
    });
    api.getVideoRedaction.mockResolvedValue({
      interval_s: 2,
      spans: [],
      pending: false,
      next_from_s: null,
    });
    await tick(5000);
    expect(q(el, 'video-analysis')).toBeNull();
    expect(api.getVideoPeople).toHaveBeenCalledTimes(2);
    expect(api.getVideoPlates).toHaveBeenCalledTimes(2);
    expect(api.getVideoMoments).toHaveBeenCalledTimes(2);
    expect(el.textContent).toContain('Served: no one.');
    expect(q(el, 'redaction-pending')).toBeNull();
    expect(q(el, 'video-player')).toBe(player);
    expect(api.getPlayback).toHaveBeenCalledTimes(1);

    const reads = api.getVideo.mock.calls.length;
    await tick(60_000);
    expect(api.getVideo).toHaveBeenCalledTimes(reads);
  });

  it('follows the job of Analyze again while the old result still reads as done', async () => {
    api.getVideo.mockResolvedValue(detail({ analysis: analysis('done', 1) }));
    jobs.getJob.mockResolvedValue(job('queued'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await tick(100);
    (q(el, 'video-analyse-with') as HTMLElement).click();
    opened.mock.calls[0]![1](started);
    await tick(100);
    expect(jobs.getJob.mock.calls[0]![0]).toBe('j1');
    expect(q(el, 'video-analysis-run')!.textContent).toContain(
      'Video analysis: waiting to start',
    );
    jobs.getJob.mockResolvedValue(job('running'));
    await tick(5000);
    expect(q(el, 'video-analysis-run')!.textContent).toContain('Video analysis: running');
    expect(api.getVideoPeople).toHaveBeenCalledTimes(1);

    jobs.getJob.mockResolvedValue(job('completed'));
    await tick(5000);
    expect(q(el, 'video-analysis-run')).toBeNull();
    expect(api.getVideoPeople).toHaveBeenCalledTimes(2);
  });

  it('says why a run of Analyze again failed', async () => {
    api.getVideo.mockResolvedValue(detail({ analysis: analysis('done', 1) }));
    jobs.getJob.mockResolvedValue(job('failed', 'Served: the engine stopped.'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await tick(100);
    (q(el, 'video-analyse-with') as HTMLElement).click();
    opened.mock.calls[0]![1](started);
    await tick(100);
    expect(q(el, 'video-analysis-problem')!.textContent).toContain(
      'Served: the engine stopped.',
    );
    expect(q(el, 'video-analysis-run')).toBeNull();
  });

  it('says that the progress could not be read, and reads again on Retry', async () => {
    api.getVideo.mockResolvedValueOnce(detail({ analysis: analysis('analysing', 0.12) }));
    api.getVideo.mockRejectedValue(new Error('boom'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await tick(30_000);
    expect(q(el, 'video-analysis-problem')!.textContent).toContain(
      'progress could not be read',
    );
    expect(q(el, 'video-player')).not.toBeNull();
    api.getVideo.mockResolvedValue(detail({ analysis: analysis('analysing', 0.7) }));
    q(el, 'video-analysis-problem')!.querySelector('button')!.click();
    await tick(100);
    expect(q(el, 'video-analysis-problem')).toBeNull();
    expect(bar(el)).toBe('70');
  });
});
