import { describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { afterEach } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import VideoPlayer from './VideoPlayer.svelte';

interface Parts {
  root: HTMLElement;
  player: HTMLElement & { store: Record<string, unknown> };
  skin: HTMLElement;
  video: HTMLVideoElement;
}

/** Mounts the real Video.js elements under jsdom and waits for the player to attach. */
async function mountPlayer(props: Record<string, unknown>): Promise<Parts> {
  const root = mountUi(VideoPlayer, {
    src: null,
    media: 'video',
    label: 'Clip from the walk',
    ...props,
  });
  const player = root.querySelector('video-player') as Parts['player'];
  const video = root.querySelector('video') as HTMLVideoElement;
  await vi.waitFor(() => expect(player.store.target).toBeTruthy());
  flushSync();
  return { root, player, skin: root.querySelector('video-skin')!, video };
}

/** Gives the jsdom element what a loaded video has, and records every write of its playhead. */
function loadedVideo(video: HTMLVideoElement, duration = 100): number[] {
  const writes: number[] = [];
  let t = 0;
  Object.defineProperty(video, 'readyState', { value: 4, configurable: true });
  Object.defineProperty(video, 'duration', { value: duration, configurable: true });
  Object.defineProperty(video, 'currentTime', {
    configurable: true,
    get: () => t,
    set: (v: number) => {
      t = v;
      writes.push(v);
    },
  });
  return writes;
}

function setCurrentTime(video: HTMLVideoElement, t: number): void {
  Object.defineProperty(video, 'currentTime', { value: t, configurable: true });
}

const mounted: Array<{ instance: ReturnType<typeof mount>; target: HTMLElement }> = [];
afterEach(() => {
  while (mounted.length) {
    const { instance, target } = mounted.pop()!;
    unmount(instance);
    target.remove();
  }
});

describe('VideoPlayer', () => {
  it('pauses and releases the video when the player is destroyed', async () => {
    const target = document.createElement('div');
    document.body.append(target);
    const instance = mount(VideoPlayer, {
      target,
      props: { src: '/f', media: 'video', label: 'Clip' },
    });
    const video = target.querySelector('video')!;
    const pause = vi.spyOn(video, 'pause').mockImplementation(() => undefined);
    const load = vi.spyOn(video, 'load').mockImplementation(() => undefined);
    await vi.waitFor(() => expect(video.getAttribute('src')).toBe('/f'));
    await unmount(instance);
    target.remove();
    expect(pause).toHaveBeenCalled();
    expect(video.hasAttribute('src')).toBe(false);
    expect(load).toHaveBeenCalled();
  });

  it('names the player group with the label', async () => {
    const { skin } = await mountPlayer({});
    const group = skin.shadowRoot!.querySelector('media-container')!;
    expect(group.getAttribute('aria-label')).toBe('Clip from the walk');
  });

  it('sets the skin colors from the app tokens, white on the accent fill', async () => {
    const { skin } = await mountPlayer({});
    const style = (name: string) => skin.style.getPropertyValue(name);
    expect(style('--media-accent-color')).toBe('var(--color-accent-fill)');
    expect(style('--media-accent-text-color')).toBe('white');
    expect(style('--media-font-family')).toBe('var(--font-sans)');
    expect(style('--media-border-radius')).toBe('var(--radius-card)');
    expect(style('--media-scale-unit')).toBe('1rem');
  });

  it('applies the source only after the player has attached, and shows a skeleton until metadata', async () => {
    const root = mountUi(VideoPlayer, {
      src: '/curation/projects/p/library/videos/v1/file',
      media: 'video',
      label: 'Clip',
    });
    const video = root.querySelector('video')!;
    expect(video.getAttribute('src')).toBeNull();
    await vi.waitFor(() =>
      expect(video.getAttribute('src')).toBe(
        '/curation/projects/p/library/videos/v1/file',
      ),
    );
    expect(root.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
    video.dispatchEvent(new Event('loadedmetadata'));
    flushSync();
    expect(root.querySelector('[role="status"][aria-label="Loading"]')).toBeNull();
  });

  it('reports the duration and the picture width when metadata loads', async () => {
    const onmetadata = vi.fn();
    const { video } = await mountPlayer({ src: '/f', onmetadata });
    Object.defineProperty(video, 'duration', { value: 61.5, configurable: true });
    Object.defineProperty(video, 'videoWidth', { value: 1920, configurable: true });
    video.dispatchEvent(new Event('loadedmetadata'));
    expect(onmetadata).toHaveBeenCalledWith({ duration: 61.5, videoWidth: 1920 });
  });

  it('seeks through the player store, held at the ready part', async () => {
    const target = document.createElement('div');
    document.body.append(target);
    const instance = mount(VideoPlayer, {
      target,
      props: { src: null, media: 'video', label: 'Clip', clampTo: 30 },
    });
    mounted.push({ instance, target });
    flushSync();
    const player = target.querySelector('video-player') as Parts['player'];
    await vi.waitFor(() => expect(player.store.target).toBeTruthy());
    const writes = loadedVideo(target.querySelector('video')!);
    const handle = instance as unknown as { seek: (t: number) => Promise<number> };
    void handle.seek(12);
    void handle.seek(50);
    await vi.waitFor(() => expect(writes).toEqual([12, 30]));
  });

  it('follows the store for the playhead', async () => {
    const ontime = vi.fn();
    const { player, video } = await mountPlayer({ src: '/f', ontime });
    setCurrentTime(video, 7.25);
    video.dispatchEvent(new Event('seeked'));
    expect(ontime).toHaveBeenLastCalledWith(7.25);
    expect(player.store.target).toBeTruthy();
  });

  it('returns a seek past the part that is ready to that part', async () => {
    const ontime = vi.fn();
    const { video } = await mountPlayer({ src: '/f', clampTo: 30, ontime });
    const writes = loadedVideo(video);
    video.currentTime = 50;
    video.dispatchEvent(new Event('seeked'));
    await vi.waitFor(() => expect(writes).toEqual([50, 30]));
    expect(ontime).not.toHaveBeenCalledWith(50);
  });

  describe('a start the original file opens with (the start offset)', () => {
    /** The player with its served start and length, the element's metadata loaded with this duration, and the
     *  writes to its playhead. */
    async function loaded(
      props: Record<string, unknown>,
      elementDuration: number,
      before?: (video: HTMLVideoElement) => void,
    ) {
      const target = document.createElement('div');
      document.body.append(target);
      const instance = mount(VideoPlayer, {
        target,
        props: {
          src: '/f',
          media: 'video',
          label: 'Clip',
          startOffsetS: 0.5,
          durationS: 1.0,
          ...props,
        },
      });
      mounted.push({ instance, target });
      flushSync();
      const player = target.querySelector('video-player') as Parts['player'];
      await vi.waitFor(() => expect(player.store.target).toBeTruthy());
      const video = target.querySelector('video')!;
      const writes = loadedVideo(video, elementDuration);
      before?.(video);
      video.dispatchEvent(new Event('loadedmetadata'));
      const seek = (instance as unknown as { seek: (t: number) => Promise<number> }).seek;
      return { video, writes, seek };
    }

    it('adds the start to a time the element counts it in, and takes it off the time it reads', async () => {
      const ontime = vi.fn();
      const { video, writes, seek } = await loaded({ ontime }, 1.0);
      void seek(0.2);
      await vi.waitFor(() => expect(writes).toEqual([0.7]));
      setCurrentTime(video, 0.9);
      video.dispatchEvent(new Event('seeked'));
      expect(ontime).toHaveBeenLastCalledWith(0.4);
    });

    it('leaves a time alone for an element that starts at the first frame', async () => {
      const ontime = vi.fn();
      const { video, writes, seek } = await loaded({ ontime }, 0.5);
      void seek(0.2);
      await vi.waitFor(() => expect(writes).toEqual([0.2]));
      setCurrentTime(video, 0.3);
      video.dispatchEvent(new Event('seeked'));
      expect(ontime).toHaveBeenLastCalledWith(0.3);
    });

    /** Gives the element a text track whose cues were parsed from the stored files. */
    function withCues(video: HTMLVideoElement, times: Array<[number, number]>) {
      const cues = times.map(([startTime, endTime]) => ({ startTime, endTime }));
      Object.defineProperty(video, 'textTracks', {
        value: Object.assign([{ cues }], { addEventListener: () => undefined }),
        configurable: true,
      });
      return cues;
    }

    it('moves the storyboard and caption cues by the shift once the metadata is known', async () => {
      const { video } = await loaded({}, 1.0, (v) =>
        withCues(v, [
          [0, 2],
          [2, 4],
        ]),
      );
      const cues = (
        video.textTracks as unknown as Array<{
          cues: Array<{ startTime: number; endTime: number }>;
        }>
      )[0].cues;
      expect(cues.map((c) => [c.startTime, c.endTime])).toEqual([
        [0.5, 2.5],
        [2.5, 4.5],
      ]);
    });

    it('moves cues of a track that loads after the metadata', async () => {
      const { video } = await loaded({}, 1.0);
      const cues = withCues(video, [[1, 3]]);
      video.querySelector('track')?.dispatchEvent(new Event('load'));
      video.dispatchEvent(new Event('load'));
      expect(cues[0].startTime).toBe(1.5);
    });

    it('leaves the cues alone for an element that starts at the first frame', async () => {
      const { video } = await loaded({}, 0.5, (v) => withCues(v, [[0, 2]]));
      const cues = (
        video.textTracks as unknown as Array<{ cues: Array<{ startTime: number }> }>
      )[0].cues;
      expect(cues[0].startTime).toBe(0);
    });

    it('never reports a time before the first frame', async () => {
      const ontime = vi.fn();
      const { video } = await loaded({ ontime }, 1.0);
      setCurrentTime(video, 0.1);
      video.dispatchEvent(new Event('seeked'));
      expect(ontime).toHaveBeenLastCalledWith(0);
    });
  });

  it('reports a media error from the element', async () => {
    const onfailed = vi.fn();
    const { video } = await mountPlayer({ src: '/f', onfailed });
    Object.defineProperty(video, 'error', { value: { code: 4 }, configurable: true });
    video.dispatchEvent(new Event('error'));
    expect(onfailed).toHaveBeenCalledWith(4);
  });

  it('reads an error already on the element once after attach', async () => {
    const onfailed = vi.fn();
    Object.defineProperty(HTMLMediaElement.prototype, 'error', {
      configurable: true,
      get: () => ({ code: 3 }),
    });
    try {
      const { video } = await mountPlayer({ src: null, onfailed });
      expect(video.error).not.toBeNull();
      await vi.waitFor(() => expect(onfailed).toHaveBeenCalledWith(3));
      expect(onfailed).toHaveBeenCalledTimes(1);
    } finally {
      delete (HTMLMediaElement.prototype as { error?: unknown }).error;
    }
  });

  it('sizes its frame by the served display size, so a portrait clip is not letterboxed', async () => {
    const { root, skin } = await mountPlayer({ width: 360, height: 640 });
    expect(skin.style.aspectRatio.replace(/\s/g, '')).toBe('360/640');
    expect(skin.classList.contains('aspect-video')).toBe(false);
    // The frame is as tall as the viewport leaves room for, and no wider than that height allows.
    const frame = root.querySelector('[data-testid="video-player"]') as HTMLElement;
    // jsdom 31 folds the calc: (100dvh - 12rem) * 0.5625 is 56.25dvh - 6.75rem.
    expect(frame.style.maxWidth).toBe('max(16rem, 56.25dvh - 6.75rem)');
  });

  it('keeps 16:9 only while the size is not known', async () => {
    const unknown = await mountPlayer({});
    expect(unknown.skin.classList.contains('aspect-video')).toBe(true);
    expect(unknown.skin.style.aspectRatio).toBe('');
    const nulls = await mountPlayer({ width: null, height: null });
    expect(nulls.skin.classList.contains('aspect-video')).toBe(true);
  });

  it('mounts an HLS playlist through hlsjs-video as an on-demand stream', async () => {
    const root = mountUi(VideoPlayer, {
      src: '/hls/index.m3u8',
      media: 'hls',
      label: 'Clip',
    });
    const hls = root.querySelector('hlsjs-video')!;
    expect(hls.getAttribute('stream-type')).toBe('on-demand');
    expect(root.querySelector('video')).toBeNull();
    const player = root.querySelector('video-player') as Parts['player'];
    await vi.waitFor(() => expect(player.store.target).toBeTruthy());
    await vi.waitFor(() =>
      expect((hls as unknown as { src: string }).src).toContain('index.m3u8'),
    );
  });

  describe('poster, storyboard and captions', () => {
    const caption = (id: string, over: Record<string, unknown> = {}) => ({
      caption_id: id,
      source: 'sidecar',
      language: 'en',
      label: 'English',
      source_words: 'Subtitle file beside the video',
      cue_count: 3,
      url: `/curation/projects/p/library/videos/v1/captions/${id}.vtt`,
      ...over,
    });
    const STORYBOARD = '/curation/projects/p/library/videos/v1/storyboard.vtt';

    it('gives the served poster to the player, and none while it is not made', async () => {
      const made = await mountPlayer({
        poster: '/curation/projects/p/images/v1/thumbnail',
      });
      const posterOf = (p: Parts['player']) =>
        (p as unknown as { poster?: string }).poster ?? p.getAttribute('poster') ?? '';
      expect(posterOf(made.player)).toContain('/images/v1/thumbnail');
      const waiting = await mountPlayer({ poster: null });
      expect(posterOf(waiting.player)).toBe('');
    });

    it('adds the storyboard as the default metadata track labeled thumbnails', async () => {
      const { video } = await mountPlayer({ storyboard: STORYBOARD });
      await vi.waitFor(() => expect(video.querySelector('track')).not.toBeNull());
      const track = video.querySelector('track')!;
      expect(track.getAttribute('kind')).toBe('metadata');
      expect(track.getAttribute('label')).toBe('thumbnails');
      expect(track.hasAttribute('default')).toBe(true);
      expect(track.getAttribute('src')).toContain('/videos/v1/storyboard.vtt');
    });

    it('adds each served caption track with its label and language, none as default', async () => {
      const { video } = await mountPlayer({
        captions: [caption('c1'), caption('c2', { language: null, label: 'Commentary' })],
      });
      await vi.waitFor(() => expect(video.querySelectorAll('track').length).toBe(2));
      const [first, second] = [...video.querySelectorAll('track')];
      expect(first!.getAttribute('kind')).toBe('captions');
      expect(first!.getAttribute('srclang')).toBe('en');
      expect(first!.getAttribute('label')).toBe('English');
      expect(first!.hasAttribute('default')).toBe(false);
      expect(first!.getAttribute('src')).toContain('/captions/c1.vtt');
      expect(second!.hasAttribute('srclang')).toBe(false);
      expect(second!.getAttribute('label')).toBe('Commentary');
    });

    // The first mount of the real player can take over 5 s on a loaded test host.
    it('adds no track before the player has attached to the media element', async () => {
      const root = mountUi(VideoPlayer, {
        src: null,
        media: 'video',
        label: 'Clip',
        storyboard: STORYBOARD,
        captions: [caption('c1')],
      });
      expect(root.querySelector('track')).toBeNull();
      const player = root.querySelector('video-player') as Parts['player'];
      await vi.waitFor(() => expect(player.store.target).toBeTruthy());
      await vi.waitFor(() => expect(root.querySelectorAll('track').length).toBe(2));
    }, 20_000);

    it('puts the tracks inside an HLS element too', async () => {
      const root = mountUi(VideoPlayer, {
        src: '/hls/index.m3u8',
        media: 'hls',
        label: 'Clip',
        captions: [caption('c1')],
      });
      await vi.waitFor(() =>
        expect(root.querySelector('hlsjs-video > track[kind="captions"]')).not.toBeNull(),
      );
    });
  });
});
