<script lang="ts">
  /**
   * The app's one video player: Video.js 10 as its HTML custom elements (`<video-player>` holds
   * the state, `<video-skin>` the controls, and a `<video>` or `<hlsjs-video>` the media), used
   * directly with no wrapper (https://videojs.org/docs/framework/html/guides/svelte). The skin
   * brings the keyboard keys, the status announcer for screen readers, the buffering indicator,
   * fullscreen and the error dialog; this component sets its colours from the app's tokens, names
   * the player for assistive technology and reports time, metadata and failures.
   *
   * The source is applied only after the player has attached to the media element, so an error
   * is never raised before the player listens (playback-errors guide); the element's own error
   * is read once after attach. Until a source is loaded the frame shows a skeleton, under the
   * served poster when there is one. The skin shows the poster before playback
   * (https://videojs.org/docs/framework/html/guides/poster) and the storyboard frame under the
   * pointer while scrubbing (guides/thumbnails: a `metadata` track labelled `thumbnails`, the
   * default one); caption tracks become the skin's captions button and menu (guides/captions).
   * The tracks are added once the player has attached, as the source is. `clampTo` holds
   * playback and seeks at the part a transcode has prepared.
   *
   * Every time this component takes and gives counts from the file's presentation start, as the
   * server's times do. The original of a video that opens with an empty edit is played by some
   * browsers on the container's own timeline, which counts that start (`timelineShift`): once the
   * metadata is loaded the element's duration says so, and the start is added to a seek and taken
   * off a time read.
   */
  import { onDestroy } from 'svelte';
  import '@videojs/html/video/player';
  import '@videojs/html/video/skin';
  import '@videojs/html/media/hlsjs-video';
  import type { VideoPlayerElement } from '@videojs/html/video';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CaptionTrack } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { releaseMedia } from '$lib/library/mediaRelease';
  import { CueShifter } from '$lib/library/cueShift';
  import { timelineShift } from '$lib/library/timelineShift';

  /** What both media elements give: `<hlsjs-video>` is not an `HTMLMediaElement` but offers these. */
  type MediaEl = HTMLElement & {
    error: MediaError | null;
    currentTime: number;
    duration: number;
    videoWidth: number;
    src: string;
    load(): void;
  };

  interface Props {
    /** The address to play; null while the server has not said which file or version to play. */
    src: string | null;
    /** The served media element: a plain video (direct, remux) or an HLS playlist (transcode). */
    media: 'video' | 'hls';
    /** The accessible name of the player group. */
    label: string;
    /** The served display size (rotation applied); the frame takes its shape. Unknown: 16:9. */
    width?: number | null;
    height?: number | null;
    /** The served `start_offset_s` of the original file; null when not read or for a copy. */
    startOffsetS?: number | null;
    /** The served `duration_s`: the length the start offset is judged against. */
    durationS?: number | null;
    /** Seconds the player may reach, while a transcode is still being prepared. */
    clampTo?: number | null;
    /** The served poster frame; null until the analysis has made it. */
    poster?: string | null;
    /** The served WebVTT track of the scrubbing previews; null until it is made. */
    storyboard?: string | null;
    /** The served caption tracks (at most 20). */
    captions?: CaptionTrack[];
    /** The playhead, each animation frame while playing and on every seek. */
    ontime?: (t: number) => void;
    onmetadata?: (meta: { duration: number; videoWidth: number }) => void;
    /** A media error: the `MediaError` code, 0 when the element gave none. */
    onfailed?: (code: number) => void;
  }
  let {
    src,
    media,
    label,
    width = null,
    height = null,
    startOffsetS = null,
    durationS = null,
    clampTo = null,
    poster = null,
    storyboard = null,
    captions = [],
    ontime,
    onmetadata,
    onfailed,
  }: Props = $props();

  let player = $state<VideoPlayerElement>();
  let skin = $state<HTMLElement>();
  let videoEl = $state<HTMLVideoElement>();
  let hlsEl = $state<HTMLElement>();
  const mediaEl = $derived((media === 'hls' ? hlsEl : videoEl) as MediaEl | undefined);
  /** The media element the player has attached to; the source waits for it. */
  let attached = $state<MediaEl | null>(null);
  let loaded = $state(false);
  let failed = $state(false);
  let lastTime = Number.NaN;
  let appliedSrc: { el: MediaEl; src: string | null } | null = null;
  let pendingResume: number | null = null;
  /** Seconds the element's timeline is ahead of the served times (0 until the metadata says). */
  let shift = 0;
  /** The storyboard and caption cues are on the served timeline; they follow the same shift. */
  const cueShifter = new CueShifter();

  /** The track list when it can be listened to (an element without text tracks has none). */
  function listenable(tracks: TextTrackList | undefined): TextTrackList | undefined {
    return typeof tracks?.addEventListener === 'function' ? tracks : undefined;
  }

  function shiftCues(el: MediaEl): void {
    const tracks = (el as Partial<HTMLMediaElement>).textTracks;
    if (tracks) cueShifter.apply(tracks, shift);
  }

  /** A time of the element as the served times count it; never before the first frame. */
  function served(elementTime: number): number {
    return Math.max(0, elementTime - shift);
  }

  /** Moves the playhead; held back at `clampTo` while a transcode is preparing. */
  export function seek(t: number): Promise<number> {
    const store = player?.store;
    if (!store) return Promise.resolve(0);
    const at = t + shift;
    return store.seek(clampTo === null ? at : Math.min(at, clampTo)).then(served);
  }

  export function play(): Promise<void> {
    return player?.store.play() ?? Promise.resolve();
  }

  export function pause(): void {
    player?.store.pause();
  }

  /** Loads the same source again and returns to where the playhead was. */
  export function reload(): void {
    const el = mediaEl;
    if (!el || !src) return;
    pendingResume = Number.isFinite(lastTime) ? lastTime : null;
    loaded = false;
    failed = false;
    el.load();
  }

  $effect(() => {
    const p = player;
    if (!p) return;
    const store = p.store;
    const follow = () => {
      attached = (store.target?.media as MediaEl | undefined) ?? null;
      const t = store.currentTime;
      if (t === lastTime) return;
      lastTime = t;
      if (clampTo !== null && t > clampTo) {
        void store.seek(clampTo);
        return;
      }
      ontime?.(served(t));
    };
    follow();
    return store.subscribe(follow);
  });

  function reportError(el: MediaEl): void {
    failed = true;
    onfailed?.(el.error?.code ?? 0);
  }

  $effect(() => {
    const el = mediaEl;
    if (!el || attached !== el) return;
    if (el.error) reportError(el);
    const onError = () => reportError(el);
    const onMetadata = () => {
      shift = timelineShift(startOffsetS, durationS, el.duration);
      shiftCues(el);
      loaded = true;
      onmetadata?.({ duration: el.duration, videoWidth: el.videoWidth });
      if (pendingResume !== null) {
        void player?.store.seek(pendingResume);
        pendingResume = null;
      }
    };
    // A <track> fires `load` once its file is parsed (it does not bubble, so it is caught on the way
    // down); a caption track's cues exist only once the track is shown.
    const onCues = () => shiftCues(el);
    const onSeeked = () => {
      const t = el.currentTime;
      if (clampTo !== null && t > clampTo) {
        void player?.store.seek(clampTo);
        return;
      }
      lastTime = t;
      ontime?.(served(t));
    };
    el.addEventListener('error', onError);
    el.addEventListener('loadedmetadata', onMetadata);
    el.addEventListener('seeked', onSeeked);
    el.addEventListener('load', onCues, true);
    const tracks = listenable((el as Partial<HTMLMediaElement>).textTracks);
    tracks?.addEventListener('change', onCues);
    tracks?.addEventListener('addtrack', onCues);
    return () => {
      el.removeEventListener('load', onCues, true);
      tracks?.removeEventListener('change', onCues);
      tracks?.removeEventListener('addtrack', onCues);
      el.removeEventListener('error', onError);
      el.removeEventListener('loadedmetadata', onMetadata);
      el.removeEventListener('seeked', onSeeked);
    };
  });

  $effect(() => {
    const el = mediaEl;
    const next = src;
    if (!el || attached !== el) return;
    if (appliedSrc?.el === el && appliedSrc.src === next) return;
    appliedSrc = { el, src: next };
    shift = 0;
    loaded = false;
    failed = false;
    if (next === null) el.removeAttribute('src');
    else el.src = next;
  });

  /** The skin renders its container inside its own shadow tree; the container keeps a label that
   *  is already set (its accessibility page: the group's `aria-label` can be overridden). */
  $effect(() => {
    const group = skin?.shadowRoot?.querySelector('media-container');
    group?.setAttribute('aria-label', label);
  });

  // Leaving the page stops the picture and the sound and lets go of the stream: the element is
  // paused and its source removed, which also ends an HLS element's segment requests.
  onDestroy(() => {
    const el = mediaEl;
    if (el instanceof HTMLMediaElement) {
      releaseMedia(el);
    } else if (el) {
      (el as MediaEl & { pause?: () => void }).pause?.();
      el.removeAttribute('src');
    }
  });

  const ratio = $derived(
    width !== null && height !== null && width > 0 && height > 0 ? width / height : null,
  );

  const showSkeleton = $derived(!loaded && !failed);
</script>

{#snippet tracks()}
  {#if attached}
    {#if storyboard}
      <track kind="metadata" label="thumbnails" src={resolveApiUrl(storyboard)} default />
    {/if}
    {#each captions as caption (caption.caption_id)}
      <track
        kind="captions"
        label={caption.label}
        srclang={caption.language ?? undefined}
        src={resolveApiUrl(caption.url)}
      />
    {/each}
  {/if}
{/snippet}

<!-- The frame is as tall as the viewport leaves room for (page header and padding) and no wider
     than that height allows at this shape, so a portrait clip fills a portrait frame. -->
<div
  class="relative w-full"
  style:max-width={ratio === null
    ? undefined
    : `max(16rem, calc((100dvh - 12rem) * ${ratio}))`}
  data-testid="video-player"
>
  <video-player bind:this={player} poster={poster ? resolveApiUrl(poster) : undefined}>
    <video-skin
      bind:this={skin}
      class="block w-full overflow-hidden rounded-card {ratio === null
        ? 'aspect-video'
        : ''}"
      style:aspect-ratio={ratio === null ? undefined : `${width} / ${height}`}
      style:--media-accent-color="var(--color-accent-fill)"
      style:--media-accent-text-color="white"
      style:--media-font-family="var(--font-sans)"
      style:--media-border-radius="var(--radius-card)"
      style:--media-scale-unit="1rem"
    >
      {#if media === 'hls'}
        <hlsjs-video bind:this={hlsEl} stream-type="on-demand" playsinline>
          {@render tracks()}
        </hlsjs-video>
      {:else}
        <video bind:this={videoEl} playsinline preload="metadata">
          {@render tracks()}
        </video>
      {/if}
    </video-skin>
  </video-player>
  {#if showSkeleton}
    <div class="pointer-events-none absolute inset-0 z-10 rounded-card">
      <Skeleton block class="h-full" />
    </div>
  {/if}
</div>
