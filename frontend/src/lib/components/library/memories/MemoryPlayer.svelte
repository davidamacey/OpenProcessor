<script lang="ts">
  /**
   * Plays the served slideshow timeline in the browser: the picture, a play and pause button, a
   * position slider and the time. It plays the served times as they are. The chosen track plays
   * with it from the served audio route: it starts, pauses and seeks with the slideshow (the track
   * begins at the timeline's `music.start_s`, at the timeline's gain). The stage is the clock; the
   * audio is set to it on each start, pause and seek, so it can drift a little over a long edit.
   * A clip shot plays its video span on the stage (muted unless the shot keeps its sound); while a
   * clip with sound plays the music is ducked under it (`musicDuck`). A clip with no plain file
   * to play yet shows its still.
   */
  import { onDestroy, untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import type { MemoryPhoto, TimelineDocument } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { musicAudioUrl } from '$lib/api_libraryMemories';
  import { createVideoRedaction } from '$lib/privacy/videoRedaction.svelte';
  import { releasesMedia } from '$lib/library/mediaRelease';
  import { formatDuration } from '$lib/format/duration';
  import {
    clipAt,
    clipTarget,
    clipVideoIds,
    type ClipElement,
    type ClipFailure,
  } from './clipPlayback';
  import { clipSources, type ClipSource } from './clipSources';
  import MemoryStage from './MemoryStage.svelte';
  import { MusicDuck } from './musicDuck';
  import { warmPictures } from './pictureWarmup';
  import { frameAt, totalDuration } from './timelineFrames';
  import { TimelinePlayer } from './timelinePlayer.svelte';

  interface Props {
    timeline: TimelineDocument;
    previewUrls: Record<string, string>;
    aspects: ReadonlyMap<string, number>;
    alts: ReadonlyMap<string, string>;
    covers: ReadonlyMap<string, Pick<MemoryPhoto, 'redact' | 'redact_pending'>>;
    /** The chosen track as a person reads it ("Dawn, A. Artist"), or null for no music. */
    musicLabel: string | null;
    /** Opens where the track is chosen; shown beside "No music chosen" when there is a handler. */
    onchoosemusic?: () => void;
  }
  let { timeline, previewUrls, aspects, alts, covers, musicLabel, onchoosemusic }: Props =
    $props();

  const length = $derived(totalDuration(timeline));
  const player = new TimelinePlayer(() => length);
  const reduced =
    typeof matchMedia === 'function' &&
    matchMedia('(prefers-reduced-motion: reduce)').matches;
  const frame = $derived(frameAt(timeline, player.time, reduced));

  const music = $derived(timeline.music);
  let audio: HTMLAudioElement | undefined = $state();
  let audioFailed = $state(false);

  const moment = $derived(clipAt(timeline, player.time));
  let clips = $state.raw<Record<string, ClipSource>>({});
  let clipFailed = $state.raw<Record<string, ClipFailure>>({});
  let video: ClipElement | undefined = $state();
  // The shot whose clip shows the frame the playhead asked for: until then the whole clip is covered.
  let seekedShot = $state<number | null>(null);
  // A clip plays only once the server's spans of its video are all read (`GET {L}/videos/{id}/redaction`,
  // empty while nothing is covered); a video whose spans are pending or failed to read shows its still,
  // which the stage covers by the served boxes of the photo, and so does a clip with no aspect to place
  // the spans in.
  let redactions = $state.raw<Record<string, ReturnType<typeof createVideoRedaction>>>(
    {},
  );
  const clipRedaction = $derived(moment ? redactions[moment.imageId] : undefined);
  const clipAspect = $derived(moment ? aspects.get(moment.imageId) : undefined);
  const clipCovered = $derived.by(() => {
    const cover = moment ? covers.get(moment.imageId) : undefined;
    return (
      !cover ||
      cover.redact_pending ||
      clipAspect === undefined ||
      clipRedaction?.status !== 'ready'
    );
  });
  const clip = $derived(
    moment && !clipCovered
      ? clipTarget(clips[moment.imageId], clipFailed[moment.imageId])
      : null,
  );
  const clipSrc = $derived(clip?.url ?? null);

  /** The clip did not play: the stream gives way to the plain file, the file to the still. */
  function clipDidFail(): void {
    if (!moment || !clip) return;
    clipFailed = {
      ...clipFailed,
      [moment.imageId]: clip.media === 'hls' ? 'hls' : 'file',
    };
  }
  const duck = new MusicDuck((volume) => {
    if (audio) audio.volume = volume;
  });
  const musicVolume = $derived(music ? Math.min(1, 10 ** (music.gain_db / 20)) : 1);

  // The files and the spans of the clip shots, found once per set of videos.
  const clipIds = $derived(clipVideoIds(timeline).join(','));
  $effect(() => {
    const ids = clipIds === '' ? [] : clipIds.split(',');
    const made = Object.fromEntries(ids.map((id) => [id, createVideoRedaction(id)]));
    redactions = made;
    for (const reader of Object.values(made)) void reader.load();
    return () => {
      for (const reader of Object.values(made)) reader.dispose();
    };
  });
  $effect(() => {
    const ids = clipIds === '' ? [] : clipIds.split(',');
    const ctrl = new AbortController();
    clips = {};
    clipFailed = {};
    if (ids.length > 0) {
      clipSources(ids, ctrl.signal).then(
        (found) => (clips = found),
        () => undefined,
      );
    }
    return () => ctrl.abort();
  });

  /** Sets the clip on the stage to the playhead: its own time is the span's start plus the time
   *  into the shot; it plays with the playhead and holds still when the playhead does. */
  function syncVideo(): void {
    if (!video || !moment || !clipSrc) return;
    seekedShot = null;
    video.muted = !moment.withSound;
    video.currentTime = moment.mediaTime;
    if (player.playing) {
      void video.play().catch(() => undefined);
    } else {
      video.pause();
    }
  }

  // The playhead rests at the end of the edit: the track fades out there instead of cutting.
  const atEnd = $derived(length > 0 && player.time >= length);

  /** Sets the track to the playhead: its own time is the playhead less where it starts, and it
   *  is silent before that; at the end of the edit it fades out and stops. */
  function syncAudio(): void {
    if (!audio || !music) return;
    const at = player.time - music.start_s;
    if (!player.playing && atEnd && !audio.paused) {
      const track = audio;
      duck.fadeOut(track.volume, () => track.pause());
      return;
    }
    if (!player.playing || at < 0) {
      audio.pause();
      if (at >= 0) audio.currentTime = at;
      return;
    }
    audio.currentTime = at;
    audio.play().then(
      () => (audioFailed = false),
      () => (audioFailed = true),
    );
  }

  function seek(seconds: number): void {
    player.seek(seconds);
    syncAudio();
    syncVideo();
  }

  // The playhead starting or stopping (a press, or the end of the edit) starts or stops the track.
  $effect(() => {
    void player.playing;
    void music?.track_id;
    untrack(syncAudio);
  });

  // A shot change or a press of play or pause sets the clip; the clock then keeps both in step.
  $effect(() => {
    void moment?.index;
    void clipSrc;
    void player.playing;
    untrack(syncVideo);
  });

  // The music is ducked while a clip with sound plays, and back at its own volume otherwise.
  $effect(() => {
    if (!audio) return;
    const ducked = !!moment?.withSound && clipSrc !== null && player.playing;
    const base = musicVolume;
    if (atEnd && !player.playing) return;
    untrack(() => duck.set(ducked, base));
  });

  // The pictures are fetched in shot order before the playhead reaches them, so a picture the server
  // has not made yet is not first asked for when its shot starts.
  const pictureUrls = $derived(
    timeline.items
      .map((shot) => previewUrls[shot.image_id])
      .filter((url): url is string => !!url)
      .map((url) => resolveApiUrl(url))
      .join('\n'),
  );
  $effect(() => {
    const ctrl = new AbortController();
    if (pictureUrls !== '') warmPictures(pictureUrls.split('\n'), ctrl.signal);
    return () => ctrl.abort();
  });

  // A shorter edit pulls the playhead back inside it.
  $effect(() => {
    if (player.time > length) player.seek(length);
  });
  onDestroy(() => {
    player.dispose();
    duck.dispose();
  });
</script>

<div class="flex flex-col gap-3" data-testid="memory-player">
  {#if music}
    <audio
      bind:this={audio}
      use:releasesMedia
      src={musicAudioUrl(music.track_id)}
      preload="auto"
      data-testid="player-audio"
    ></audio>
  {/if}
  <div class="relative">
    <MemoryStage
      {timeline}
      {frame}
      {previewUrls}
      {aspects}
      {alts}
      {covers}
      {reduced}
      {clipSrc}
      clipMedia={clip?.media}
      bind:video
      clipSpans={clipRedaction?.spans}
      {clipAspect}
      clipTime={moment && seekedShot === moment.index ? moment.mediaTime : undefined}
      onclipready={syncVideo}
      onclipseeked={() => (seekedShot = moment?.index ?? null)}
      onclipfailed={clipDidFail}
    />
  </div>
  <div class="flex items-center gap-3">
    <Button
      class="touch:min-h-11 touch:min-w-11"
      icon={player.playing ? 'pause' : 'play'}
      aria-label={player.playing ? 'Pause' : 'Play'}
      onclick={() => player.toggle()}
      disabled={length <= 0}
      data-testid="player-toggle"
    />
    <input
      type="range"
      class="h-6 min-w-0 flex-1 touch:h-11"
      style:accent-color="var(--color-accent-fill)"
      min="0"
      max={length}
      step="0.05"
      value={player.time}
      aria-label="Position in the slideshow"
      aria-valuetext="{formatDuration(player.time)} of {formatDuration(length)}"
      oninput={(e) => seek(Number(e.currentTarget.value))}
      data-testid="player-position"
    />
    <span class="shrink-0 text-meta text-fg-2 tabular-nums" data-testid="player-time">
      {formatDuration(player.time)} / {formatDuration(length)}
    </span>
  </div>
  <div class="flex flex-wrap items-center gap-2 text-meta text-fg-3">
    <p data-testid="player-music">
      {musicLabel ? `Music: ${musicLabel}.` : 'No music chosen.'}
      {#if audioFailed}The music did not play; the preview goes on without it.{/if}
    </p>
    {#if !musicLabel && onchoosemusic}
      <Button
        size="sm"
        class="touch:min-h-11"
        icon="music"
        onclick={onchoosemusic}
        data-testid="player-choose-music"
      >
        Choose music
      </Button>
    {/if}
  </div>
</div>
