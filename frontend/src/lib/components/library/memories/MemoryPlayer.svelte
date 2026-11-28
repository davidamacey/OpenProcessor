<script lang="ts">
  /**
   * Plays the served slideshow timeline in the browser: the picture, a play and pause button, a
   * position slider and the time. It plays the served times as they are; the music is not played
   * here (the server serves no audio for the preview) and a line says so.
   */
  import { onDestroy } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { TimelineDocument } from '$contracts/ts/libraryWire';
  import { formatDuration } from '$lib/format/duration';
  import MemoryStage from './MemoryStage.svelte';
  import { frameAt, totalDuration } from './timelineFrames';
  import { TimelinePlayer } from './timelinePlayer.svelte';

  interface Props {
    timeline: TimelineDocument;
    previewUrls: Record<string, string>;
    aspects: ReadonlyMap<string, number>;
    alts: ReadonlyMap<string, string>;
    /** The chosen track as a person reads it ("Dawn, A. Artist"), or null for no music. */
    musicLabel: string | null;
  }
  let { timeline, previewUrls, aspects, alts, musicLabel }: Props = $props();

  const length = $derived(totalDuration(timeline));
  const player = new TimelinePlayer(() => length);
  const frame = $derived(frameAt(timeline, player.time));
  const reduced =
    typeof matchMedia === 'function' &&
    matchMedia('(prefers-reduced-motion: reduce)').matches;

  // A shorter edit pulls the playhead back inside it.
  $effect(() => {
    if (player.time > length) player.seek(length);
  });
  onDestroy(() => player.dispose());
</script>

<div class="flex flex-col gap-3" data-testid="memory-player">
  <div class="relative">
    <MemoryStage {timeline} {frame} {previewUrls} {aspects} {alts} {reduced} />
    {#if !player.playing && player.time === 0 && length > 0}
      <!-- The first frame is the title card, so a person sees a slideshow that has not started:
           the button says what pressing the stage does. -->
      <button
        type="button"
        class="absolute inset-0 flex items-end justify-center rounded-card pb-4 focus-visible:outline-offset-2"
        aria-label="Play the preview"
        data-testid="player-start"
        onclick={() => player.toggle()}
      >
        <span class="btn btn-primary pointer-events-none"
          ><Icon name="play" size={16} />Play preview</span
        >
      </button>
    {/if}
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
      oninput={(e) => player.seek(Number(e.currentTarget.value))}
      data-testid="player-position"
    />
    <span class="shrink-0 text-meta text-fg-2 tabular-nums" data-testid="player-time"
      >{formatDuration(player.time)} / {formatDuration(length)}</span
    >
  </div>
  <p class="text-meta text-fg-3" data-testid="player-music">
    {musicLabel ? `Music: ${musicLabel}.` : 'No music chosen.'} The preview has no sound; the
    music is added when you make the video.
  </p>
</div>
