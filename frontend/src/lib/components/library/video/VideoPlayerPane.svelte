<script lang="ts">
  /**
   * One video's player with what goes under it: the playback note and its progress while a copy
   * is prepared, a failed preparation with its retry. The server decides what to play and every
   * sentence (`PlaybackController`); this places them. The served poster, storyboard and caption
   * tracks of the video go to the player. The viewer, the video page and the map page all use it.
   */
  import { onMount, untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import VideoPlayer from '$components/ui/VideoPlayer.svelte';
  import type { VideoDetail } from '$contracts/ts/libraryWire';
  import { PlaybackController } from './playbackController.svelte';

  interface Props {
    video: VideoDetail;
    /** The item's `image_id`, the id of every video route. */
    imageId: string;
    /** Seconds the player may reach while a copy is prepared; null when it may reach all. */
    clampTo?: number | null;
    ontime?: (t: number) => void;
    onmetadata?: (meta: { duration: number; videoWidth: number }) => void;
  }
  let { video, imageId, clampTo = $bindable(null), ontime, onmetadata }: Props = $props();

  let player = $state<VideoPlayer>();
  let frame: HTMLElement;
  let loadedDuration = $state<number | null>(null);
  const controller = new PlaybackController({
    video: untrack(() => video),
    imageId: untrack(() => imageId),
    player: () => player,
  });

  const plan = $derived(controller.plan);
  const duration = $derived(video.duration_s ?? loadedDuration);
  const showNote = $derived(
    plan !== null && (plan.state !== 'ready' || controller.clampTo !== null),
  );
  const progress = $derived(
    plan?.state === 'preparing' && plan.ready_s != null && (duration ?? 0) > 0
      ? Math.min(1, plan.ready_s / duration!)
      : null,
  );

  $effect(() => {
    clampTo = controller.clampTo;
  });

  onMount(() => {
    void controller.start();
    return () => controller.destroy();
  });

  /** Moves the playhead (held at the part that is ready). */
  export function seek(t: number): Promise<number> {
    return player?.seek(t) ?? Promise.resolve(0);
  }

  export function play(): Promise<void> {
    return player?.play() ?? Promise.resolve();
  }

  export function pause(): void {
    player?.pause();
  }

  /** Whether the picture is moving now. */
  export function playing(): boolean {
    const el = frame.querySelector<HTMLElement & { paused?: boolean }>(
      'video, hlsjs-video',
    );
    return el?.paused === false;
  }
</script>

<div bind:this={frame}>
  <VideoPlayer
    bind:this={player}
    src={controller.src}
    media={controller.media}
    width={video.width}
    height={video.height}
    label={`Video ${video.file_name}`}
    startOffsetS={plan?.mode === 'direct' ? video.start_offset_s : null}
    durationS={video.duration_s}
    clampTo={controller.clampTo}
    poster={video.poster_url}
    storyboard={video.storyboard_url}
    captions={video.captions}
    {ontime}
    onmetadata={(m) => {
      loadedDuration = Number.isFinite(m.duration) ? m.duration : null;
      controller.onmetadata(m);
      onmetadata?.(m);
    }}
    onfailed={() => controller.onfailed()}
  />
</div>

{#if controller.status === 'failed'}
  <ErrorState
    title="This video could not be prepared for playback"
    error={controller.error}
    onretry={() => controller.retry()}
  />
{:else if showNote && plan}
  <div
    class="flex flex-col gap-2 rounded-card border p-3 {plan.state === 'failed'
      ? 'border-danger-line bg-danger-soft'
      : plan.state === 'unavailable'
        ? 'border-warn-line bg-warn-soft'
        : 'border-info-line bg-info-soft'}"
    role="status"
    data-testid="playback-note"
    data-state={plan.state}
  >
    <p class="flex items-start gap-2 text-body text-fg-1">
      <Icon
        name={plan.state === 'preparing' || plan.state === 'not_started'
          ? 'loader-circle'
          : 'triangle-alert'}
        size={16}
        class="mt-0.5 shrink-0 {plan.state === 'preparing' ? 'animate-spin' : ''}"
      />
      <span data-testid="playback-note-text">{plan.note}</span>
    </p>
    {#if progress !== null}
      <div
        class="h-2 w-full overflow-hidden rounded-chip bg-surface-3"
        role="progressbar"
        aria-label="Part of the video that is ready"
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={Math.round(progress * 100)}
        data-testid="playback-progress"
      >
        <div class="h-full bg-accent" style:width="{progress * 100}%"></div>
      </div>
    {/if}
    {#if controller.canRetry}
      <div>
        <Button
          size="sm"
          icon="refresh-cw"
          class="touch:min-h-11"
          data-testid="playback-retry"
          onclick={() => controller.retry()}
        >
          Retry
        </Button>
      </div>
    {/if}
  </div>
{/if}
