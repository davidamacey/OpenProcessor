<script lang="ts" module>
  /** Where the position of a video comes from, as the person reads it. */
  export interface PositionSource {
    kind: string | null;
    /** The GPX file's name when the position comes from one. */
    name: string | null;
  }

  /** The words for a source: a short chip, and the line under the map. */
  export function sourceWords(source: PositionSource): { chip: string; caption: string } {
    if (source.kind === 'video') {
      return { chip: 'GPS from the video', caption: "From the video's own GPS" };
    }
    const name = source.name ?? source.kind ?? 'an unknown source';
    return { chip: `GPS from ${name}`, caption: `From ${name}` };
  }
</script>

<script lang="ts">
  /**
   * A video beside its route: the player on one side and the map with the moving dot on the
   * other. The page asks the server what to play (`PlaybackController`: direct, a remuxed copy,
   * or a transcode that plays while it is prepared), reads the route in the video's own time,
   * and joins the two: the player's time moves the dot, and the dot (dragged, or stepped with the
   * keyboard) moves the player. Every sentence about preparing, failing or a missing route is
   * the server's; this screen only places it.
   */
  import { onMount, untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VideoPlayer from '$components/ui/VideoPlayer.svelte';
  import type { VideoDetail, VideoTrack } from '$contracts/ts/libraryWire';
  import { getVideoTrack } from '$lib/api_libraryVideo';
  import { getTrack } from '$lib/api_libraryPlaces';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import { formatUtc } from '$lib/library/trackTime';
  import { PlaybackController } from './playbackController.svelte';
  import VideoRouteMap, {
    flatPoints,
    formatClock,
    indexAtOrBefore,
  } from './VideoRouteMap.svelte';

  interface Props {
    video: VideoDetail;
    /** Where the position comes from, once the route is read (the page shows it as a chip). */
    source?: PositionSource | null;
  }
  let { video, source = $bindable(null) }: Props = $props();

  let player = $state<VideoPlayer>();
  let frame: HTMLElement;
  const controller = new PlaybackController({
    video: untrack(() => video),
    player: () => player,
  });
  const mapMeta = new MapMetaStore();

  let playhead = $state(0);
  let loadedDuration = $state<number | null>(null);
  let moment = $state<{ t: number; fix: 'on' | 'none' }>({ t: 0, fix: 'on' });
  let route = $state<{
    status: 'loading' | 'failed' | 'ready';
    track: VideoTrack | null;
    error: unknown;
  }>({ status: 'loading', track: null, error: null });
  let routeCtrl = new AbortController();

  const duration = $derived(video.duration_s ?? loadedDuration);
  const portrait = $derived((video.width ?? 0) < (video.height ?? 0));
  const plan = $derived(controller.plan);
  const track = $derived(route.track);

  async function loadRoute(): Promise<void> {
    routeCtrl.abort();
    const ctrl = (routeCtrl = new AbortController());
    route = { status: 'loading', track: null, error: null };
    try {
      const got = await getVideoTrack(video.video_id, ctrl.signal);
      if (ctrl.signal.aborted) return;
      route = { status: 'ready', track: got, error: null };
      let name: string | null = null;
      if (got.source_kind === 'gpx' && got.track_id) {
        // The file's name is an extra beside the route: without it the source reads as its kind.
        name = await getTrack(got.track_id, { points_cursor: null }, ctrl.signal).then(
          (t) => t.file_name,
          () => null,
        );
      }
      if (!ctrl.signal.aborted && got.state === 'ok') {
        source = { kind: got.source_kind, name };
      }
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (route.status === 'ready') return;
      route = { status: 'failed', track: null, error: e };
    }
  }

  onMount(() => {
    void controller.start();
    void mapMeta.load();
    void loadRoute();
    return () => {
      controller.destroy();
      mapMeta.dispose();
      routeCtrl.abort();
    };
  });

  let resumeAfterScrub = false;

  function mediaElement(): (HTMLElement & { paused?: boolean }) | null {
    return frame.querySelector('video, hlsjs-video');
  }

  function scrubStart(): void {
    resumeAfterScrub = mediaElement()?.paused === false;
    if (resumeAfterScrub) player?.pause();
  }

  function scrubEnd(t: number): void {
    const resume = resumeAfterScrub;
    resumeAfterScrub = false;
    void player?.seek(t).then(() => {
      if (resume) void player?.play();
    });
  }

  const servedHere = $derived.by(() => {
    if (!track || track.state !== 'ok') return null;
    const flat = flatPoints(track.segments);
    return flat[Math.max(0, indexAtOrBefore(flat, moment.t))] ?? null;
  });

  const clock = (offsetMs: number, from: string | null, naive = false): string | null => {
    if (!from) return null;
    const base = Date.parse(naive ? `${from}Z` : from);
    return Number.isNaN(base) ? null : formatUtc(base + offsetMs);
  };
  const utc = $derived(clock(moment.t * 1000, video.start_utc));
  const local = $derived(clock(moment.t * 1000, video.taken_local, true));

  const showNote = $derived(
    plan !== null && (plan.state !== 'ready' || controller.clampTo !== null),
  );
  const progress = $derived(
    plan?.state === 'preparing' && plan.ready_s != null && (duration ?? 0) > 0
      ? Math.min(1, plan.ready_s / duration!)
      : null,
  );
</script>

<div
  class="grid gap-4 {portrait
    ? 'md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]'
    : 'md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]'}"
  data-testid="video-screen"
  data-portrait={portrait || undefined}
>
  <section class="flex min-w-0 flex-col gap-3" aria-label="Video">
    <div bind:this={frame}>
      <VideoPlayer
        bind:this={player}
        src={controller.src}
        media={controller.media}
        width={video.width}
        height={video.height}
        label={`Video ${video.file_name}`}
        clampTo={controller.clampTo}
        ontime={(t) => (playhead = t)}
        onmetadata={(m) => {
          loadedDuration = Number.isFinite(m.duration) ? m.duration : null;
          controller.onmetadata(m);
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
              class="max-md:min-h-11"
              data-testid="playback-retry"
              onclick={() => controller.retry()}>Retry</Button
            >
          </div>
        {/if}
      </div>
    {/if}
  </section>

  <section class="flex min-w-0 flex-col gap-3" aria-label="Route">
    <div class="flex min-h-72 flex-1 flex-col max-md:min-h-[18rem]">
      {#if mapMeta.status === 'loading' || route.status === 'loading'}
        <Skeleton block class="h-full min-h-72" />
      {:else if mapMeta.status === 'failed'}
        <ErrorState
          title="The map did not load"
          message={mapMeta.error ?? undefined}
          onretry={() => void mapMeta.load()}
        />
      {:else if route.status === 'failed'}
        <ErrorState
          title="The route did not load"
          error={route.error}
          onretry={() => void loadRoute()}
        />
      {:else if !mapMeta.meta?.available}
        <EmptyState
          icon="map"
          title="No map for this library"
          description="The video still plays."
        />
      {:else if track && track.state === 'ok' && mapMeta.meta}
        <VideoRouteMap
          meta={mapMeta.meta}
          {track}
          t={playhead}
          {duration}
          readyS={controller.clampTo}
          onseek={(t) => void player?.seek(t)}
          onscrubstart={scrubStart}
          onscrubend={scrubEnd}
          onmoment={(m) => (moment = m)}
        />
      {:else}
        <EmptyState icon="map" title="No route to show" description={track?.note}
        ></EmptyState>
      {/if}
    </div>

    {#if track && track.state === 'ok'}
      <p
        class="flex flex-wrap gap-x-4 gap-y-1 text-meta text-fg-2 tabular-nums"
        data-testid="video-moment"
      >
        <span>Video time {formatClock(moment.t)}</span>
        {#if utc}<span>UTC {utc}</span>{/if}
        {#if local}<span>Local {local}</span>{/if}
        {#if moment.fix === 'on' && typeof servedHere?.speed_mps === 'number'}
          <span>{Math.round(servedHere.speed_mps * 3.6).toLocaleString()} km/h</span>
        {/if}
        {#if moment.fix === 'on' && typeof servedHere?.alt_m === 'number'}
          <span>{Math.round(servedHere.alt_m).toLocaleString()} m high</span>
        {/if}
        {#if source}<span data-testid="video-source">{sourceWords(source).caption}</span
          >{/if}
      </p>
    {/if}
  </section>
</div>
