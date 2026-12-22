<script lang="ts">
  /**
   * A video beside its route: the player on one side and the map with the moving dot on the
   * other. The player pane asks the server what to play (`PlaybackController`: direct, a remuxed
   * copy, or a transcode that plays while it is prepared); this reads the route in the video's
   * own time and joins the two: the player's time moves the dot, and the dot (dragged, or stepped with the
   * keyboard) moves the player. Every sentence about preparing, failing, a missing route or a
   * missing map, and the words for where the route comes from, are the server's; this screen only
   * places them. While the video is analyzed it is read again, so the progress moves and the
   * people and plates appear when the run ends.
   */
  import { onMount } from 'svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoDetail, VideoTrack } from '$contracts/ts/libraryWire';
  import { getVideoTrack } from '$lib/api_libraryVideo';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import { formatUtc } from '$lib/library/trackTime';
  import { createAnalysisFollow } from './analysisFollow.svelte';
  import AnalysisNote from './AnalysisNote.svelte';
  import AnalysisRunLines from './AnalysisRunLines.svelte';
  import VideoPeoplePanel from './VideoPeoplePanel.svelte';
  import VideoPlatesPanel from './VideoPlatesPanel.svelte';
  import VideoPlayerPane from './VideoPlayerPane.svelte';
  import VideoRouteMap, {
    flatPoints,
    formatClock,
    indexAtOrBefore,
  } from './VideoRouteMap.svelte';

  interface Props {
    video: VideoDetail;
    /** The item's `image_id`, the id of every video route (the address of the page). */
    imageId: string;
    /** The served words for where the position comes from, once the route is read (the page shows them as a chip). */
    source?: string | null;
  }
  let { video, imageId, source = $bindable(null) }: Props = $props();

  let pane = $state<VideoPlayerPane>();
  let newer = $state.raw<VideoDetail | null>(null);
  const analysis = $derived(
    newer?.image_id === imageId ? newer.analysis : video.analysis,
  );
  const follow = createAnalysisFollow({
    imageId: () => imageId,
    analysis: () => analysis,
    onvideo: (got) => (newer = got),
    onend: () => pane?.rereadCover(),
  });
  let clampTo = $state<number | null>(null);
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
  const track = $derived(route.track);

  async function loadRoute(): Promise<void> {
    routeCtrl.abort();
    const ctrl = (routeCtrl = new AbortController());
    route = { status: 'loading', track: null, error: null };
    try {
      const got = await getVideoTrack(imageId, ctrl.signal);
      if (ctrl.signal.aborted) return;
      route = { status: 'ready', track: got, error: null };
      source = got.source_label;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (route.status === 'ready') return;
      route = { status: 'failed', track: null, error: e };
    }
  }

  onMount(() => {
    void mapMeta.load();
    void loadRoute();
    return () => {
      mapMeta.dispose();
      routeCtrl.abort();
    };
  });

  let resumeAfterScrub = false;

  function scrubStart(): void {
    resumeAfterScrub = pane?.playing() ?? false;
    if (resumeAfterScrub) pane?.pause();
  }

  function scrubEnd(t: number): void {
    const resume = resumeAfterScrub;
    resumeAfterScrub = false;
    void pane?.seek(t).then(() => {
      if (resume) void pane?.play();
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
</script>

<div
  class="grid gap-4 {portrait
    ? 'md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]'
    : 'md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]'}"
  data-testid="video-screen"
  data-portrait={portrait || undefined}
>
  <section class="flex min-w-0 flex-col gap-3" aria-label="Video">
    <VideoPlayerPane
      bind:this={pane}
      {video}
      {imageId}
      bind:clampTo
      ontime={(t) => (playhead = t)}
      onmetadata={(m) =>
        (loadedDuration = Number.isFinite(m.duration) ? m.duration : null)}
    />
    <AnalysisNote {analysis} />
    <AnalysisRunLines {follow} />
    {#key follow.ends}
      <VideoPeoplePanel {imageId} onseek={(t) => void pane?.seek(t)} />
      <VideoPlatesPanel {imageId} onseek={(t) => void pane?.seek(t)} />
    {/key}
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
      {:else if !mapMeta.meta?.available && track}
        <EmptyState
          icon="map"
          title={track.no_map_title}
          description={track.no_map_note}
        />
      {:else if track && track.state === 'ok' && mapMeta.meta}
        <VideoRouteMap
          meta={mapMeta.meta}
          {track}
          t={playhead}
          {duration}
          readyS={clampTo}
          onseek={(t) => void pane?.seek(t)}
          onscrubstart={scrubStart}
          onscrubend={scrubEnd}
          onmoment={(m) => (moment = m)}
        />
      {:else if track}
        <EmptyState icon="map" title={track.empty_title} description={track.note} />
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
          <span>
            Speed {Math.round(servedHere.speed_mps * 3.6).toLocaleString()} km/h
          </span>
        {/if}
        {#if moment.fix === 'on' && typeof servedHere?.alt_m === 'number'}
          <span>Altitude {Math.round(servedHere.alt_m).toLocaleString()} m</span>
        {/if}
        {#if track.source_caption}<span data-testid="video-source">
            {track.source_caption}
          </span>{/if}
      </p>
    {/if}
  </section>
</div>
