<script lang="ts">
  /**
   * One GPS track: its line on the map, a time slider that moves a marker along it, and a pin
   * for each photo taken along it (a pin or a list entry opens the photo). The marker sits on
   * the served point the slider is on. The track's points are read page by page behind the
   * first page, so the slider reaches the whole track.
   */
  import { untrack } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import TrackMap from '$components/library/places/TrackMap.svelte';
  import TrackTimeSlider from '$components/library/places/TrackTimeSlider.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import MoveToTrashButton from '$components/library/MoveToTrashButton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoAlong } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getTrackVideos } from '$lib/api_libraryVideo';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { TrackStore } from '$lib/library/trackStore.svelte';
  import { photoHref as viewerHref } from '$lib/library/viewerContext';
  import { createPager } from '$lib/pager.svelte';
  import { SLIDER_STEPS, formatUtc, pointIndexAt, timeAt } from '$lib/library/trackTime';

  /** What a served `source_kind` is called; an unknown kind shows as the server wrote it. */
  const SOURCES: Record<string, string> = { gpx: 'GPX file', video: 'Video' };

  const trackId = $derived(page.params.trackId ?? '');
  const store = new TrackStore();
  const mapMeta = new MapMetaStore();

  let slider = $state(0);
  $effect(() => {
    const id = trackId;
    untrack(() => {
      slider = 0;
      void store.load(id);
    });
  });
  $effect(() => {
    untrack(() => void mapMeta.load());
    return () => {
      store.dispose();
      mapMeta.dispose();
    };
  });

  const track = $derived(store.track);
  const from = $derived(track ? Date.parse(track.start_utc) : 0);
  const to = $derived(track ? Date.parse(track.end_utc) : 0);
  const at = $derived(timeAt(from, to, slider / SLIDER_STEPS));
  const position = $derived(store.points[pointIndexAt(store.points, at)] ?? null);
  const speed = $derived(position?.speed_mps);
  const altitude = $derived(position?.alt_m);

  // A GPX track lists the library's videos recorded along it; a video's own track plays that video.
  const videos = createPager<VideoAlong>({
    fetchPage: async (cursor) => {
      const res = await getTrackVideos(trackId, { cursor });
      return { items: res.videos, ...res };
    },
    keyOf: (v) => v.video_id,
  });
  const isGpx = $derived(!!track && track.video_id === null);
  $effect(() => {
    const id = trackId;
    if (isGpx) untrack(() => void videos.loadFirst());
    void id;
  });

  const videoHref = (videoId: string): string =>
    libraryHref(`/library/videos/${encodeURIComponent(videoId)}`);
  // The viewer walks the photos taken along this track, oldest first, as the list beside the map.
  const photoHref = (imageId: string): string =>
    viewerHref(imageId, { context: `track:${trackId}`, filter: NO_FILTER });
  const openPhoto = (imageId: string): void =>
    void goto(resolve(photoHref(imageId) as '/'));
</script>

<PageShell width="full">
  <PageHeader
    title={track?.title ?? 'Track'}
    description={track
      ? `${formatUtc(from)} to ${formatUtc(to)}, ${plural(track.n_points, 'point')}`
      : undefined}
  >
    {#snippet meta()}
      {#if track}
        <Chip>{SOURCES[track.source_kind] ?? track.source_kind}</Chip>
        {#if track.device}<Chip>{track.device}</Chip>{/if}
      {/if}
    {/snippet}
    {#snippet actions()}
      {#if track && !track.video_id}<MoveToTrashButton kind="track" id={trackId} />{/if}
      {#if track?.video_id}
        <a
          class="btn btn-primary touch:min-h-11"
          href={resolve(videoHref(track.video_id) as '/')}
          data-testid="track-play-video"
        >
          <Icon name="play" size={16} />Play the video
        </a>
      {/if}
      <a
        class="btn touch:min-h-11"
        href={resolve(libraryHref('/library/places?view=tracks') as '/')}
      >
        All tracks
      </a>
    {/snippet}
  </PageHeader>

  {#if store.status === 'loading'}
    <div class="@container">
      <div class="flex flex-col gap-4 @2xl:flex-row" data-testid="track-loading">
        <div class="h-80 @2xl:h-[65vh] @2xl:flex-1">
          <Skeleton block class="h-full" />
        </div>
        <div class="@2xl:w-80"><Skeleton lines={6} /></div>
      </div>
    </div>
  {:else if store.status === 'failed'}
    <ErrorState
      title="This track did not load"
      error={store.error}
      onretry={() => void store.load(trackId)}
    />
  {:else if track && store.points.length === 0 && track.photos_along.length === 0}
    <EmptyState
      icon="track"
      title="This track has nothing to show"
      description="The file holds no recorded positions and no photo was taken along it, so there is nothing to follow on the map."
    >
      {#snippet action()}
        <a
          class="btn btn-primary"
          href={resolve(libraryHref('/library/places?view=tracks') as '/')}
          data-testid="track-empty-back"
        >
          Show all tracks
        </a>
      {/snippet}
    </EmptyState>
  {:else if track}
    <!-- The screen sits in a pane beside the library sidebar, so the map and the side panel go
         side by side by the pane's own width (a container query), not the window's. -->
    <div class="@container">
      <div class="flex flex-col gap-4 @2xl:flex-row" data-testid="track-screen">
        <div class="flex h-80 flex-col @2xl:h-[65vh] @2xl:flex-1">
          {#if mapMeta.status === 'ready' && mapMeta.meta?.available}
            <TrackMap meta={mapMeta.meta} {track} {position} onpin={openPhoto} />
          {:else if mapMeta.status === 'failed'}
            <ErrorState
              title="The map did not load"
              message={mapMeta.error ?? undefined}
              onretry={() => void mapMeta.load()}
            />
          {:else if mapMeta.status === 'loading'}
            <Skeleton block class="h-full" />
          {:else}
            <EmptyState
              icon="map"
              title="No map for this library"
              description="The time slider and the photos along the track still work."
            />
          {/if}
        </div>

        <div class="flex flex-col gap-4 @2xl:w-80 @2xl:shrink-0">
          {#if store.points.length === 0}
            <p class="text-body text-fg-2" data-testid="track-no-points">
              This track has no points to follow.
            </p>
          {:else}
            <TrackTimeSlider
              {from}
              {to}
              value={slider}
              {at}
              onchange={(v) => (slider = v)}
            />
            {#if position}
              <p class="text-body text-fg-1 tabular-nums" data-testid="track-position">
                {formatUtc(Date.parse(position.t_utc))}{typeof speed === 'number'
                  ? `, speed ${speed.toLocaleString(undefined, { maximumFractionDigits: 1 })} m/s`
                  : ''}{typeof altitude === 'number'
                  ? `, altitude ${Math.round(altitude).toLocaleString()} m`
                  : ''}
              </p>
            {/if}
            {#if store.morePoints}
              <p
                class="text-meta text-fg-2"
                role="status"
                data-testid="track-more-points"
              >
                {store.pointsError
                  ? `Part of the track did not load: ${apiErrorText(store.pointsError)}`
                  : 'Reading the rest of the track'}
              </p>
            {/if}
          {/if}

          <section aria-labelledby="along-heading">
            <h2 id="along-heading" class="mb-2 text-title font-semibold text-fg-1">
              Photos along the track
              <span class="ml-1 text-meta font-normal text-fg-2 tabular-nums">
                {track.photos_along.length.toLocaleString()}
              </span>
            </h2>
            {#if track.photos_along.length === 0}
              <p class="text-body text-fg-2" data-testid="track-no-photos">
                No photos in this library were taken along this track.
              </p>
            {:else}
              <ul
                class="flex max-h-64 flex-col overflow-y-auto"
                data-testid="photos-along"
              >
                {#each track.photos_along as photo (photo.image_id)}
                  <li>
                    <a
                      class="flex items-center gap-2 rounded-control px-2 py-1.5 text-body text-fg-1 hover:bg-surface-2 touch:min-h-11"
                      href={resolve(photoHref(photo.image_id) as '/')}
                      data-testid="photo-along"
                      data-image-id={photo.image_id}
                    >
                      <Icon name="location" size={16} class="text-fg-3" />
                      <span class="tabular-nums">
                        Photo taken {formatUtc(Date.parse(photo.taken_utc))}
                      </span>
                    </a>
                  </li>
                {/each}
              </ul>
            {/if}
          </section>

          {#if isGpx}
            <section aria-labelledby="videos-heading" data-testid="videos-along-section">
              <h2 id="videos-heading" class="mb-2 text-title font-semibold text-fg-1">
                Videos along this track
                {#if videos.loaded}
                  <span class="ml-1 text-meta font-normal text-fg-2 tabular-nums">
                    {videos.totalText}
                  </span>
                {/if}
              </h2>
              {#if videos.loading}
                <Skeleton lines={2} />
              {:else if videos.error}
                <ErrorState
                  title="The videos along this track did not load"
                  message={videos.error}
                  onretry={() => void videos.loadFirst()}
                />
              {:else if videos.items.length === 0}
                <p class="text-body text-fg-2" data-testid="track-no-videos">
                  No videos in this library were taken along this track.
                </p>
              {:else}
                <ul
                  class="flex max-h-64 flex-col overflow-y-auto"
                  data-testid="videos-along"
                >
                  {#each videos.items as along (along.video_id)}
                    <li>
                      <a
                        class="flex items-center gap-2 rounded-control px-2 py-1.5 text-body text-fg-1 hover:bg-surface-2 touch:min-h-11"
                        href={resolve(videoHref(along.video_id) as '/')}
                        data-testid="video-along"
                        data-video-id={along.video_id}
                      >
                        <Icon name="video" size={16} class="shrink-0 text-fg-3" />
                        <span class="min-w-0">
                          <span class="block truncate" title={along.file_name}>
                            {along.file_name}
                          </span>
                          <span class="block text-meta text-fg-2 tabular-nums">
                            Starts {formatUtc(Date.parse(along.start_utc))}
                          </span>
                        </span>
                      </a>
                    </li>
                  {/each}
                </ul>
                {#if videos.hasMore}
                  <div class="flex justify-center py-2">
                    <Button
                      loading={videos.loadingMore}
                      class="touch:min-h-11"
                      data-testid="videos-more"
                      onclick={() => void videos.loadMore()}
                    >
                      Show more videos
                    </Button>
                  </div>
                {/if}
              {/if}
            </section>
          {/if}
        </div>
      </div>
    </div>
  {/if}
</PageShell>
