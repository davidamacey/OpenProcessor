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
  import Chip from '$components/ui/Chip.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import { TrackStore } from '$lib/library/trackStore.svelte';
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

  const photoHref = (imageId: string): string =>
    libraryHref(`/library/photo/${encodeURIComponent(imageId)}`);
  const openPhoto = (imageId: string): void =>
    void goto(resolve(photoHref(imageId) as '/'));
</script>

<PageShell width="full">
  <PageHeader
    title={track?.file_name ?? 'Track'}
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
      <a
        class="btn max-md:min-h-11"
        href={resolve(libraryHref('/library/places?view=tracks') as '/')}>All tracks</a
      >
    {/snippet}
  </PageHeader>

  {#if store.status === 'loading'}
    <div class="flex flex-col gap-4 md:flex-row" data-testid="track-loading">
      <div class="h-80 md:h-[65vh] md:flex-1"><Skeleton block class="h-full" /></div>
      <div class="md:w-80"><Skeleton lines={6} /></div>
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
          data-testid="track-empty-back">Show all tracks</a
        >
      {/snippet}
    </EmptyState>
  {:else if track}
    <div class="flex flex-col gap-4 md:flex-row" data-testid="track-screen">
      <div class="flex h-80 flex-col md:h-[65vh] md:flex-1">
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

      <div class="flex flex-col gap-4 md:w-80 md:shrink-0">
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
                ? `, ${speed.toLocaleString(undefined, { maximumFractionDigits: 1 })} m/s`
                : ''}{typeof altitude === 'number'
                ? `, ${Math.round(altitude).toLocaleString()} m high`
                : ''}
            </p>
          {/if}
          {#if store.morePoints}
            <p class="text-meta text-fg-2" role="status" data-testid="track-more-points">
              {store.pointsError
                ? `Part of the track did not load: ${apiErrorText(store.pointsError)}`
                : 'Reading the rest of the track'}
            </p>
          {/if}
        {/if}

        <section aria-labelledby="along-heading">
          <h2 id="along-heading" class="mb-2 text-title font-semibold text-fg-1">
            Photos along the track
            <span class="ml-1 text-meta font-normal text-fg-2 tabular-nums"
              >{track.photos_along.length.toLocaleString()}</span
            >
          </h2>
          {#if track.photos_along.length === 0}
            <p class="text-body text-fg-2" data-testid="track-no-photos">
              No photos in this library were taken along this track.
            </p>
          {:else}
            <ul class="flex max-h-64 flex-col overflow-y-auto" data-testid="photos-along">
              {#each track.photos_along as photo (photo.image_id)}
                <li>
                  <a
                    class="flex items-center gap-2 rounded-control px-2 py-1.5 text-body text-fg-1 hover:bg-surface-2 max-md:min-h-11"
                    href={resolve(photoHref(photo.image_id) as '/')}
                    data-testid="photo-along"
                    data-image-id={photo.image_id}
                  >
                    <Icon name="location" size={16} class="text-fg-3" />
                    <span class="tabular-nums"
                      >Photo taken {formatUtc(Date.parse(photo.taken_utc))}</span
                    >
                  </a>
                </li>
              {/each}
            </ul>
          {/if}
        </section>
      </div>
    </div>
  {/if}
</PageShell>
