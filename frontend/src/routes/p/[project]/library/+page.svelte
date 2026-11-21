<script lang="ts">
  /**
   * Photos: the library's timeline, newest month first. The month counts load first and the
   * grid lays every month out from them; a month's photos load as it nears the screen.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { TimelineStore } from '$lib/library/timelineStore.svelte';
  import { projectHref } from '$lib/projectPaths';

  const store = new TimelineStore();
  $effect(() => {
    void store.load();
    return () => store.dispose();
  });

  function open(photo: Tile): void {
    void goto(
      resolve(libraryHref(`/library/photo/${encodeURIComponent(photo.image_id)}`) as '/'),
    );
  }
</script>

<div class="flex h-full min-h-0 flex-col" data-testid="timeline">
  <div class="px-3 pt-4 md:px-4">
    <PageHeader
      title="Photos"
      description={store.status === 'ready' && store.total > 0
        ? plural(store.total, 'photo')
        : undefined}
    />
  </div>

  {#if store.status === 'loading'}
    <div
      class="grid grid-cols-2 gap-1 px-3 md:grid-cols-5 md:px-4"
      data-testid="timeline-loading"
    >
      {#each Array.from({ length: 15 }, (_, i) => i) as i (i)}
        <Skeleton block class="aspect-[3/2]" />
      {/each}
    </div>
  {:else if store.status === 'failed'}
    <div class="px-3 md:px-4">
      <ErrorState
        title="Your photos did not load"
        error={store.error}
        onretry={() => void store.load()}
      />
    </div>
  {:else if store.buckets.length === 0}
    <div class="px-3 md:px-4">
      <EmptyState
        icon="library"
        title="No photos yet"
        description="Photos you add to this library appear here, newest first."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(projectHref('/ingest'))}>Add photos</a>
        {/snippet}
      </EmptyState>
    </div>
  {:else}
    <PhotoGrid {store}>
      {#snippet tile(photo, box)}
        <PhotoTile {photo} {box} onopen={open} />
      {/snippet}
    </PhotoGrid>
  {/if}
</div>
