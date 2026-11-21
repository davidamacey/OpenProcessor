<script lang="ts">
  /**
   * Photos: the library's timeline, newest month first. The month counts load first and the
   * grid lays every month out from them; a month's photos load as it nears the screen. The
   * scrubber beside the grid jumps to any date.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import TimelineScrubber from '$components/library/TimelineScrubber.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { TimelineStore } from '$lib/library/timelineStore.svelte';
  import { projectHref } from '$lib/projectPaths';
  import { keyboardStore } from '$stores/keyboard.svelte';

  const store = new TimelineStore();
  $effect(() => {
    void store.load();
    return () => store.dispose();
  });

  let scroller = $state<HTMLDivElement | null>(null);
  let offsets = $state<number[]>([]);
  let scrollTop = $state(0);
  let viewport = $state(0);

  $effect(() => {
    keyboardStore.setScope('library');
  });

  // The position is read back at once, so a second key press steps on from the first one's
  // target instead of from where the scroll event has not yet reported.
  function onscrollto(y: number): void {
    if (!scroller) return;
    scroller.scrollTo({ top: y });
    scrollTop = scroller.scrollTop;
  }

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
    <div class="flex min-h-0 flex-1">
      <PhotoGrid {store} bind:scroller bind:offsets bind:scrollTop bind:viewport>
        {#snippet tile(photo, box)}
          <PhotoTile {photo} {box} onopen={open} />
        {/snippet}
      </PhotoGrid>
      <TimelineScrubber
        buckets={store.buckets}
        {offsets}
        {scrollTop}
        {viewport}
        {onscrollto}
      />
    </div>
  {/if}
</div>
