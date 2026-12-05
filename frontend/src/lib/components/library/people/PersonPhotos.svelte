<script lang="ts">
  /**
   * The photos a person is in: the library's own timeline narrowed to the person (the served
   * `person` filter), so the months, the counts and the order are the server's. Selecting
   * photos brings up the library's bulk bar, with the same acts as the Photos screen.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { onDestroy } from 'svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { barClearance } from '$lib/library/barClearance.svelte';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { GridReturn } from '$lib/library/gridReturn.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { LibrarySelection } from '$lib/library/librarySelection.svelte';
  import { NO_FILTER, TimelineStore } from '$lib/library/timelineStore.svelte';
  import { photoHref } from '$lib/library/viewerContext';
  import { keyboardStore } from '$stores/keyboard.svelte';

  interface Props {
    personId: string;
    /** What the person is called in the empty state. */
    name: string | null;
    /** The served counts that decide the empty state's one next step. */
    suggested: number;
    faces: number;
    /** Set while this tab shows its empty state, so the header keeps the card's act as the only
     *  primary one. */
    empty?: boolean;
  }
  let { personId, name, suggested, faces, empty = $bindable(false) }: Props = $props();

  const filter = $derived({ ...NO_FILTER, person: [personId] });
  const base = $derived<`/library/people/${string}`>(
    `/library/people/${encodeURIComponent(personId)}`,
  );
  const store = new TimelineStore();
  const selection = new LibrarySelection(store);
  let opening = true;
  $effect(() => {
    selection.clear();
    const restore = opening;
    opening = false;
    void store.show(filter, undefined, { restore });
  });
  $effect(() => {
    if (gridReturn.restore) store.restoredScroll = null;
  });
  onDestroy(() => store.remember(scrollTop));
  $effect(() => () => store.dispose());
  $effect(() => {
    empty = store.status === 'ready' && store.buckets.length === 0;
    return () => (empty = false);
  });

  let busy = $state<string | null>(null);
  let scroller = $state<HTMLDivElement | null>(null);
  let scrollTop = $state(0);
  const gridReturn = new GridReturn(
    () => filter,
    () => scroller,
  );

  // The viewer walks the photos of this person, in the order the grid shows them.
  function open(photo: Tile, month: string): void {
    gridReturn.opened(photo.image_id, month);
    void goto(resolve(photoHref(photo.image_id, { context: 'timeline', filter }) as '/'));
  }

  function press(photo: Tile, month: string, e: MouseEvent): void {
    const ref = { id: photo.image_id, month };
    if (e.shiftKey) selection.extendTo(ref);
    else if (e.ctrlKey || e.metaKey || !selection.empty) selection.toggle(ref);
    else open(photo, month);
  }

  async function act(id: string, chosen: Act): Promise<void> {
    if (busy || selection.empty) return;
    busy = id;
    const ok = await runAct(chosen, selection.parts(filter), () => void store.refresh());
    busy = null;
    if (ok) selection.clear();
  }

  $effect(() => {
    keyboardStore.setScope('library');
    const offs = [
      keyboardStore.registerAction(
        'library.escape',
        () => {
          if (selection.empty) return false;
          selection.clear();
        },
        'library',
      ),
    ];
    return () => offs.forEach((off) => off());
  });
</script>

<div class="flex min-h-0 flex-1 flex-col" data-testid="person-photos">
  <LibraryBulkBar
    {selection}
    {busy}
    onact={(id, chosen) => void act(id, chosen)}
    parts={() => selection.parts(filter)}
  />
  {#if store.status === 'loading'}
    <div class="px-4 md:px-gutter" data-testid="photos-loading">
      <PhotoGridSkeleton />
    </div>
  {:else if store.status === 'failed'}
    <div class="px-4 md:px-gutter">
      <ErrorState
        title="The photos did not load"
        error={store.error}
        onretry={() => void store.load()}
      />
    </div>
  {:else if store.buckets.length === 0}
    <div class="px-4 md:px-gutter">
      <EmptyState
        icon="library"
        title="No photos of {name ?? 'this person'} yet"
        description="Photos of this person appear here once their faces are grouped."
      >
        {#snippet action()}
          {#if suggested > 0}
            <a
              class="btn btn-primary"
              href={resolve(libraryHref(`${base}/review`) as '/')}
              data-testid="person-empty-review"
            >
              Review {plural(suggested, 'suggestion')}
            </a>
          {:else if faces > 0}
            <a
              class="btn btn-primary"
              href={resolve(libraryHref(`${base}?tab=faces`) as '/')}
              data-testid="person-empty-faces"
            >
              Show faces
            </a>
          {/if}
        {/snippet}
      </EmptyState>
    </div>
  {:else}
    <PhotoGrid
      {store}
      bind:scroller
      bind:scrollTop
      restore={gridReturn.restore}
      initialScrollTop={store.restoredScroll}
      onrestored={() => (gridReturn.restore = null)}
      endSpace={barClearance.height}
    >
      {#snippet tile(photo, box, month)}
        <PhotoTile
          {photo}
          {box}
          {month}
          selected={selection.has({ id: photo.image_id, month })}
          selecting={!selection.empty}
          onpress={(e) => press(photo, month, e)}
          oncheck={(e) =>
            e.shiftKey
              ? selection.extendTo({ id: photo.image_id, month })
              : selection.toggle({ id: photo.image_id, month })}
        />
      {/snippet}
    </PhotoGrid>
  {/if}
</div>
