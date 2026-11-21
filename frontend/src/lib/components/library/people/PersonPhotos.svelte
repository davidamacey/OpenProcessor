<script lang="ts">
  /**
   * The photos a person is in: the library's own timeline narrowed to the person (the served
   * `person` filter), so the months, the counts and the order are the server's. Selecting
   * photos brings up the library's bulk bar, with the same acts as the Photos screen.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { LibrarySelection } from '$lib/library/librarySelection.svelte';
  import { NO_FILTER, TimelineStore } from '$lib/library/timelineStore.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';

  interface Props {
    personId: string;
    /** What the person is called in the empty state. */
    name: string | null;
  }
  let { personId, name }: Props = $props();

  const filter = $derived({ ...NO_FILTER, person: [personId] });
  const store = new TimelineStore();
  const selection = new LibrarySelection(store);
  $effect(() => {
    selection.clear();
    void store.show(filter);
  });
  $effect(() => () => store.dispose());

  let busy = $state<string | null>(null);

  function press(photo: Tile, month: string, e: MouseEvent): void {
    const ref = { id: photo.image_id, month };
    if (e.shiftKey) selection.extendTo(ref);
    else if (e.ctrlKey || e.metaKey || !selection.empty) selection.toggle(ref);
    else
      void goto(
        resolve(
          libraryHref(`/library/photo/${encodeURIComponent(photo.image_id)}`) as '/',
        ),
      );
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
    <div
      class="grid grid-cols-2 gap-1 px-3 md:grid-cols-5 md:px-4"
      data-testid="photos-loading"
    >
      {#each Array.from({ length: 10 }, (_, i) => i) as i (i)}
        <Skeleton block class="aspect-[3/2]" />
      {/each}
    </div>
  {:else if store.status === 'failed'}
    <div class="px-3 md:px-4">
      <ErrorState
        title="The photos did not load"
        error={store.error}
        onretry={() => void store.load()}
      />
    </div>
  {:else if store.buckets.length === 0}
    <div class="px-3 md:px-4">
      <EmptyState
        icon="library"
        title="No photos of {name ?? 'this person'} yet"
        description="Photos of this person appear here once their faces are grouped."
      />
    </div>
  {:else}
    <PhotoGrid {store} endSpace={selection.empty ? 0 : 72}>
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
