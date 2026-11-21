<script lang="ts">
  /**
   * Photos: the library's timeline, newest month first. The month counts load first and the
   * grid lays every month out from them; a month's photos load as it nears the screen. The
   * scrubber beside the grid jumps to any date. Selecting (the check on a tile, Ctrl or Cmd,
   * Shift for a range, a month's Select, Space and Shift with the arrows) brings up the bulk bar
   * over the title; the keys act on the selection, or on the focused photo when none. The URL
   * may narrow the timeline to object classes (`?class=`), shown as chips in the filter bar.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ClassChip from '$components/library/ClassChip.svelte';
  import FilterBar from '$components/library/FilterBar.svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import TimelineScrubber from '$components/library/TimelineScrubber.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    PhotoTile as Tile,
    LibrarySelection as WireSelection,
  } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { ACTS } from '$lib/library/bulkActions';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { filterOf, libraryHref, withoutClass } from '$lib/library/libraryUrl';
  import { LibrarySelection, type PhotoRef } from '$lib/library/librarySelection.svelte';
  import { TimelineStore } from '$lib/library/timelineStore.svelte';
  import { projectHref } from '$lib/projectPaths';
  import { keyboardStore } from '$stores/keyboard.svelte';

  const filter = $derived(filterOf(page.url));
  const store = new TimelineStore();
  const selection = new LibrarySelection(store);
  $effect(() => {
    selection.clear();
    void store.show(filter);
  });
  $effect(() => () => store.dispose());

  let scroller = $state<HTMLDivElement | null>(null);
  let offsets = $state<number[]>([]);
  let scrollTop = $state(0);
  let viewport = $state(0);
  let busy = $state<string | null>(null);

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

  function press(photo: Tile, month: string, e: MouseEvent): void {
    const ref = { id: photo.image_id, month };
    if (e.shiftKey) selection.extendTo(ref);
    else if (e.ctrlKey || e.metaKey || !selection.empty) selection.toggle(ref);
    else open(photo);
  }

  function check(photo: Tile, month: string, e: MouseEvent): void {
    const ref = { id: photo.image_id, month };
    if (e.shiftKey) selection.extendTo(ref);
    else selection.toggle(ref);
  }

  function extend(from: PhotoRef, to: PhotoRef): void {
    if (selection.empty) selection.toggle(from);
    selection.extendTo(to);
  }

  function focusedPhoto(): PhotoRef | null {
    const el = document.activeElement?.closest<HTMLElement>('[data-image-id]');
    return el ? { id: el.dataset.imageId!, month: el.dataset.month! } : null;
  }

  async function act(id: string, chosen: Act): Promise<void> {
    if (busy) return;
    const focused = focusedPhoto();
    const parts: WireSelection[] = !selection.empty
      ? selection.parts(filter)
      : focused
        ? [{ image_ids: [focused.id], filter: null, buckets: null }]
        : [];
    if (parts.length === 0) return;
    busy = id;
    const ok = await runAct(chosen, parts, () => void store.refresh());
    busy = null;
    if (ok) selection.clear();
  }

  $effect(() => {
    keyboardStore.setScope('library');
    const offs = [
      keyboardStore.registerAction(
        'library.toggle_select',
        () => {
          const focused = focusedPhoto();
          if (!focused) return false;
          selection.toggle(focused);
        },
        'library',
      ),
      keyboardStore.registerAction(
        'library.select_all',
        () => selection.selectAll(),
        'library',
      ),
      keyboardStore.registerAction(
        'library.escape',
        () => {
          if (selection.empty) return false;
          selection.clear();
        },
        'library',
      ),
      ...(['favourite', 'trash', 'pick', 'reject', 'unflag'] as const).map((id) =>
        keyboardStore.registerAction(
          `library.${id}`,
          () => void act(id, ACTS[id]),
          'library',
        ),
      ),
    ];
    return () => offs.forEach((off) => off());
  });
</script>

<div class="flex h-full min-h-0 flex-col" data-testid="timeline">
  <div class="relative px-3 pt-4 md:px-4">
    <PageHeader
      title="Photos"
      description={store.status === 'ready' && store.total > 0
        ? plural(store.total, 'photo')
        : undefined}
    />
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        {selection}
        {busy}
        onact={(id, chosen) => void act(id, chosen)}
        parts={() => selection.parts(filter)}
      />
    </div>
  </div>

  <FilterBar {filter}>
    {#if filter.class_name}
      {#each filter.class_name as name (name)}
        <ClassChip
          className={name}
          onremove={() => void goto(resolve(withoutClass(page.url, name) as '/'))}
        />
      {/each}
    {/if}
  </FilterBar>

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
  {:else if store.buckets.length === 0 && filter.class_name}
    <div class="px-3 md:px-4">
      <EmptyState
        icon="funnel"
        title="No photos match these filters"
        description="Take a filter out to see more photos."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}
            >Clear filters</a
          >
        {/snippet}
      </EmptyState>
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
      <PhotoGrid
        {store}
        bind:scroller
        bind:offsets
        bind:scrollTop
        bind:viewport
        onextend={extend}
        endSpace={selection.empty ? 0 : 72}
      >
        {#snippet tile(photo, box, month)}
          <PhotoTile
            {photo}
            {box}
            {month}
            selected={selection.has({ id: photo.image_id, month })}
            selecting={!selection.empty}
            onpress={(e) => press(photo, month, e)}
            oncheck={(e) => check(photo, month, e)}
          />
        {/snippet}
        {#snippet monthActions(bucket)}
          {@const on = selection.months.has(bucket.key)}
          <Button
            size="sm"
            variant="ghost"
            icon={on ? 'circle-check' : 'circle'}
            aria-pressed={on}
            aria-label="{on ? 'Deselect' : 'Select'} all of {bucket.label}"
            data-testid="select-month"
            onclick={() => selection.toggleMonth(bucket.key)}
            >{on ? 'Deselect' : 'Select'}</Button
          >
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
