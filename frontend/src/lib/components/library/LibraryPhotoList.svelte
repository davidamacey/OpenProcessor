<script lang="ts">
  /**
   * A titled list of library photos, newest month first: the timeline of Photos and of every
   * collection screen (an album, a smart album, Recently added, Hidden, Archived). The month
   * counts load first and the grid lays every month out from them; a month's photos load as it
   * nears the screen. The scrubber beside the grid jumps to any date. Selecting (the check on a
   * tile, Ctrl or Cmd, Shift for a range, a month's Select, Space and Shift with the arrows)
   * brings up the bulk bar over the title; the keys act on the selection, or on the focused
   * photo when none. A screen supplies what is its own: the title, the buttons beside it, the
   * filter chips, what an empty list says and, while something is selected, the acts that
   * belong to this list alone (`selectionActs`).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import FilterBar from '$components/library/FilterBar.svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import TimelineScrubber from '$components/library/TimelineScrubber.svelte';
  import ZoomControl from '$components/library/ZoomControl.svelte';
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Popover from '$components/ui/Popover.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { onDestroy, type Snippet } from 'svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import type {
    LibraryFilter,
    MomentTile as Tile,
    LibrarySelection as WireSelection,
  } from '$contracts/ts/libraryWire';
  import { pinch } from '$lib/actions/pinch';
  import { ApiError } from '$lib/api_errors';
  import type { TimelineOrder } from '$lib/api_library';
  import { pluralTotal } from '$lib/format/count';
  import { barClearance } from '$lib/library/barClearance.svelte';
  import { ACTS } from '$lib/library/bulkActions';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { GridReturn } from '$lib/library/gridReturn.svelte';
  import { LibrarySelection, type PhotoRef } from '$lib/library/librarySelection.svelte';
  import { TimelineStore } from '$lib/library/timelineStore.svelte';
  import {
    zoomIn,
    zoomOf,
    zoomOut,
    zoomQuery,
    type Zoom,
  } from '$lib/library/timelineZoom';
  import { tileHref } from '$lib/library/viewerContext';
  import { keyboardStore } from '$stores/keyboard.svelte';

  interface Props {
    title: string;
    /** A line under the title when the list has photos, beside their count. */
    help?: string;
    /** The page this list hangs under: the one back link above the title. */
    back?: { label: string; href: string };
    filter: LibraryFilter;
    order?: TimelineOrder;
    /** Buttons beside the title. */
    actions?: Snippet;
    /** A block under the title, above the filter bar (the Today card of Photos). */
    top?: Snippet;
    /** The screen's own filter chips, in the filter bar under the title. */
    chips?: Snippet;
    /** What the list says and offers when it holds no photos. */
    empty: Snippet;
    /** Acts of this list alone, shown over the grid while photos are selected. They run
     *  through `run` and so get the served count, Undo and the refresh. */
    selectionActs?: Snippet<[{ run: (act: Act) => Promise<void>; busy: boolean }]>;
    /** The served title of a failed read. */
    failedTitle: string;
    /** Takes the filters off. A read the server refused while filters are on offers it beside
     *  Retry, because asking again with the same filters is refused again. */
    onclearfilters?: () => void;
    /** What the count counts, singular: `photo` unless the list holds one kind of item. */
    noun?: string;
  }
  const phone = new MediaQuery('max-width: 767px');
  let {
    title,
    help,
    back,
    filter,
    order,
    actions,
    top,
    chips,
    empty,
    selectionActs,
    failedTitle,
    onclearfilters,
    noun = 'photo',
  }: Props = $props();

  const zoom = $derived(zoomOf(page.url.searchParams));
  // svelte-ignore state_referenced_locally
  const store = new TimelineStore(filter, order, zoom);
  const selection = new LibrarySelection(store);
  // A refusal (a 4xx) names what the server will not do; asking again changes nothing.
  const refused = $derived(
    store.error instanceof ApiError &&
      store.error.status >= 400 &&
      store.error.status < 500,
  );
  // The photo that was on screen when the zoom changed: the new level scrolls back to it.
  let keepInView: string | null = null;
  // Opening the screen shows the last visit to this list at once; a zoom or filter change reads anew.
  let opening = true;
  $effect(() => {
    selection.clear();
    const photo = keepInView;
    keepInView = null;
    const restore = opening;
    opening = false;
    void store
      .show(filter, zoom, { restore })
      .then(() => photo && gridReturn.follow(photo));
  });
  // The photo the viewer returns to is placed exactly; the kept scroll position yields to it.
  $effect(() => {
    if (gridReturn.restore) store.restoredScroll = null;
  });
  onDestroy(() => store.remember(scrollTop));
  const setZoom = (next: Zoom): void => {
    if (next === zoom) return;
    keepInView = firstVisiblePhoto();
    void goto(resolve(zoomQuery(page.url, next) as '/'), { reset: false });
  };
  const zoomName: Record<Zoom, string> = { year: 'year', month: 'month', day: 'day' };
  $effect(() => () => store.dispose());

  let scroller = $state<HTMLDivElement | null>(null);
  let offsets = $state<number[]>([]);
  let scrollTop = $state(0);
  let viewport = $state(0);
  let busy = $state<string | null>(null);

  function onscrollto(y: number): void {
    if (!scroller) return;
    scroller.scrollTo({ top: y });
    scrollTop = scroller.scrollTop;
  }

  // Where the grid scrolls to on the way back from the viewer: the photo it was showing (the one
  // opened, or one stepped to).
  const gridReturn = new GridReturn(
    () => filter,
    () => scroller,
    () => zoom,
  );

  // The viewer walks this list: its arrows and filmstrip are the neighbours in the same filter
  // and order.
  function open(photo: Tile, month: string): void {
    gridReturn.opened(photo.image_id, month);
    void goto(resolve(tileHref(photo, { context: 'timeline', filter, order }) as '/'));
  }

  function press(photo: Tile, month: string, e: MouseEvent): void {
    const ref = { id: photo.image_id, month };
    if (e.shiftKey) selection.extendTo(ref);
    else if (e.ctrlKey || e.metaKey || !selection.empty) selection.toggle(ref);
    else open(photo, month);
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

  function firstVisiblePhoto(): string | null {
    if (!scroller) return null;
    const top = scroller.getBoundingClientRect().top;
    const tiles = scroller.querySelectorAll<HTMLElement>('[data-image-id]');
    for (const tile of tiles) {
      if (tile.getBoundingClientRect().bottom > top) return tile.dataset.imageId ?? null;
    }
    return null;
  }

  async function run(id: string, chosen: Act): Promise<void> {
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
      ...(['+', 'shift++', '='] as const).map((key) =>
        keyboardStore.register(
          key,
          () => setZoom(zoomIn(zoom)),
          'library',
          'Zoom in the timeline (year, month, day)',
        ),
      ),
      keyboardStore.register(
        '-',
        () => setZoom(zoomOut(zoom)),
        'library',
        'Zoom out the timeline (day, month, year)',
      ),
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
          () => void run(id, ACTS[id]),
          'library',
        ),
      ),
    ];
    return () => offs.forEach((off) => off());
  });
</script>

{#snippet phoneHelp()}
  <Popover
    label="About this list"
    panelClass="w-72 p-3"
    rootClass="inline-block align-middle"
  >
    {#snippet trigger({ attrs })}
      <Button
        size="sm"
        variant="ghost"
        icon="info"
        aria-label="About this list"
        class="touch:min-h-11 touch:min-w-11"
        data-testid="list-help-open"
        {...attrs}
      />
    {/snippet}
    <p class="text-meta text-fg-2" data-testid="list-help">{help}</p>
  </Popover>
{/snippet}
{#snippet headerActions()}
  {@render actions?.()}
  {#if store.status !== 'ready' || store.buckets.length > 0}
    <TileSizeSlider family="timeline" />
    <ZoomControl {zoom} onchange={setZoom} />
  {/if}
{/snippet}

<div class="flex h-full min-h-0 w-full max-w-page-wide flex-col" data-testid="timeline">
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      {title}
      {back}
      actions={headerActions}
      description={store.status === 'ready' && store.total > 0
        ? [
            pluralTotal(store.shownTotal.total, store.shownTotal.capped, noun),
            // On a phone the pinned header is the count alone (the sentence under it took three
            // lines of a 640 px window the photos need); the help is behind the info button.
            phone.current ? null : help,
          ]
            .filter(Boolean)
            .join(' · ')
        : undefined}
      meta={phone.current && help && store.status === 'ready' && store.total > 0
        ? phoneHelp
        : undefined}
    />
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        {selection}
        {busy}
        onact={(id, chosen) => void run(id, chosen)}
        parts={() => selection.parts(filter)}
      />
    </div>
  </PageShell>

  {#if top}
    <div class="px-4 md:px-gutter">{@render top()}</div>
  {/if}

  {#if selectionActs && !selection.empty}
    <div
      class="flex flex-wrap items-center gap-2 px-4 pb-2 md:px-gutter"
      role="toolbar"
      aria-label="Acts on the selected photos in this list"
      data-testid="list-selection-acts"
    >
      {@render selectionActs({ run: (act) => run('list-act', act), busy: busy !== null })}
    </div>
  {/if}

  <FilterBar {filter}>{@render chips?.()}</FilterBar>

  {#if store.status === 'loading'}
    <div class="px-4 md:px-gutter" data-testid="timeline-loading">
      <PhotoGridSkeleton />
    </div>
  {:else if store.status === 'failed'}
    {#snippet clearFilters()}
      <Button
        size="sm"
        icon="x"
        data-testid="list-clear-filters"
        onclick={onclearfilters}
      >
        Take the filters off
      </Button>
    {/snippet}
    <div class="px-4 md:px-gutter">
      <ErrorState
        title={failedTitle}
        error={store.error}
        onretry={() => void store.load()}
        action={onclearfilters && refused ? clearFilters : undefined}
      />
    </div>
  {:else if store.buckets.length === 0}
    <div class="px-4 md:px-gutter">{@render empty()}</div>
  {:else}
    <div
      class="flex min-h-96 flex-1 touch-pan-y"
      use:pinch={{
        onpinch: (dir) => setZoom(dir === 'in' ? zoomIn(zoom) : zoomOut(zoom)),
      }}
    >
      <PhotoGrid
        {store}
        bind:scroller
        bind:offsets
        bind:scrollTop
        bind:viewport
        restore={gridReturn.restore}
        initialScrollTop={store.restoredScroll}
        onrestored={() => (gridReturn.restore = null)}
        onextend={extend}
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
            aria-label="{on ? 'Deselect' : 'Select'} {zoomName[
              zoom
            ]}, all of {bucket.label}"
            data-testid="select-month"
            onclick={() => selection.toggleMonth(bucket.key)}
          >
            {on ? 'Deselect' : 'Select'}
            {zoomName[zoom]}
          </Button>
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
