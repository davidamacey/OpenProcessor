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
  import { afterNavigate, goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import FilterBar from '$components/library/FilterBar.svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGrid from '$components/library/PhotoGrid.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import TimelineScrubber from '$components/library/TimelineScrubber.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { Snippet } from 'svelte';
  import type {
    LibraryFilter,
    PhotoTile as Tile,
    LibrarySelection as WireSelection,
  } from '$contracts/ts/libraryWire';
  import { getTimelineLocate, type TimelineOrder } from '$lib/api_library';
  import { pluralTotal } from '$lib/format/count';
  import { barClearance } from '$lib/library/barClearance.svelte';
  import { ACTS } from '$lib/library/bulkActions';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { rememberOpened, takeAnchor } from '$lib/library/gridAnchor';
  import { LibrarySelection, type PhotoRef } from '$lib/library/librarySelection.svelte';
  import { libraryPathOf } from '$lib/library/libraryUrl';
  import { TimelineStore } from '$lib/library/timelineStore.svelte';
  import { photoHref } from '$lib/library/viewerContext';
  import { keyboardStore } from '$stores/keyboard.svelte';

  interface Props {
    title: string;
    /** A line under the title when the list has photos, beside their count. */
    help?: string;
    filter: LibraryFilter;
    order?: TimelineOrder;
    /** Buttons beside the title. */
    actions?: Snippet;
    /** The screen's own filter chips, in the filter bar under the title. */
    chips?: Snippet;
    /** What the list says and offers when it holds no photos. */
    empty: Snippet;
    /** Acts of this list alone, shown over the grid while photos are selected. They run
     *  through `run` and so get the served count, Undo and the refresh. */
    selectionActs?: Snippet<[{ run: (act: Act) => Promise<void>; busy: boolean }]>;
    /** The served title of a failed read. */
    failedTitle: string;
  }
  let {
    title,
    help,
    filter,
    order,
    actions,
    chips,
    empty,
    selectionActs,
    failedTitle,
  }: Props = $props();

  // svelte-ignore state_referenced_locally
  const store = new TimelineStore(filter, order);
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

  function onscrollto(y: number): void {
    if (!scroller) return;
    scroller.scrollTo({ top: y });
    scrollTop = scroller.scrollTop;
  }

  // Where the grid scrolls to on the way back from the viewer: the photo it was showing (the one
  // opened, or one stepped to). See `$lib/library/gridAnchor`.
  const listKey = (): string => page.url.pathname + page.url.search;
  let restore = $state<{ imageId: string; month: string; offset: number | null } | null>(
    null,
  );
  afterNavigate(({ from }) => {
    // Taken on every arrival so a record never outlives the visit it was made for.
    const anchor = takeAnchor(listKey());
    const fromViewer =
      from?.url && libraryPathOf(from.url.pathname)?.startsWith('/library/photo/');
    if (!anchor || !fromViewer) return;
    if (anchor.month !== null) {
      restore = { imageId: anchor.imageId, month: anchor.month, offset: anchor.offset };
      return;
    }
    // A photo stepped to in the viewer: the server says which month it is in.
    getTimelineLocate({ ...filter, image_id: anchor.imageId, granularity: 'month' }).then(
      (where) =>
        (restore = { imageId: anchor.imageId, month: where.bucket, offset: null }),
      () => {
        // A photo that left the list (trashed in the viewer): the grid opens at the top.
      },
    );
  });

  // The viewer walks this list: its arrows and filmstrip are the neighbours in the same filter.
  function open(photo: Tile, month: string): void {
    const tileTop = tileEl(photo.image_id)?.getBoundingClientRect().top;
    const gridTop = scroller?.getBoundingClientRect().top;
    rememberOpened({
      listKey: listKey(),
      imageId: photo.image_id,
      month,
      offset: tileTop === undefined || gridTop === undefined ? 0 : tileTop - gridTop,
    });
    void goto(resolve(photoHref(photo.image_id, { context: 'timeline', filter }) as '/'));
  }

  function tileEl(id: string): HTMLElement | null {
    return (
      scroller?.querySelector<HTMLElement>(`[data-image-id="${CSS.escape(id)}"]`) ?? null
    );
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

<div class="flex h-full min-h-0 flex-col" data-testid="timeline">
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      {title}
      description={store.status === 'ready' && store.total > 0
        ? [pluralTotal(store.shownTotal.total, store.shownTotal.capped, 'photo'), help]
            .filter(Boolean)
            .join(' · ')
        : undefined}
      {actions}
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
    <div class="px-4 md:px-gutter">
      <ErrorState
        title={failedTitle}
        error={store.error}
        onretry={() => void store.load()}
      />
    </div>
  {:else if store.buckets.length === 0}
    <div class="px-4 md:px-gutter">{@render empty()}</div>
  {:else}
    <div class="flex min-h-0 flex-1">
      <PhotoGrid
        {store}
        bind:scroller
        bind:offsets
        bind:scrollTop
        bind:viewport
        {restore}
        onrestored={() => (restore = null)}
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
            aria-label="{on ? 'Deselect' : 'Select'} month, all of {bucket.label}"
            data-testid="select-month"
            onclick={() => selection.toggleMonth(bucket.key)}
            >{on ? 'Deselect month' : 'Select month'}</Button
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
