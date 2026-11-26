<script lang="ts">
  /**
   * Search: words and filters in one place. The box suggests as you type (a place, a keyword, an
   * album, an object, a camera, text in photos); a picked suggestion becomes a filter chip, and
   * the facets beside the results (year, objects, country, camera, lens, keyword) narrow the
   * search by a press. The words, the chips and the facets are all in the address, so a search
   * can be shared and the Back button steps through it. Results are the library's photos in the
   * served order, in the timeline's tile; selecting brings up the same bulk bar.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ClassChip from '$components/library/ClassChip.svelte';
  import FilterBar from '$components/library/FilterBar.svelte';
  import FilterChip from '$components/library/FilterChip.svelte';
  import FilterClearAll from '$components/library/FilterClearAll.svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import FacetPanel from '$components/library/search/FacetPanel.svelte';
  import SearchBar from '$components/library/search/SearchBar.svelte';
  import SearchGrid from '$components/library/search/SearchGrid.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { LibraryFilter, SearchTile, SuggestItem } from '$contracts/ts/libraryWire';
  import { getSearch } from '$lib/api_libraryPlaces';
  import {
    applySuggestion,
    filterTerms,
    termText,
    toggleFacet,
    valuesOf,
    type FacetFieldName,
  } from '$lib/library/facets';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { FacetsStore } from '$lib/library/facetsStore.svelte';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { LibrarySelection } from '$lib/library/librarySelection.svelte';
  import { SEARCH_SCOPE, SearchReturn } from '$lib/library/searchReturn.svelte';
  import { searchHref, searchStateOf, type SearchState } from '$lib/library/searchUrl';
  import { photoHref } from '$lib/library/viewerContext';
  import { SuggestStore } from '$lib/library/suggestStore.svelte';
  import { createPager } from '$lib/pager.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { untrack } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';

  /** Photos read per page of results. */
  const PAGE_SIZE = 100;
  /** The month a searched photo is selected under (the selection keys photos by month). */
  const SCOPE = SEARCH_SCOPE;
  /** The facet field that names the values of a suggestion's filter term. */
  const NAMED_BY: Record<'place' | 'person', string> = {
    place: 'place_country',
    person: 'person',
  };

  const search = $derived(searchStateOf(page.url));

  // The box starts from the address and follows it; typing overwrites it until the next search.
  let words = $derived(search.q);

  // Names the server gave to values the person picked (a place key's name), kept for the chips.
  const picked = new SvelteMap<string, string>();
  const facets = new FacetsStore();
  const suggest = new SuggestStore();
  $effect(() => () => {
    facets.dispose();
    suggest.close();
  });

  function labelOf(field: string, value: string): string | undefined {
    const served = facets.facets
      ? valuesOf(facets.facets, field as FacetFieldName).find((v) => v.value === value)
      : undefined;
    return served?.label ?? picked.get(`${field}:${value}`);
  }
  const terms = $derived(filterTerms(search.filter, labelOf));
  const searching = $derived(search.q !== '' || terms.length > 0);

  let echo = $state<string | null>(null);
  const results = createPager<SearchTile>({
    fetchPage: async (cursor) => {
      const state = search;
      const res = await getSearch({
        ...state.filter,
        q: state.q || null,
        cursor,
        limit: PAGE_SIZE,
      });
      if (cursor === null) echo = res.query_echo;
      return {
        items: res.photos,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.image_id,
  });

  // The footer of the filters drawer says what pressing it shows: the photos found so far.
  const showLabel = $derived(
    results.loaded && results.total > 0
      ? `Show ${results.totalText} ${results.total === 1 && !results.totalCapped ? 'photo' : 'photos'}`
      : 'Done',
  );

  let resultsEl = $state<HTMLDivElement | null>(null);
  const searchReturn = new SearchReturn(() => resultsEl);
  const selection = new LibrarySelection({ buckets: [], photosOf: () => null });
  let busy = $state<string | null>(null);
  let filtersOpen = $state(false);

  // Only the address starts a read; what the reads themselves touch must not restart them.
  $effect(() => {
    const state = search;
    const run = searching;
    untrack(() => {
      selection.clear();
      void facets.show(state.filter);
      if (run) void results.loadFirst();
    });
  });

  function go(state: SearchState): void {
    void goto(resolve(searchHref(state) as '/'));
  }
  const withFilter = (filter: LibraryFilter): SearchState => ({ q: search.q, filter });

  function onpick(item: SuggestItem): void {
    for (const key of ['place', 'person'] as const) {
      const values = item.filter[key];
      if (values?.length === 1) picked.set(`${NAMED_BY[key]}:${values[0]}`, item.label);
    }
    if (item.filter.album) picked.set(`album:${item.filter.album}`, item.label);
    words = '';
    go({ q: '', filter: applySuggestion(search.filter, item.filter) });
  }

  function ontoggle(field: FacetFieldName, value: string): void {
    const label = facets.facets
      ? valuesOf(facets.facets, field).find((v) => v.value === value)?.label
      : undefined;
    if (label) picked.set(`${field}:${value}`, label);
    go(withFilter(toggleFacet(search.filter, field, value)));
  }

  // The viewer walks the ranked results: it asks the server for the same search.
  function open(photo: SearchTile): void {
    searchReturn.opened(photo.image_id);
    void goto(
      resolve(
        photoHref(photo.image_id, {
          context: 'search',
          filter: search.filter,
          ...(search.q ? { q: search.q } : {}),
        }) as '/',
      ),
    );
  }

  // Back from the viewer: read on until the photo it was left on is in the list, then scroll to it.
  $effect(() => {
    if (!results.loaded || results.items.length === 0) return;
    untrack(
      () =>
        void searchReturn.settle(
          (id) => results.items.some((p) => p.image_id === id),
          () => results.hasMore,
          () => results.loadMore(),
        ),
    );
  });

  function press(photo: SearchTile, e: MouseEvent): void {
    const ref = { id: photo.image_id, month: SCOPE };
    if (e.shiftKey || e.ctrlKey || e.metaKey || !selection.empty) selection.toggle(ref);
    else open(photo);
  }

  function focusedPhoto(): { id: string; month: string } | null {
    const el = document.activeElement?.closest<HTMLElement>('[data-image-id]');
    return el ? { id: el.dataset.imageId!, month: SCOPE } : null;
  }

  async function act(id: string, chosen: Act): Promise<void> {
    if (busy || selection.empty) return;
    busy = id;
    const ok = await runAct(chosen, selection.parts(search.filter), () => {
      void results.loadFirst();
    });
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

<div class="flex h-full min-h-0 flex-col" data-testid="search-screen">
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      title="Search"
      description={searching && results.loaded && results.total > 0
        ? `${results.totalText} ${results.total === 1 && !results.totalCapped ? 'photo' : 'photos'}`
        : undefined}
    >
      {#snippet actions()}
        <Button
          icon="funnel"
          class="md:hidden"
          aria-haspopup="dialog"
          data-testid="open-facets"
          onclick={() => (filtersOpen = true)}
          >{terms.length > 0 ? `Filters (${terms.length})` : 'Filters'}</Button
        >
      {/snippet}
    </PageHeader>
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        {selection}
        {busy}
        onact={(id, chosen) => void act(id, chosen)}
        parts={() => selection.parts(search.filter)}
      />
    </div>
  </PageShell>

  <div class="px-4 pb-3 md:px-gutter">
    <SearchBar
      bind:value={words}
      {suggest}
      onsearch={(q) => go({ q, filter: search.filter })}
      {onpick}
    />
  </div>

  <FilterBar filter={search.filter}>
    {#each terms as term (term.id)}
      {#if term.kind === 'class'}
        <ClassChip className={term.label} onremove={() => go(withFilter(term.without))} />
      {:else}
        <FilterChip text={termText(term)} onremove={() => go(withFilter(term.without))} />
      {/if}
    {/each}
    <FilterClearAll
      count={terms.length}
      onclear={() => go({ q: search.q, filter: NO_FILTER })}
    />
  </FilterBar>

  <div class="flex min-h-0 flex-1">
    <div
      bind:this={resultsEl}
      class="min-w-0 flex-1 overflow-y-auto px-4 pb-6 md:px-gutter"
      style:padding-bottom={clearPadding()}
      data-testid="search-results"
    >
      {#if !searching}
        <EmptyState
          icon="search"
          title="Search your photos"
          description="Type words such as a place or an object, or pick a filter beside the box. Suggestions appear as you type."
        />
      {:else if results.loading}
        <div data-testid="search-loading"><PhotoGridSkeleton /></div>
      {:else if results.error}
        <ErrorState
          title="The search did not finish"
          message={results.error}
          onretry={() => void results.loadFirst()}
        />
      {:else if results.items.length === 0}
        <EmptyState
          icon="search"
          title="No photos match"
          description="Try other words, or take a filter out."
        >
          {#snippet action()}
            <a class="btn" href={resolve(libraryHref('/library/search') as '/')}
              >Clear the search</a
            >
          {/snippet}
        </EmptyState>
      {:else}
        {#if echo}
          <p class="mb-2 text-body text-fg-2" data-testid="search-echo">
            Showing photos for {echo}
          </p>
        {/if}
        <SearchGrid photos={results.items}>
          {#snippet tile(photo, box)}
            <PhotoTile
              {photo}
              {box}
              month={SCOPE}
              selected={selection.has({ id: photo.image_id, month: SCOPE })}
              selecting={!selection.empty}
              onpress={(e) => press(photo, e)}
              oncheck={() => selection.toggle({ id: photo.image_id, month: SCOPE })}
            />
          {/snippet}
        </SearchGrid>
        {#if results.hasMore}
          <div class="flex justify-center py-4">
            <Button
              loading={results.loadingMore}
              data-testid="search-more"
              onclick={() => void results.loadMore()}>Show more photos</Button
            >
          </div>
        {/if}
      {/if}
    </div>
    <aside
      class="hidden w-72 shrink-0 overflow-y-auto border-l border-line md:block"
      aria-label="Facets"
    >
      <FacetPanel
        facets={facets.facets}
        status={facets.status}
        error={facets.error}
        filter={search.filter}
        {ontoggle}
        onretry={() => void facets.show(search.filter)}
      />
    </aside>
  </div>
</div>

{#if filtersOpen}
  <Drawer label="Filters" side="right" onclose={() => (filtersOpen = false)}>
    <div class="flex min-h-full flex-col">
      <FacetPanel
        facets={facets.facets}
        status={facets.status}
        error={facets.error}
        filter={search.filter}
        {ontoggle}
        onretry={() => void facets.show(search.filter)}
      />
      <div
        class="sticky bottom-0 mt-auto flex gap-2 border-t border-line bg-surface-1 p-3"
        data-testid="facets-footer"
      >
        <Button
          variant="primary"
          class="flex-1"
          data-testid="facets-done"
          onclick={() => (filtersOpen = false)}>{showLabel}</Button
        >
        <Button
          disabled={terms.length === 0}
          title={terms.length === 0 ? 'No filters are on' : 'Remove every filter'}
          data-testid="facets-clear-all"
          onclick={() => go({ q: search.q, filter: NO_FILTER })}>Clear all</Button
        >
      </div>
    </div>
  </Drawer>
{/if}
