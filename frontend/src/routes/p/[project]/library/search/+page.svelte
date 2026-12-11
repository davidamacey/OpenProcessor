<script lang="ts">
  /**
   * Search: words and filters in one place. The box suggests as you type (a place, a keyword, an
   * album, an object, a camera, text in photos); a picked suggestion becomes a filter chip, and
   * the facets in the column titled Filters (year, objects, country, camera, lens, keyword; the
   * Filters button opens the same column in a drawer when the pane is narrow) narrow the
   * search by a press. The column also stands beside the "Search your photos" empty state: its
   * values and its colour, size and grouped filters are the way to start a search with no words. The words, the chips and the facets are all in the address, so a search
   * can be shared and the Back button steps through it. Results are the library's photos in the
   * served order, in the timeline's tile; selecting brings up the same bulk bar. One colour picked
   * with nothing else is the colour's own list, strongest first (`$lib/library/searchSource`).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ClassChip from '$components/library/ClassChip.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import FilterBar from '$components/library/FilterBar.svelte';
  import FilterChip from '$components/library/FilterChip.svelte';
  import FilterClearAll from '$components/library/FilterClearAll.svelte';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import {
    resultCount,
    resultKind,
    resultPlural,
    showingWords,
  } from '$lib/library/resultNoun';
  import BrowseFilters from '$components/library/search/BrowseFilters.svelte';
  import GroupedFilterDialog from '$components/library/search/GroupedFilterDialog.svelte';
  import SaveSearchDialog from '$components/library/search/SaveSearchDialog.svelte';
  import CollectionHits from '$components/library/search/CollectionHits.svelte';
  import FacetPanel from '$components/library/search/FacetPanel.svelte';
  import SavedSearchBar from '$components/library/search/SavedSearchBar.svelte';
  import SearchBar from '$components/library/search/SearchBar.svelte';
  import UnderstoodChips from '$components/library/search/UnderstoodChips.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import EncoderMismatchNotice from '$components/library/encoder/EncoderMismatchNotice.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import StageOffBanner from '$components/processing/StageOffBanner.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type {
    LibraryFilter,
    LibraryRule,
    PhotoTile,
    QueryChip,
    SuggestItem,
  } from '$contracts/ts/libraryWire';
  import { ask, askAnswer, understand } from '$lib/api_libraryPlaces';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import { saveSearch } from '$lib/api_libraryBrowse';
  import { deleteSmartAlbum } from '$lib/api_libraryCollections';
  import { apiErrorText } from '$lib/api_errors';
  import { toastStore } from '$stores/toast.svelte';
  import type { CollectionHit } from '$contracts/ts/libraryWire';
  import {
    applySuggestion,
    filterTerms,
    termText,
    toggleFacet,
    valuesOf,
    type FacetFieldName,
  } from '$lib/library/facets';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { identityTextWords as plateWords } from '$lib/identityText/wordsStore.svelte';
  import { ColourStore } from '$lib/library/colourStore.svelte';
  import { FacetsStore } from '$lib/library/facetsStore.svelte';
  import { encoderMismatchMessage } from '$lib/library/encoderMismatch';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { listKey } from '$lib/listCache';
  import { SEARCH_WORDS } from '$lib/library/pendingWords';
  import { SEARCH_SCOPE, SearchReturn } from '$lib/library/searchReturn.svelte';
  import { effectiveSearch, type Reading } from '$lib/library/searchReading';
  import { fetchSearchPage, viewerContextFor } from '$lib/library/searchSource';
  import { searchHref, searchStateOf, type SearchState } from '$lib/library/searchUrl';
  import { tileHref } from '$lib/library/viewerContext';
  import { SuggestStore } from '$lib/library/suggestStore.svelte';
  import { createPager } from '$lib/pager.svelte';
  import { untrack } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';

  /** Photos read per page of results. */
  const PAGE_SIZE = 100;
  /** The facet field that names the values of a suggestion's filter term. */
  const NAMED_BY: Record<'place' | 'person', string> = {
    place: 'place_country',
    person: 'person',
  };
  /** A question is read again this often while its job runs, and given up on after this long. */
  const ASK_POLL_MS = 1000;
  const ASK_WAIT_MS = 100_000;

  const search = $derived(searchStateOf(page.url));

  // What the sentence in the box was read as (`searchReading.ts`). It answers one address
  // (`key`: the words, the chips taken out, the readings chosen, question or not, retries); a facet
  // press keeps it, a new sentence replaces it.
  // Bumped by Retry on a failed question.
  let retries = $state(0);
  const readKey = $derived(
    JSON.stringify([
      search.q,
      search.drop,
      search.pick,
      search.apply,
      search.ask,
      retries,
    ]),
  );
  let reading = $state.raw<Reading | null>(null);
  const current = $derived(reading?.key === readKey ? reading : null);
  // The words and the filter that are searched; null while a sentence is being read and for a
  // question that failed (its error is shown, and no results pretend to answer it).
  const effective = $derived(effectiveSearch(search, current));
  const asked = $derived(effective ?? { q: search.q, filter: search.filter });
  // The served `questions` setting; null until read (the question switch stays away).
  let questions = $state<string | null>(null);
  // The switch follows the address: `ask=1` turns it on, and it is off again when `ask` leaves.
  let asking = $derived(search.ask);
  let ruleChip = $state.raw<QueryChip | null>(null);

  // The box starts from the address and follows it; typing overwrites it until the next search.
  let words = $derived(search.q);

  // Names the server gave to values the person picked (a place key's name), kept for the chips.
  const picked = new SvelteMap<string, string>();
  const facets = new FacetsStore();
  const colours = new ColourStore();
  const suggest = new SuggestStore();
  // A plate chip names its match with a served word.
  $effect(() => {
    if (search.filter.identity_text) void plateWords.ensure();
  });
  $effect(() => {
    void colours.load();
    return () => {
      facets.dispose();
      colours.dispose();
      suggest.close();
    };
  });

  function labelOf(field: string, value: string): string | undefined {
    if (field === 'colour') return colours.labelOf(value);
    const served = facets.facets
      ? valuesOf(facets.facets, field as FacetFieldName).find((v) => v.value === value)
      : undefined;
    return served?.label ?? picked.get(`${field}:${value}`);
  }
  const terms = $derived(filterTerms(search.filter, labelOf));
  const searching = $derived(
    effective === null ||
      effective.q !== '' ||
      filterTerms(effective.filter, () => undefined).length > 0,
  );

  let echo = $state<string | null>(null);
  // The collections whose words match, served with the first page only.
  let collections = $state.raw<CollectionHit[]>([]);
  // The served sentence when the library's photos are of another search model than the install's.
  let mismatch = $state<string | null>(null);
  // The colour whose list is shown, strongest first; null for a search.
  let ranked = $state<string | null>(null);
  const results = createPager<PhotoTile>({
    onReset: () => (mismatch = null),
    fetchPage: async (cursor) => {
      const res = await fetchSearchPage(effective ?? search, cursor, PAGE_SIZE).catch(
        (e: unknown) => {
          mismatch = encoderMismatchMessage(e);
          throw e;
        },
      );
      if (cursor === null) {
        echo = res.echo;
        collections = res.collections;
        ranked = res.ranked;
      }
      return {
        items: res.photos,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.image_id,
    cacheKey: () =>
      listKey('/library/search', {
        search: JSON.stringify([
          effective?.q ?? search.q,
          effective?.filter ?? search.filter,
          effective?.language ?? null,
        ]),
      }),
  });

  // The words follow what was found: photos, videos, or items for a mix.
  const kind = $derived(resultKind(results.items));
  const foundCount = $derived(
    resultCount(kind, results.totalText, results.total === 1 && !results.totalCapped),
  );

  // The footer of the filters drawer says what pressing it shows: the results found so far.
  const showLabel = $derived(
    results.loaded && results.total > 0 ? `Show ${foundCount}` : 'Done',
  );

  let resultsEl = $state<HTMLDivElement | null>(null);
  let grid = $state<FlatPhotoGrid>();
  const searchReturn = new SearchReturn(() => resultsEl);

  // The viewer walks the ranked results: it asks the server for the same search, or for the
  // colour's list by strength when that is what the results are.
  function open(photo: { image_id: string; moment?: { t_s: number } | null }): void {
    searchReturn.opened(photo.image_id);
    void goto(resolve(tileHref(photo, viewerContextFor(asked)) as '/'));
  }

  // The first read failed; a page read later that failed is shown at the foot of the list instead.
  const failedFirst = $derived(results.error !== null && results.items.length === 0);
  const list = new FlatPhotoList(
    SEARCH_SCOPE,
    () => asked.filter,
    () => void results.loadFirst(),
    open,
  );
  let filtersOpen = $state(false);
  let savingSearch = $state(false);
  let groupOpen = $state(false);

  /** What "Save this search" keeps, in the words the chips already use. */
  const savedSummary = $derived(
    [
      asked.q ? `Words: ${asked.q}` : null,
      ...(current?.understood?.chips.map((c) => c.label) ?? []),
      ...terms.map(termText),
    ]
      .filter((part) => part !== null)
      .join(' · '),
  );

  async function saveThisSearch(title: string): Promise<void> {
    const saved = await saveSearch({
      title,
      q: asked.q || null,
      example_image_id: null,
      filter: asked.filter,
    });
    savingSearch = false;
    toastStore.push({
      kind: 'success',
      text: `Saved search "${saved.title}" saved`,
      ttl_ms: 8000,
      action: {
        label: 'Undo',
        run: () =>
          void deleteSmartAlbum(saved.smart_album_id).then(
            () => toastStore.info('Saved search removed'),
            (e: unknown) => toastStore.error(apiErrorText(e)),
          ),
      },
    });
  }

  // Only the address starts a read; what the reads themselves touch must not restart them.
  $effect(() => {
    const state = effective;
    const run = searching;
    untrack(() => {
      if (!state) return;
      list.selection.clear();
      void facets.show(state.filter);
      if (run) void results.loadFirst({ restore: true });
    });
  });

  const delay = (ms: number, signal: AbortSignal): Promise<void> =>
    new Promise((done) => {
      const timer = setTimeout(done, ms);
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(timer);
          done();
        },
        { once: true },
      );
    });

  // A question is a job: start it, then read its answer until it is no longer running.
  async function readQuestion(key: string, signal: AbortSignal): Promise<Reading> {
    const job = await ask(search.q, signal);
    const deadline = Date.now() + ASK_WAIT_MS;
    for (;;) {
      const answer = await askAnswer(job.id, signal);
      if (answer.state !== 'running') {
        return {
          key,
          understood: answer.understood,
          note: answer.note,
          modelLabel: answer.model_label,
        };
      }
      if (signal.aborted || Date.now() > deadline) {
        return failed(key, SEARCH_WORDS.askTooLong);
      }
      await delay(ASK_POLL_MS, signal);
    }
  }

  const failed = (key: string, failure: string): Reading => ({
    key,
    understood: null,
    note: null,
    modelLabel: null,
    failure,
  });

  async function read(key: string, signal: AbortSignal): Promise<void> {
    try {
      const answer = search.ask
        ? await readQuestion(key, signal)
        : {
            key,
            understood: await understand(
              { q: search.q, drop: search.drop, pick: search.pick, apply: search.apply },
              signal,
            ),
            note: null,
            modelLabel: null,
          };
      if (!signal.aborted) reading = answer;
    } catch (e) {
      if (!signal.aborted) {
        reading = search.ask
          ? failed(key, apiErrorText(e))
          : { key, understood: null, note: apiErrorText(e), modelLabel: null };
      }
    }
  }

  // Only a new sentence, chip taken out or reading chosen reads again.
  $effect(() => {
    const key = readKey;
    if (untrack(() => search.q) === '') return;
    const ctrl = new AbortController();
    untrack(() => void read(key, ctrl.signal));
    return () => ctrl.abort();
  });

  $effect(() => {
    const ctrl = new AbortController();
    getLibrarySettings(ctrl.signal).then(
      (s) => (questions = s.questions),
      () => (questions = null),
    );
    return () => ctrl.abort();
  });

  // Turning the switch off on a question that failed searches the words as typed.
  function turnAsking(on: boolean): void {
    asking = on;
    if (!on && search.ask && search.q !== '') go({ ...search, ask: false });
  }

  function go(state: SearchState): void {
    void goto(resolve(searchHref(state) as '/'));
  }
  const withFilter = (filter: LibraryFilter): SearchState => ({ ...search, filter });

  // A chip taken out or a reading chosen asks the rules again; a question's chips are not
  // the rules' to give back, so that search is the sentence read by the rules.
  function removeChip(chip: QueryChip): void {
    go({ ...search, drop: [...search.drop, chip.chip_id], ask: false });
  }
  function chooseReading(chip: QueryChip, chipId: string): void {
    const same = [chip.chip_id, ...chip.alternatives.map((a) => a.chip_id)];
    const pick = [...search.pick.filter((id) => !same.includes(id)), chipId];
    go({ ...search, pick, ask: false });
  }
  // An offered chip (a keyword, an object) becomes a filter: the sentence is read again with its id.
  function applyChip(chip: QueryChip): void {
    go({ ...search, apply: [...search.apply, chip.chip_id], ask: false });
  }
  function applyChipRule(chip: QueryChip, rule: LibraryRule): void {
    ruleChip = null;
    go({
      ...search,
      filter: { ...search.filter, rule: JSON.stringify(rule) },
      drop: [...search.drop, chip.chip_id],
      ask: false,
    });
  }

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

  function applyRule(rule: LibraryRule): void {
    groupOpen = false;
    go(withFilter({ ...search.filter, rule: JSON.stringify(rule) }));
  }

  $effect(() => list.listen());

  // Back from the viewer: read on until the photo it was left on is in the list, then scroll to it.
  $effect(() => {
    if (!results.loaded || results.items.length === 0) return;
    untrack(
      () =>
        void searchReturn.settle(
          (id) => results.items.some((p) => p.image_id === id),
          () => results.hasMore,
          () => results.loadMore(),
          { reveal: (id) => grid?.reveal(id) },
        ),
    );
  });
</script>

{#snippet before()}
  <BrowseFilters
    filter={search.filter}
    {colours}
    onchange={(next) => go(withFilter(next))}
    ongroup={() => (groupOpen = true)}
  />
{/snippet}

<!-- The facet column and the Filters button follow the pane's width (a container query): beside
     the library sidebar a tablet pane is too narrow to hold the results and a facet column. -->
<div
  class="@container flex h-full min-h-0 w-full max-w-page-wide flex-col"
  data-testid="search-screen"
>
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      title="Search"
      description={searching && results.loaded && results.total > 0
        ? foundCount
        : undefined}
    >
      {#snippet actions()}
        <Button
          icon="saved-search"
          disabled={!searching}
          title={searching ? undefined : 'Search for something first'}
          aria-haspopup="dialog"
          data-testid="save-search"
          onclick={() => (savingSearch = true)}
        >
          Save this search
        </Button>
        <Button
          icon="funnel"
          class="@3xl:hidden"
          aria-haspopup="dialog"
          data-testid="open-facets"
          onclick={() => (filtersOpen = true)}
        >
          {terms.length > 0 ? `Filters (${terms.length})` : 'Filters'}
        </Button>
      {/snippet}
    </PageHeader>
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        selection={list.selection}
        busy={list.busy}
        onact={(id, chosen) => void list.act(id, chosen)}
        parts={() => list.parts()}
      />
    </div>
  </PageShell>

  <div class="px-4 empty:hidden md:px-gutter">
    <StageOffBanner features={['search_by_meaning', 'text_search']} />
  </div>

  {#if search.filter.smart_album}
    {#key search.filter.smart_album}
      <SavedSearchBar smartAlbumId={search.filter.smart_album} />
    {/key}
  {/if}
  <div class="px-4 pb-3 md:px-gutter">
    <SearchBar
      bind:value={words}
      {suggest}
      onsearch={(q) =>
        go({
          q,
          // Typed words replace an opened saved search; the library refuses both at once.
          filter: { ...search.filter, smart_album: null },
          drop: [],
          pick: [],
          ask: asking,
        })}
      {onpick}
      {questions}
      {asking}
      onasking={turnAsking}
    />
  </div>

  {#if search.q !== ''}
    <div class="px-4 pb-3 md:px-gutter">
      <UnderstoodChips
        understood={current?.understood ?? null}
        busy={current ? null : search.ask ? SEARCH_WORDS.askBusy : SEARCH_WORDS.readBusy}
        modelLabel={current?.modelLabel ?? null}
        note={current?.note ?? null}
        onremove={removeChip}
        onpick={chooseReading}
        onapply={applyChip}
        onopenrule={(chip) => (ruleChip = chip)}
      />
    </div>
  {/if}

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
      onclear={() => go({ ...search, filter: NO_FILTER })}
    />
  </FilterBar>

  <div class="flex min-h-0 flex-1">
    <div
      bind:this={resultsEl}
      class="min-w-0 flex-1 overflow-y-auto px-4 pb-6 md:px-gutter"
      style:padding-bottom={clearPadding()}
      data-testid="search-results"
    >
      {#if searching && !results.loading && !failedFirst}
        <CollectionHits hits={collections} />
      {/if}
      {#if !searching}
        <EmptyState
          icon="search"
          title="Search your photos"
          description="Type words such as a place or an object, or pick a filter. Suggestions appear as you type."
        />
      {:else if current?.failure}
        <ErrorState
          title={SEARCH_WORDS.askNotFinished}
          message={current.failure}
          onretry={() => (retries += 1)}
        />
      {:else if effective === null || results.loading}
        <div data-testid="search-loading"><PhotoGridSkeleton /></div>
      {:else if failedFirst && mismatch}
        <EncoderMismatchNotice title="The search did not finish" message={mismatch} />
      {:else if failedFirst}
        <ErrorState
          title="The search did not finish"
          message={results.error ?? undefined}
          onretry={() => void results.loadFirst()}
        />
      {:else if results.items.length === 0}
        <EmptyState
          icon="search"
          title="No results match"
          description="Try other words, or take a filter out."
        >
          {#snippet action()}
            <a class="btn" href={resolve(libraryHref('/library/search') as '/')}>
              Clear the search
            </a>
          {/snippet}
        </EmptyState>
      {:else}
        {#if ranked}
          <p class="mb-2 text-body text-fg-2" data-testid="colour-ranked">
            Strongest {colours.labelOf(ranked) ?? ranked} first
          </p>
        {:else if echo}
          <p class="mb-2 text-body text-fg-2" data-testid="search-echo">
            Showing {showingWords(kind)} for {echo}
          </p>
        {/if}
        <FlatPhotoGrid bind:this={grid} pager={results} {list} label="Search results" />
        {#if results.hasMore}
          <InfiniteFooter
            shown={results.items.length}
            total={results.total}
            capped={results.totalCapped}
            unknown={results.totalUnknown}
            noun={resultPlural(kind)}
            loading={results.loadingMore}
            error={results.error}
            testid="search-more"
            onmore={() => results.loadMore()}
          />
        {/if}
      {/if}
    </div>
    <aside
      class="hidden w-72 shrink-0 overflow-y-auto border-l border-line @3xl:block"
      aria-labelledby="search-filters-title"
    >
      <h2
        id="search-filters-title"
        class="border-b border-line px-4 py-3 text-title font-semibold text-fg-1"
      >
        Filters
      </h2>
      <FacetPanel
        facets={facets.facets}
        status={facets.status}
        error={facets.error}
        filter={search.filter}
        {ontoggle}
        onretry={() => void facets.show(search.filter)}
        {before}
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
        {before}
      />
      <div
        class="sticky bottom-0 mt-auto flex gap-2 border-t border-line bg-surface-1 p-3"
        data-testid="facets-footer"
      >
        <Button
          variant="primary"
          class="flex-1"
          data-testid="facets-done"
          onclick={() => (filtersOpen = false)}
        >
          {showLabel}
        </Button>
        <Button
          disabled={terms.length === 0}
          title={terms.length === 0 ? 'No filters are on' : 'Remove every filter'}
          data-testid="facets-clear-all"
          onclick={() => go({ ...search, filter: NO_FILTER })}
        >
          Clear all
        </Button>
      </div>
    </div>
  </Drawer>
{/if}

{#if savingSearch}
  <SaveSearchDialog
    summary={savedSummary}
    onsave={saveThisSearch}
    onclose={() => (savingSearch = false)}
  />
{/if}

{#if ruleChip}
  {@const chip = ruleChip}
  <GroupedFilterDialog
    current={chip.filter.rule ?? null}
    onapply={(rule) => applyChipRule(chip, rule)}
    onremove={() => {
      ruleChip = null;
      removeChip(chip);
    }}
    onclose={() => (ruleChip = null)}
  />
{/if}

{#if groupOpen}
  <GroupedFilterDialog
    current={search.filter.rule}
    onapply={applyRule}
    onremove={() => {
      groupOpen = false;
      go(withFilter({ ...search.filter, rule: null }));
    }}
    onclose={() => (groupOpen = false)}
  />
{/if}
