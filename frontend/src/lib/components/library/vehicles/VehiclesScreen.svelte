<script lang="ts">
  /**
   * Vehicles: the library's vehicles as cards, one per plate text, each with its cover, its
   * photos and videos, when it was last seen and how sure the reading is, like People for faces.
   * A box narrows them by the plate text typed (a whole plate, a part of it, or one or two wrong
   * characters: the library's own plate search; `ABC-123` is `ABC123`; a letter that looks like
   * a digit finds both). The list is in plate order; the sorts it allows (by sightings, by time,
   * by clearness, and for a close match by closeness) are the ones the server serves with the
   * page, so they appear once a plate is searched. The list is paged by the served cursor and
   * grows as it is scrolled. A card opens that vehicle. While plate reading is off, or a search
   * is refused, the server's own sentence says so.
   */
  import { onMount } from 'svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { structuredDetail } from '$lib/api_errors';
  import type { SortOption, Vehicle } from '$contracts/ts/libraryWire';
  import { getVehicles, type VehicleMatch } from '$lib/api_libraryVehicles';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import { resolve } from '$app/paths';
  import { filterQuery, libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { vehicleDetail, vehiclePath } from '$lib/library/vehiclesView';
  import { createPager } from '$lib/pager.svelte';
  import { gridPack } from '$lib/virtual/pack';
  import CollectionCard from '../collections/CollectionCard.svelte';
  import CollectionGrid from '../collections/CollectionGrid.svelte';

  let phase = $state<'loading' | 'off' | 'refused' | 'ready' | 'failed'>('loading');
  let failure = $state('');
  /** The box and the plate it was last applied with: the list follows the applied one. */
  let draft = $state('');
  let applied = $state('');
  /** The sort the person picked, null for the order the server serves; and the sorts the last
   *  page said the list allows. */
  let picked = $state<string | null>(null);
  let servedSorts = $state<readonly SortOption[]>([]);
  /** The match kinds in the order the wire lists them: the whole plate first. */
  const MATCHES: readonly VehicleMatch[] = ['exact', 'fragment', 'fuzzy'];
  let match = $state<VehicleMatch>('exact');
  let appliedMatch = $state<VehicleMatch>('exact');
  let offSentence = $state<string | null>(null);
  /** The server's sentence when it refused the search (too short, too many plates, not supported). */
  let refusedSentence = $state<string | null>(null);
  /** The served code of the refusal that says plate reading is off for the library. */
  const OFF = 'plate_text_off';

  const vehicles = createPager<Vehicle>({
    fetchPage: async (cursor) => {
      try {
        const page = await getVehicles({
          cursor,
          q: applied,
          match: appliedMatch,
          sort: picked,
        });
        servedSorts = page.sort_options;
        return { items: page.vehicles, next_cursor: page.next_cursor };
      } catch (e) {
        // A refusal is the server's sentence, not a failure: plate reading is off, or the
        // search cannot be taken as typed.
        const refusal = structuredDetail(e);
        if (refusal?.error === OFF) offSentence = refusal.message;
        else if (refusal) refusedSentence = refusal.message;
        throw e;
      }
    },
    keyOf: (v) => v.vehicle_id,
  });

  const PACK = $derived(
    gridPack<Vehicle>({ min: tileSizeStore.px('collections', 180), gap: 16 }),
  );

  async function load(): Promise<void> {
    phase = 'loading';
    offSentence = null;
    refusedSentence = null;
    await vehicles.loadFirst();
    if (offSentence !== null) {
      phase = 'off';
    } else if (refusedSentence !== null) {
      phase = 'refused';
    } else if (vehicles.error === null) {
      phase = 'ready';
    } else {
      failure = vehicles.error;
      phase = 'failed';
    }
  }

  // The list is read again when the applied plate or the sort changes, and once on arrival.
  onMount(() => {
    void words.ensure();
    void load();
  });
  let first = true;
  $effect(() => {
    void applied;
    void appliedMatch;
    void picked;
    if (first) {
      first = false;
      return;
    }
    void load();
  });

  function search(e: SubmitEvent): void {
    e.preventDefault();
    applied = draft.trim();
    appliedMatch = match;
    picked = null;
  }
  function clear(): void {
    draft = '';
    applied = '';
    match = 'exact';
    appliedMatch = 'exact';
    picked = null;
  }
</script>

<PageShell width="full" data-testid="vehicles-page">
  <PageHeader
    title="Vehicles"
    description="Vehicles found by the plate read in their photos."
  >
    {#snippet actions()}
      {#if phase === 'ready'}
        <a
          class="btn touch:min-h-11"
          href={resolve(
            `${libraryHref('/library')}?${filterQuery({ ...NO_FILTER, plate_text_to_check: true })}` as '/',
          )}
          title={words.control('to_check').help}
          data-testid="vehicles-to-check"
        >
          {words.control('to_check').label}
        </a>
      {/if}
    {/snippet}
  </PageHeader>

  {#if phase !== 'off'}
    <div
      class="mb-4 flex flex-wrap items-end gap-x-4 gap-y-2"
      data-testid="vehicles-toolbar"
    >
      <form class="flex items-end gap-2" onsubmit={search} role="search">
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Find a plate</span>
          <input
            class="input w-44 font-mono touch:min-h-11"
            type="search"
            maxlength="64"
            autocomplete="off"
            autocapitalize="characters"
            spellcheck="false"
            placeholder="ABC-123"
            bind:value={draft}
            data-testid="vehicles-search"
          />
        </label>
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Match</span>
          <select
            class="select touch:min-h-11"
            bind:value={match}
            data-testid="vehicles-match"
          >
            {#each MATCHES as id (id)}
              <option value={id}>{words.match(id).label}</option>
            {/each}
          </select>
        </label>
        <Button
          type="submit"
          icon="search"
          class="touch:min-h-11"
          data-testid="vehicles-find"
        >
          Find
        </Button>
        {#if applied !== ''}
          <Button variant="ghost" icon="x" class="touch:min-h-11" onclick={clear}>
            Clear
          </Button>
        {/if}
      </form>
      {#if servedSorts.length > 1}
        <Segmented
          label="Sort by"
          showLabel
          value={picked ?? servedSorts[0]!.id}
          options={servedSorts.map((o) => ({ value: o.id, label: o.label }))}
          onchange={(v) => (picked = v)}
        />
      {/if}
    </div>
  {/if}

  {#if phase === 'loading'}
    <div data-testid="vehicles-loading"><CollectionGrid loading /></div>
  {:else if phase === 'failed'}
    <ErrorState
      title="Your vehicles did not load"
      message={failure}
      onretry={() => void load()}
    />
  {:else if phase === 'off'}
    <EmptyState
      icon="car"
      title="Plate text is off"
      description={offSentence ?? undefined}
    />
  {:else if phase === 'refused'}
    <EmptyState
      icon="car"
      title="This search cannot be used"
      description={refusedSentence ?? undefined}
    />
  {:else if vehicles.items.length === 0}
    <EmptyState
      icon="car"
      title={applied === '' ? 'No vehicles found yet' : 'No vehicle has this plate'}
      description={applied === ''
        ? 'Vehicles appear here once the plates in your photos have been read.'
        : 'Check the letters and digits, or type only part of the plate.'}
    />
  {:else}
    <TileSizeBar family="collections" />
    <VirtualList
      items={vehicles.items}
      itemKey={(v) => v.vehicle_id}
      pack={PACK}
      columnGap={16}
      rowGap={16}
      label="Vehicles"
      total={0}
      unknown
      busy={vehicles.loadingMore}
      testid="vehicles-grid"
    >
      {#snippet item(v)}
        <CollectionCard
          href={libraryHref(vehiclePath(v.vehicle_id))}
          title={v.text}
          detail={vehicleDetail(v)}
          coverUrl={v.cover_thumbnail_url}
          redact={v.redact}
          redactPending={v.redact_pending}
          icon="car"
          testid="vehicle-card"
        >
          {#snippet extra()}
            {@const clear = words.clearness(v.clearness)}
            <p class="mt-0.5 flex flex-wrap items-center gap-x-2 text-caption text-fg-2">
              <span title={clear.help} data-testid="vehicle-card-clearness">
                {clear.label}
              </span>
              {#if v.cover_kind === 'video'}
                <span class="inline-flex items-center gap-1" title="The cover is a video">
                  <Icon name="video" size={12} />Video
                </span>
              {/if}
              {#if v.has_places}
                <span
                  class="inline-flex items-center gap-1"
                  title="Seen at a place on the map"
                >
                  <Icon name="location" size={12} />Has places
                </span>
              {/if}
            </p>
          {/snippet}
        </CollectionCard>
      {/snippet}
    </VirtualList>
    {#if vehicles.hasMore}
      <InfiniteFooter
        shown={vehicles.items.length}
        total={0}
        capped={false}
        unknown
        noun="vehicles"
        loading={vehicles.loadingMore}
        error={vehicles.error}
        testid="vehicles-more"
        onmore={() => vehicles.loadMore()}
      />
    {/if}
  {/if}
</PageShell>
