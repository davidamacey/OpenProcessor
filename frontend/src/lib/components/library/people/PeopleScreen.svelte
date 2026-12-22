<script lang="ts">
  /**
   * People: the faces of the library grouped into people, one round face each. The order, the
   * named filter and the counts are the server's. Select people to merge them or hide them;
   * a person's page is where they are named, reviewed and forgotten.
   */
  import FollowedJob from '$lib/components/library/running/FollowedJob.svelte';
  import { untrack } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import type { JobRefWire, PersonCard } from '$contracts/ts/libraryWire';
  import { PEOPLE_PAGE_LIMIT, getPeople, startGrouping } from '$lib/api_libraryPeople';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { facesOffMessage } from '$lib/components/library/people/facesOff';
  import GroupingStatusLine from '$lib/components/library/people/GroupingStatusLine.svelte';
  import MergePeopleDialog from '$lib/components/library/people/MergePeopleDialog.svelte';
  import PeopleErrorState from '$lib/components/library/people/PeopleErrorState.svelte';
  import PeopleFilters from '$lib/components/library/people/PeopleFilters.svelte';
  import SelectionBar, {
    type BarAct,
  } from '$lib/components/library/people/SelectionBar.svelte';
  import PersonTile from '$lib/components/library/people/PersonTile.svelte';
  import ReviewCountsBanner from '$lib/components/library/people/ReviewCountsBanner.svelte';
  import {
    setPeopleHidden,
    setPeoplePinned,
  } from '$lib/components/library/people/peopleActs';
  import {
    DEFAULT_PEOPLE_FILTER,
    isNarrowed,
    type PeopleFilter,
  } from '$lib/components/library/people/peopleFilter';
  import { formatTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { listKey } from '$lib/listCache';
  import { gridPack } from '$lib/virtual/pack';
  import { toastStore } from '$stores/toast.svelte';

  /** Round faces at least this wide, as many to a row as the pane holds. */
  const PEOPLE_PACK = $derived(
    gridPack<PersonCard>({ min: tileSizeStore.px('people', 160), gap: 16 }),
  );

  let filter = $state<PeopleFilter>(DEFAULT_PEOPLE_FILTER);
  const list = new CursorList<PersonCard>(
    (cursor, signal) =>
      getPeople(
        {
          include_hidden: filter.includeHidden,
          named: filter.named,
          sort: filter.sort,
          cursor,
          limit: PEOPLE_PAGE_LIMIT,
        },
        signal,
      ).then((res) => ({ ...res, items: res.people })),
    () =>
      listKey('/library/people', {
        sort: filter.sort,
        named: filter.named,
        hidden: filter.includeHidden,
      }),
  );
  const key = $derived(`${filter.sort}|${filter.named}|${filter.includeHidden}`);
  $effect(() => {
    void key;
    untrack(() => {
      chosen.clear();
      void list.restore();
    });
  });
  $effect(() => () => list.dispose());

  let selecting = $state(false);
  const chosen = new SvelteSet<string>();
  let merging = $state(false);
  let busy = $state<'hide' | 'pin' | null>(null);
  let grouping = $state(false);
  // The last grouping run started here, followed by the line under the status.
  let run = $state.raw<JobRefWire | null>(null);
  // Changes whenever the people change under the banner, which then counts again.
  let changes = $state(0);

  const hasUnnamed = $derived(list.items.some((p) => p.name === null));
  const firstUnnamedId = $derived(list.items.find((p) => p.name === null)?.person_id);
  const chosenPeople = $derived(list.items.filter((p) => chosen.has(p.person_id)));
  // The counts are read once the list has been, never beside a list the server refused.
  let listed = $state(false);
  $effect(() => {
    if (list.status === 'ready') listed = true;
  });
  // Face recognition is off: only the served sentence and its next steps are shown.
  const facesOff = $derived(
    list.status === 'failed' && facesOffMessage(list.error) !== null,
  );
  // The empty state carries the one grouping act itself, so the status line beside the title
  // is not shown then.
  const noPeopleYet = $derived(
    list.status === 'ready' && list.items.length === 0 && !isNarrowed(filter),
  );
  const total = $derived(formatTotal(list.total, list.totalCapped, list.totalUnknown));
  const hideLabel = $derived(chosenPeople.every((p) => p.hidden) ? 'Show' : 'Hide');
  const pinLabel = $derived(chosenPeople.every((p) => p.pinned) ? 'Unpin' : 'Pin');

  const barActs = $derived<BarAct[]>([
    {
      id: 'merge',
      label: 'Merge',
      icon: 'merge',
      disabledReason: chosen.size < 2 ? 'Select at least two people to merge' : undefined,
      title: 'Merge the selected people',
    },
    {
      id: 'hide',
      label: hideLabel,
      icon: hideLabel === 'Hide' ? 'eye-off' : 'eye',
      disabledReason: chosen.size === 0 ? 'Select people first' : undefined,
      title:
        hideLabel === 'Hide'
          ? 'Hide the selected people from people'
          : 'Show the selected people in people again',
    },
    {
      id: 'pin',
      label: pinLabel,
      icon: 'pin',
      disabledReason: chosen.size === 0 ? 'Select people first' : undefined,
      title:
        pinLabel === 'Pin'
          ? 'Pin the selected people to the top'
          : 'Unpin the selected people',
    },
  ]);

  function toggle(id: string): void {
    if (chosen.has(id)) chosen.delete(id);
    else chosen.add(id);
  }

  function reload(): void {
    changes++;
    void list.load(true);
  }

  function finish(): void {
    chosen.clear();
    selecting = false;
    reload();
  }

  async function hideOrShow(): Promise<void> {
    busy = 'hide';
    const ok = await setPeopleHidden(
      chosenPeople.map((p) => p.person_id),
      hideLabel === 'Hide',
      reload,
    );
    busy = null;
    if (ok) {
      chosen.clear();
      selecting = false;
    }
  }

  async function pinOrUnpin(): Promise<void> {
    busy = 'pin';
    const ok = await setPeoplePinned(
      chosenPeople.map((p) => p.person_id),
      pinLabel === 'Pin',
      reload,
    );
    busy = null;
    if (ok) {
      chosen.clear();
      selecting = false;
    }
  }

  /** Groups the new faces; the people are read again when the run ends, not before. */
  async function groupNow(): Promise<void> {
    if (grouping) return;
    grouping = true;
    try {
      run = await startGrouping();
      toastStore.success(`${run.kind_label} started`);
    } catch (e) {
      grouping = false;
      toastStore.error(apiErrorText(e));
    }
  }
</script>

<PageShell width="full" data-testid="people-screen">
  <PageHeader
    title="People"
    description={list.status === 'ready' && list.total > 0
      ? `${total} ${list.total === 1 && !list.totalCapped ? 'person' : 'people'}${hasUnnamed ? '. Open a person and give them a name, starting with the one in the most photos.' : ''}`
      : undefined}
  >
    {#snippet actions()}
      {#if list.status === 'ready' && list.items.length > 0}
        <Button
          icon={selecting ? 'check' : 'circle-check'}
          aria-pressed={selecting}
          title={selecting ? 'Stop selecting people' : 'Select people to merge or hide'}
          data-testid="people-select"
          onclick={() => (selecting ? finish() : (selecting = true))}
        >
          {selecting ? 'Done' : 'Select'}
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if !noPeopleYet && !facesOff}
    <GroupingStatusLine
      version={changes}
      busy={grouping}
      ongroup={() => void groupNow()}
    />
    <!-- Read once the list is: while recognition is off the list says so and the counts would be refused too. -->
    {#if listed}
      <ReviewCountsBanner
        version={changes}
        onshowunnamed={() => (filter = { ...filter, named: false })}
      />
    {/if}
  {/if}
  {#if run}
    {#key run}
      <FollowedJob
        jobId={run.id}
        label={run.kind_label}
        bind:busy={grouping}
        onended={reload}
      />
    {/key}
  {/if}
  {#if !facesOff && (list.status !== 'ready' || list.items.length > 0 || isNarrowed(filter))}
    <PeopleFilters {filter} onchange={(next) => (filter = next)} />
  {/if}

  {#if selecting}
    <SelectionBar
      summary="{plural(chosen.size, 'person', 'people')} selected"
      ariaLabel="Acts on the selected people"
      testid="people-bulk"
      onclear={() => chosen.clear()}
      acts={barActs}
      {busy}
      onact={(id) =>
        id === 'merge'
          ? (merging = true)
          : id === 'pin'
            ? void pinOrUnpin()
            : void hideOrShow()}
    />
  {/if}

  {#if list.status === 'loading'}
    <div
      class="grid grid-cols-2 gap-4 md:grid-cols-4 lg:grid-cols-6"
      data-testid="people-loading"
    >
      {#each Array.from({ length: 12 }, (_, i) => i) as i (i)}
        <div class="flex flex-col items-center gap-2 p-2">
          <Skeleton block class="aspect-square w-full max-w-40 [&>div]:rounded-full" />
          <Skeleton lines={2} class="w-24" />
        </div>
      {/each}
    </div>
  {:else if list.status === 'failed'}
    <PeopleErrorState
      title="Your people did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0 && isNarrowed(filter)}
    <EmptyState
      icon="funnel"
      title="No people match these filters"
      description="Show everyone to see all the people found in your photos."
    >
      {#snippet action()}
        <Button variant="primary" onclick={() => (filter = DEFAULT_PEOPLE_FILTER)}>
          Show everyone
        </Button>
      {/snippet}
    </EmptyState>
  {:else if list.items.length === 0}
    <EmptyState
      icon="people"
      title="No people yet"
      description="Faces in your photos are grouped into people. Group them now to see who is in your library."
    >
      {#snippet action()}
        <Button variant="primary" loading={grouping} onclick={() => void groupNow()}>
          Group new faces
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <div style:padding-bottom={selecting ? clearPadding('0px') : undefined}>
      <TileSizeBar family="people" />
      <VirtualList
        items={list.items}
        itemKey={(p) => p.person_id}
        pack={PEOPLE_PACK}
        columnGap={16}
        rowGap={8}
        label="People"
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        busy={list.moreBusy}
        kept={list}
        testid="people-grid"
      >
        {#snippet item(person)}
          <PersonTile
            {person}
            nameCue={person.person_id === firstUnnamedId}
            selected={chosen.has(person.person_id)}
            {selecting}
            ontoggle={() => {
              selecting = true;
              toggle(person.person_id);
            }}
          />
        {/snippet}
      </VirtualList>
    </div>
    {#if list.moreError}
      <p class="mt-4 text-center text-body text-danger-text" role="alert">
        More people could not be loaded.
      </p>
    {/if}
    {#if list.nextCursor !== null}
      <InfiniteFooter
        shown={list.items.length}
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        noun="people"
        loading={list.moreBusy}
        error={list.moreError}
        testid="people-more"
        onmore={() => list.more()}
      />
    {/if}
  {/if}
</PageShell>

{#if merging}
  <MergePeopleDialog
    people={chosenPeople}
    onclose={() => (merging = false)}
    onmerged={finish}
  />
{/if}
