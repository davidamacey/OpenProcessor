<script lang="ts">
  /**
   * A library shared with the signed-in person as a partner: its photos by month, newest first as
   * the server serves them, with the viewer and a download where the served flags allow. There is
   * nothing to change here: no favourite, no people, no acts on the photos.
   */
  import { onDestroy } from 'svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PartnerLibrary, SharedPhoto } from '$contracts/ts/libraryWire';
  import { getPartnerLibrary, getPartnerPhoto, getPartnerPhotos } from '$lib/api_sharing';
  import { plural } from '$lib/format/plural';
  import { groupByMonth, monthTitle } from '$lib/sharing/recipient';
  import SharedGrid from './SharedGrid.svelte';
  import SharedTile from './SharedTile.svelte';
  import SharedViewer from './SharedViewer.svelte';

  interface Props {
    partnerId: string;
  }
  let { partnerId }: Props = $props();

  let library = $state.raw<PartnerLibrary | null>(null);
  let photos = $state.raw<SharedPhoto[]>([]);
  let cursor = $state<string | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let failure = $state<unknown>(null);
  let attempt = $state(0);
  let loadingMore = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  let viewing = $state<number | null>(null);

  let controller: AbortController | null = null;
  $effect(() => {
    void attempt;
    controller?.abort();
    const mine = (controller = new AbortController());
    status = 'loading';
    Promise.all([
      getPartnerLibrary(partnerId, mine.signal),
      getPartnerPhotos(partnerId, null, mine.signal),
    ]).then(
      ([l, p]) => {
        if (mine.signal.aborted) return;
        library = l;
        photos = p.photos;
        cursor = p.next_cursor;
        status = 'ready';
      },
      (e: unknown) => {
        if (mine.signal.aborted) return;
        failure = e;
        status = 'failed';
      },
    );
  });
  onDestroy(() => controller?.abort());

  async function more(): Promise<void> {
    if (!cursor || loadingMore) return;
    loadingMore = true;
    moreError = null;
    try {
      const got = await getPartnerPhotos(partnerId, cursor);
      photos = [...photos, ...got.photos];
      cursor = got.next_cursor;
    } catch (e) {
      moreError = e;
    } finally {
      loadingMore = false;
    }
  }

  const groups = $derived(groupByMonth(photos));
  // The viewer steps through the photos in the order they are drawn.
  const drawn = $derived(groups.flatMap((g) => g.photos));
  const offsets = $derived(
    groups.map((_, i) => groups.slice(0, i).reduce((n, g) => n + g.photos.length, 0)),
  );

  function countOf(key: string | null): number | null {
    if (!library) return null;
    if (key === null) return library.undated;
    return (
      library.months.find((m) => `${m.year}-${String(m.month).padStart(2, '0')}` === key)
        ?.count ?? null
    );
  }
</script>

<PageShell width="full">
  {#if status === 'loading'}
    <PageHeader
      title="Shared library"
      titleLoading
      back={{ label: 'Shared with me', href: '/shared' }}
    />
    <Skeleton lines={6} />
  {:else if status === 'failed' || !library}
    <PageHeader
      title="Shared library"
      back={{ label: 'Shared with me', href: '/shared' }}
    />
    <ErrorState
      title="This library did not load"
      error={failure}
      onretry={() => attempt++}
    />
  {:else}
    <PageHeader title={library.title} back={{ label: 'Shared with me', href: '/shared' }}>
      {#snippet meta()}
        <Chip>{library!.owner_name}</Chip>
        <Chip>{plural(library!.n_photos, 'photo')}</Chip>
      {/snippet}
    </PageHeader>

    {#if photos.length === 0}
      <EmptyState icon="library" title="No photos to show yet" />
    {:else}
      <div class="flex flex-col gap-6" data-testid="partner-months">
        {#each groups as group, g (group.key ?? 'undated')}
          <section
            aria-labelledby="month-{group.key ?? 'undated'}"
            data-testid="partner-month"
          >
            <h2
              id="month-{group.key ?? 'undated'}"
              class="mb-2 text-title font-semibold text-fg-1"
            >
              {group.key ? monthTitle(group.key) : 'No date'}
              {#if countOf(group.key) !== null}
                <span class="ml-1 text-meta font-normal text-fg-2 tabular-nums">
                  {plural(countOf(group.key) ?? 0, 'photo')}
                </span>
              {/if}
            </h2>
            <SharedGrid
              photos={group.photos}
              label="Photos of {group.key ? monthTitle(group.key) : 'no date'}"
            >
              {#snippet tile(photo, box, i)}
                <SharedTile
                  {photo}
                  {box}
                  mode="view"
                  selected={false}
                  onopen={() => (viewing = offsets[g]! + i)}
                />
              {/snippet}
            </SharedGrid>
          </section>
        {/each}
      </div>
      {#if cursor}
        <InfiniteFooter
          shown={photos.length}
          total={0}
          capped={false}
          unknown
          noun="photos"
          loading={loadingMore}
          error={moreError}
          testid="show-more"
          onmore={() => more()}
        />
      {/if}
    {/if}

    {#if viewing !== null}
      <SharedViewer
        photos={drawn}
        index={viewing}
        showPeople={false}
        load={(imageId, signal) => getPartnerPhoto(partnerId, imageId, signal)}
        onclose={() => (viewing = null)}
        onindex={(i) => (viewing = i)}
      />
    {/if}
  {/if}
</PageShell>
