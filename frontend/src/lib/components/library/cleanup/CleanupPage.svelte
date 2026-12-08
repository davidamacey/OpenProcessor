<script lang="ts">
  /**
   * Clean up: one card per served category of things that take room or repeat (files that repeat
   * a photo, near copies, screenshots and receipts, blurry photos, large videos), each with its
   * count, its bytes and the way into its list; the originals moved aside when the trash was
   * emptied sit below. Nothing is removed here: a list opens in Photos, where photos go to the
   * trash and can be restored. The category cards, titles and sentences are the server's.
   */
  import { onMount, tick } from 'svelte';
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Cleanup } from '$contracts/ts/libraryWire';
  import { getCleanup } from '$lib/api_libraryTidy';
  import { libraryHref } from '$lib/library/libraryUrl';
  import CleanupCategory from './CleanupCategory.svelte';
  import DuplicateFilesList from './DuplicateFilesList.svelte';
  import MergeDialog from './MergeDialog.svelte';
  import QuarantineList from './QuarantineList.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let cleanup = $state.raw<Cleanup | null>(null);
  let merging = $state(false);
  let filesOpen = $state(false);
  let filesBox = $state<HTMLElement | null>(null);
  let ctrl = new AbortController();

  async function load(quiet = false): Promise<void> {
    ctrl.abort();
    ctrl = new AbortController();
    const signal = ctrl.signal;
    if (!quiet) status = 'loading';
    try {
      cleanup = await getCleanup(signal);
      status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }
  /** The list opens below the cards, out of sight on a wide screen: bring it into view. */
  async function showFiles(): Promise<void> {
    filesOpen = true;
    await tick();
    filesBox?.scrollIntoView?.({ block: 'start' });
  }
  onMount(() => {
    void load();
    return () => ctrl.abort();
  });

  const nothing = $derived(
    cleanup !== null &&
      cleanup.categories.every((c) => c.count === 0 && !c.count_unknown),
  );
</script>

<PageShell width="full" data-testid="cleanup-page">
  <PageHeader
    title="Clean up"
    description="Find what repeats or takes room. Nothing is removed from this page: a list opens in Photos, where you choose what goes to the trash."
  />

  {#if status === 'loading'}
    <div class="grid gap-4 md:grid-cols-2 xl:grid-cols-3" data-testid="cleanup-loading">
      {#each Array.from({ length: 5 }, (_, i) => i) as i (i)}
        <Skeleton block class="h-48 w-full" />
      {/each}
    </div>
  {:else if status === 'failed' || !cleanup}
    <ErrorState title="Clean up did not load" {error} onretry={() => void load()} />
  {:else if nothing}
    <EmptyState
      icon="cleanup"
      title="Nothing to clean up"
      description="No file repeats a photo, and there are no near copies, screenshots, blurry photos or large videos to look at."
    >
      {#snippet action()}
        <a class="btn" href={resolve(libraryHref('/library') as '/')}>Go to Photos</a>
      {/snippet}
    </EmptyState>
  {:else}
    <div
      class="grid gap-4 md:grid-cols-2 xl:grid-cols-3"
      data-testid="cleanup-categories"
    >
      {#each cleanup.categories as category (category.kind)}
        <CleanupCategory
          {category}
          onfiles={() => void showFiles()}
          onmerge={() => (merging = true)}
        />
      {/each}
    </div>
    {#if filesOpen}
      <div class="mt-8" bind:this={filesBox}>
        <DuplicateFilesList onclose={() => (filesOpen = false)} />
      </div>
    {/if}
  {/if}

  {#if status === 'ready'}
    <div class="mt-8"><QuarantineList /></div>
  {/if}
</PageShell>

{#if merging}
  <MergeDialog onclose={() => (merging = false)} ondone={() => void load(true)} />
{/if}
