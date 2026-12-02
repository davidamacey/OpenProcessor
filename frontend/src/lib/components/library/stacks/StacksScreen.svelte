<script lang="ts">
  /**
   * Stacks: the near copies of the duplicate run, each shown by its top photo and its size, most
   * photos first as the server orders them, each with the served words for why it is a stack
   * ("Near copies", "Edited copy"). A card opens the stack with every member and the
   * reasons for the order. The stacks come from the duplicate run, so "Find near copies again"
   * is where they are made again.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { StackSummary } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { STACKS_PAGE_LIMIT, listStacks } from '$lib/api_libraryStacks';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FindNearCopies from '$lib/components/library/stacks/FindNearCopies.svelte';
  import StacksTabs from '$lib/components/library/stacks/StacksTabs.svelte';
  import { TOP_SOURCE_LABEL } from '$lib/components/library/stacks/stackLabels';
  import { pluralTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';

  const list = new CursorList<StackSummary>((cursor, signal) =>
    listStacks({ ...NO_FILTER, cursor, limit: STACKS_PAGE_LIMIT }, signal).then(
      (res) => ({
        ...res,
        items: res.stacks,
      }),
    ),
  );
  onMount(() => {
    void list.load();
    return () => list.dispose();
  });
</script>

<PageShell width="full" data-testid="stacks-screen">
  <PageHeader
    title="Stacks"
    description={list.status === 'ready' && list.total > 0
      ? `${pluralTotal(list.total, list.totalCapped, 'stack')} of near copies. Open one to see which photo is best and why.`
      : undefined}
    describing={list.status === 'loading'}
  >
    {#snippet actions()}
      {#if list.status === 'ready' && list.items.length > 0}
        <FindNearCopies onfound={() => void list.load(true)} />
      {/if}
    {/snippet}
  </PageHeader>
  <StacksTabs current="stacks" />

  {#if list.status === 'loading'}
    <div class="@container">
      <div
        class="grid grid-cols-2 gap-4 @lg:grid-cols-3 @3xl:grid-cols-4 @5xl:grid-cols-5"
        data-testid="stacks-loading"
      >
        {#each Array.from({ length: 10 }, (_, i) => i) as i (i)}
          <div class="flex flex-col gap-2">
            <Skeleton block class="aspect-square w-full" />
            <Skeleton lines={2} class="w-24" />
          </div>
        {/each}
      </div>
    </div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your stacks did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0}
    <EmptyState
      icon="layers-2"
      title="No stacks yet"
      description="Photos that are near copies of each other are grouped into a stack so you can keep the best one. They appear here after near copies are found."
    >
      {#snippet action()}
        <FindNearCopies
          variant="primary"
          label="Find near copies"
          onfound={() => void list.load(true)}
        />
      {/snippet}
    </EmptyState>
  {:else}
    <div class="@container">
      <ul
        class="grid grid-cols-2 gap-4 @lg:grid-cols-3 @3xl:grid-cols-4 @5xl:grid-cols-5"
        data-testid="stack-cards"
      >
        {#each list.items as s (s.group_id)}
          <li>
            <a
              href={resolve(
                libraryHref(`/library/stacks/${encodeURIComponent(s.group_id)}`) as '/',
              )}
              class="group flex flex-col gap-2 rounded-card focus-visible:outline-offset-2"
              data-testid="stack-card"
            >
              <span class="block overflow-hidden rounded-card bg-surface-2">
                <img
                  src={resolveApiUrl(s.top.thumbnail_url)}
                  alt={s.top.alt}
                  loading="lazy"
                  class="aspect-square w-full object-cover transition duration-200 group-hover:opacity-90"
                />
              </span>
              <span class="flex items-center gap-1 text-body text-fg-1 tabular-nums">
                <Icon name="layers-2" size={14} />
                {plural(s.size, 'photo')}
              </span>
              <span class="text-meta text-fg-2" data-testid="stack-reason">
                {s.reason_label}
              </span>
              {#if s.top_source === 'human'}
                <span class="text-meta text-fg-2">{TOP_SOURCE_LABEL.human}</span>
              {/if}
            </a>
          </li>
        {/each}
      </ul>
    </div>
    {#if list.nextCursor}
      <div class="mt-4 flex justify-center">
        <Button
          loading={list.moreBusy}
          onclick={() => void list.more()}
          data-testid="load-more"
        >
          Show more stacks
        </Button>
      </div>
      {#if list.moreError}
        <p class="mt-2 text-center text-meta text-danger-text" role="alert">
          {apiErrorText(list.moreError)}
        </p>
      {/if}
    {/if}
  {/if}
</PageShell>
