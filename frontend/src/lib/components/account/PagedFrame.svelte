<script lang="ts" generics="T, P extends import('./pagedList.svelte').PageShape">
  /**
   * The four states of an account list in one place: loading (a skeleton of the list), failed
   * (the served sentence and a retry), empty (why, and the one next step) and the rows, with
   * the foot that reads the next page by itself while the server has another.
   */
  import type { Snippet } from 'svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import type { PagedList } from './pagedList.svelte';

  interface Props {
    list: PagedList<T, P>;
    emptyTitle: string;
    emptyDescription: string;
    /** What the list holds, plural: "passkeys", "events". */
    noun: string;
    emptyIcon?: IconName;
    emptyAction?: Snippet;
    children: Snippet;
  }
  let {
    list,
    emptyTitle,
    emptyDescription,
    noun,
    emptyIcon,
    emptyAction,
    children,
  }: Props = $props();
</script>

{#if list.status === 'loading' && list.items.length === 0}
  <Skeleton lines={4} />
{:else if list.status === 'failed'}
  <ErrorState error={list.error} onretry={() => void list.load()} />
{:else if list.items.length === 0}
  <EmptyState
    title={emptyTitle}
    description={emptyDescription}
    icon={emptyIcon}
    action={emptyAction}
  />
{:else}
  {@render children()}
  {#if list.next}
    <InfiniteFooter
      shown={list.items.length}
      total={list.items.length}
      capped={false}
      unknown
      {noun}
      loading={list.loadingMore}
      error={list.moreError}
      testid="list-more"
      onmore={() => list.more()}
    />
  {/if}
{/if}
