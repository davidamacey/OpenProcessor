<script lang="ts" generics="T, P extends import('./pagedList.svelte').PageShape<T>">
  /**
   * The four states of an account list in one place: loading (a skeleton of the list), failed
   * (the served sentence and a retry), empty (why, and the one next step) and the rows, with
   * "Load more" while the server has another page.
   */
  import type { Snippet } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import type { PagedList } from './pagedList.svelte';

  interface Props {
    list: PagedList<T, P>;
    emptyTitle: string;
    emptyDescription: string;
    emptyIcon?: IconName;
    emptyAction?: Snippet;
    children: Snippet;
  }
  let { list, emptyTitle, emptyDescription, emptyIcon, emptyAction, children }: Props =
    $props();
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
    <div class="mt-3 flex justify-center">
      <Button
        loading={list.loadingMore}
        onclick={() => void list.more()}
        data-testid="list-more"
      >
        Load more
      </Button>
    </div>
  {/if}
{/if}
