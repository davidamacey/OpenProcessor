<script lang="ts">
  /**
   * Prints and books: the person's documents, newest first, paged by the served cursor, and the
   * way to start one. Nothing made yet says what can be made, in the server's words for each
   * kind. The order, the kinds and their sentences are the server's.
   */
  import { onDestroy } from 'svelte';
  import type { PrintCard } from '$contracts/ts/libraryWire';
  import CollectionGrid from '$components/library/collections/CollectionGrid.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import DeletePrintDialog from './DeletePrintDialog.svelte';
  import PrintCreateDialog from './PrintCreateDialog.svelte';
  import PrintListCard from './PrintListCard.svelte';
  import { PrintsList } from './printsList.svelte';
  import { kindIcon } from './printWords';

  const list = new PrintsList();
  let creating = $state(false);
  let deleting = $state<PrintCard | null>(null);

  void list.open();
  onDestroy(() => list.close());

  const labelOf = (kind: string): string =>
    list.kinds.find((k) => k.kind === kind)?.label ?? kind;
</script>

<PageShell width="full" data-testid="prints-page">
  <PageHeader
    title="Prints and books"
    description="Photo books, printed calendars, prints, collages and contact sheets made from your photos."
  >
    {#snippet actions()}
      {#if list.cards.length > 0}
        <Button
          variant="primary"
          icon="plus"
          class="touch:min-h-11"
          onclick={() => (creating = true)}
          data-testid="print-new"
        >
          Make a book or calendar
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if list.status === 'loading'}
    <CollectionGrid loading />
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your prints and books did not load"
      error={list.error}
      onretry={() => void list.open()}
    />
  {:else if list.cards.length === 0}
    <EmptyState
      icon="prints"
      title="Nothing made yet"
      description="Start from a memory, an album or a range of dates. These can be made:"
    >
      {#snippet action()}
        <ul class="mb-4 flex flex-col gap-2 text-left" data-testid="print-kinds">
          {#each list.kinds as k (k.kind)}
            <li class="flex items-start gap-2">
              <Icon name={kindIcon(k.kind)} size={18} class="mt-0.5 shrink-0 text-fg-2" />
              <span class="min-w-0">
                <span class="block text-body font-medium text-fg-1">{k.label}</span>
                <span class="block text-meta text-fg-2">{k.description}</span>
              </span>
            </li>
          {/each}
        </ul>
        <Button
          variant="primary"
          class="touch:min-h-11"
          icon="plus"
          onclick={() => (creating = true)}
          data-testid="print-start-first"
        >
          Make a book or calendar
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <CollectionGrid>
      {#each list.cards as print (print.print_id)}
        <div class="flex min-w-0 flex-col items-start gap-1">
          <div class="w-full">
            <PrintListCard {print} kindLabel={labelOf(print.kind)} />
          </div>
          <Button
            size="sm"
            variant="ghost"
            class="touch:min-h-11"
            icon="trash"
            aria-label="Delete {print.title}"
            data-testid="print-delete"
            onclick={() => (deleting = print)}
          >
            Delete
          </Button>
        </div>
      {/each}
    </CollectionGrid>
    {#if list.nextCursor}
      <InfiniteFooter
        shown={list.cards.length}
        total={0}
        capped={false}
        unknown
        noun="prints and books"
        loading={list.paging}
        error={list.pagingError}
        testid="more-prints"
        onmore={() => list.more()}
      />
    {/if}
  {/if}
</PageShell>

{#if deleting}
  <DeletePrintDialog
    print={deleting}
    onclose={() => (deleting = null)}
    ondeleted={(id) => {
      list.remove(id);
      deleting = null;
    }}
  />
{/if}

{#if creating}
  <PrintCreateDialog onclose={() => (creating = false)} />
{/if}
