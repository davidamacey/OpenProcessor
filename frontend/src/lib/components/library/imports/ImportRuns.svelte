<script lang="ts">
  /**
   * Imports: the photos, albums and people that an import brought in from another service, newest
   * first, with the server's own line about running the import again. Imports are made by the
   * import scripts; this page shows what they brought in and when.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import VirtualRows from '$components/ui/VirtualRows.svelte';
  import type { ImportedItem } from '$contracts/ts/libraryWire';
  import { getImports } from '$lib/api_libraryTidy';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { pluralTotal } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { listKey } from '$lib/listCache';
  import { IMPORT_GUIDE_HREF } from '$lib/resourceLinks';

  let sentence = $state('');
  const list = new CursorList<ImportedItem>(
    (cursor, signal) =>
      getImports(cursor, signal).then((res) => {
        sentence = res.sentence;
        return { ...res, items: res.imports };
      }),
    () => listKey('/library/imports'),
  );
  onMount(() => {
    void list.restore();
    return () => list.dispose();
  });
</script>

<PageShell width="full" data-testid="imports-page">
  <PageHeader
    title="Imports"
    description={list.status === 'ready' && list.items.length > 0
      ? `${pluralTotal(list.total, list.totalCapped, 'item')} brought in from other services.`
      : undefined}
    describing={list.status === 'loading'}
  />

  {#if list.status === 'loading'}
    <div data-testid="imports-loading"><Skeleton lines={6} /></div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="Your imports did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0}
    <EmptyState
      icon="imports"
      title="Nothing has been imported yet"
      description={sentence}
    >
      {#snippet action()}
        <!-- eslint-disable svelte/no-navigation-without-resolve -- the guide is the docs site, proxied same-origin, not a SvelteKit route -->
        <a
          class="btn btn-primary touch:min-h-11"
          href={IMPORT_GUIDE_HREF}
          data-testid="imports-guide"
        >
          <Icon name="book" size={16} />
          Open the guide
        </a>
        <!-- eslint-enable svelte/no-navigation-without-resolve -->
      {/snippet}
    </EmptyState>
  {:else}
    <p class="mb-3 text-meta text-fg-2" data-testid="imports-sentence">{sentence}</p>
    <VirtualRows
      items={list.items}
      itemKey={(item) => `${item.source_kind}/${item.subject_kind}/${item.source_ref}`}
      label="Imported items"
      total={list.total}
      capped={list.totalCapped}
      unknown={list.totalUnknown}
      busy={list.moreBusy}
      kept={list}
      frame
    >
      {#snippet row(item)}
        <div
          class="flex flex-wrap items-center justify-between gap-3 px-3 py-2"
          data-testid="import-row"
        >
          <span class="min-w-0 grow basis-60">
            <span class="block truncate text-body text-fg-1" title={item.source_ref}>
              {item.source_ref}
            </span>
            <span class="block text-meta text-fg-3">
              {item.source_label}, {formatInstant(item.imported_at)}
            </span>
          </span>
          <Badge>{item.subject_label}</Badge>
        </div>
      {/snippet}
    </VirtualRows>
    {#if list.nextCursor !== null}
      <InfiniteFooter
        shown={list.items.length}
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        noun="items"
        loading={list.moreBusy}
        error={list.moreError}
        testid="imports-more"
        onmore={() => list.more()}
      />
    {/if}
  {/if}
</PageShell>
