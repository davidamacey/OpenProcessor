<script lang="ts">
  /**
   * Keywords: every keyword as a tree with its photo count (descendants included). A row opens
   * the photos with that keyword; its menu adds a child keyword, renames it or deletes it (a
   * keyword with children is refused by the server, in its own words).
   */
  import { SvelteSet } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Keyword } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    createKeyword,
    deleteKeyword,
    listKeywords,
    patchKeyword,
  } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import { keywordRows, matchingKeywords } from './keywordTree';
  import KeywordNameDialog from './KeywordNameDialog.svelte';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let keywords = $state.raw<Keyword[]>([]);
  const collapsed = new SvelteSet<string>();
  let dialog = $state<
    { kind: 'new'; parent: Keyword | null } | { kind: 'rename'; keyword: Keyword } | null
  >(null);
  let deleting = $state<Keyword | null>(null);
  let busy = $state(false);

  const shown = $derived(page.url.searchParams.get('keyword'));
  // The empty state offers the one primary act; the header offers it otherwise.
  const noKeywords = $derived(status === 'ready' && keywords.length === 0);
  // A long list gets its total and a filter box above it.
  const MANY = 50;
  let query = $state('');
  const many = $derived(keywords.length > MANY);
  const filtering = $derived(many && query.trim() !== '');
  const rows = $derived(
    filtering
      ? keywordRows(matchingKeywords(keywords, query), new Set())
      : keywordRows(keywords, collapsed),
  );
  // A long list shows its first rows and a "Show more": 448 rows is a page of 8,000 px.
  const PAGE = 100;
  let limit = $state(PAGE);
  const visible = $derived(rows.slice(0, limit));
  // A keyword has a chevron column only when some keyword has keywords inside it.
  const anyChildren = $derived(rows.some((r) => r.hasChildren));
  $effect(() => {
    void query;
    limit = PAGE;
  });

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const all: Keyword[] = [];
      let cursor: string | null = null;
      do {
        const res = await listKeywords(cursor, signal);
        all.push(...res.keywords);
        cursor = res.next_cursor;
      } while (cursor);
      keywords = all;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  function toggle(id: string): void {
    if (!collapsed.delete(id)) collapsed.add(id);
  }

  async function save(name: string): Promise<void> {
    if (!dialog) return;
    if (dialog.kind === 'new') {
      await createKeyword({ name, parent_id: dialog.parent?.keyword_id ?? null });
    } else {
      await patchKeyword(dialog.keyword.keyword_id, { name, parent_id: null });
    }
    dialog = null;
    await load();
  }

  async function remove(): Promise<void> {
    if (!deleting || busy) return;
    busy = true;
    try {
      await deleteKeyword(deleting.keyword_id);
      toastStore.success(`Keyword "${deleting.name}" deleted`);
      deleting = null;
      await load();
    } catch (e) {
      toastStore.error(apiErrorText(e));
      deleting = null;
    } finally {
      busy = false;
    }
  }

  function menuOf(k: Keyword): MenuItem[] {
    return [
      {
        id: 'child',
        label: 'Add a keyword inside',
        icon: 'plus',
        onselect: () => (dialog = { kind: 'new', parent: k }),
      },
      {
        id: 'rename',
        label: 'Rename',
        icon: 'pencil',
        onselect: () => (dialog = { kind: 'rename', keyword: k }),
      },
      {
        id: 'delete',
        label: 'Delete keyword',
        icon: 'trash',
        tone: 'danger',
        onselect: () => (deleting = k),
      },
    ];
  }

  const photosHref = (k: Keyword): string =>
    libraryHref(`/library/keywords?keyword=${encodeURIComponent(k.path)}`);
</script>

{#if shown}
  <LibraryPhotoList
    title={shown}
    filter={{ ...NO_FILTER, keyword: [shown] }}
    failedTitle="The photos with this keyword did not load"
  >
    {#snippet actions()}
      <a
        class="btn"
        href={resolve(libraryHref('/library/keywords') as '/')}
        data-testid="all-keywords"
      >
        All keywords
      </a>
    {/snippet}
    {#snippet empty()}
      <EmptyState
        icon="keyword"
        title="No photos have this keyword"
        description="Add the keyword to a photo from its information panel."
      >
        {#snippet action()}
          <a
            class="btn btn-primary"
            href={resolve(libraryHref('/library/keywords') as '/')}
          >
            Back to all keywords
          </a>
        {/snippet}
      </EmptyState>
    {/snippet}
  </LibraryPhotoList>
{:else}
  <PageShell width="full" data-testid="keywords-page">
    <PageHeader
      title="Keywords"
      description="Words you or your files attached to photos. Counts include the keywords inside."
    >
      {#snippet actions()}
        {#if !noKeywords}
          <Button
            variant="primary"
            icon="plus"
            onclick={() => (dialog = { kind: 'new', parent: null })}
            data-testid="new-keyword"
          >
            New keyword
          </Button>
        {/if}
      {/snippet}
    </PageHeader>

    {#if status === 'loading'}
      <div data-testid="keywords-loading"><Skeleton lines={8} /></div>
    {:else if status === 'failed'}
      <ErrorState
        title="Your keywords did not load"
        {error}
        onretry={() => void load()}
      />
    {:else if keywords.length === 0}
      <EmptyState
        icon="keyword"
        title="No keywords yet"
        description="Keywords from your photo files appear here. You can also make your own."
      >
        {#snippet action()}
          <Button
            variant="primary"
            icon="plus"
            onclick={() => (dialog = { kind: 'new', parent: null })}
          >
            New keyword
          </Button>
        {/snippet}
      </EmptyState>
    {:else}
      {#if many}
        <div
          class="mb-3 flex flex-wrap items-center gap-3"
          data-testid="keywords-toolbar"
        >
          <span class="text-body text-fg-2 tabular-nums" data-testid="keywords-total">
            {plural(keywords.length, 'keyword')}
          </span>
          <input
            class="input w-64 max-w-full"
            type="search"
            aria-label="Filter keywords by name"
            placeholder="Type part of a keyword"
            bind:value={query}
            data-testid="keywords-filter"
          />
          {#if filtering}
            <span class="text-meta text-fg-2 tabular-nums" role="status">
              {plural(rows.length, 'keyword')} shown
            </span>
          {/if}
        </div>
      {/if}
      {#if rows.length === 0}
        <p class="text-body text-fg-2" data-testid="keywords-no-match">
          No keyword matches "{query.trim()}".
        </p>
      {/if}
      <ul class="flex flex-col" data-testid="keyword-tree" aria-label="Keywords">
        {#each visible as row (row.keyword.keyword_id)}
          {@const k = row.keyword}
          <li
            class="flex items-center gap-1 rounded-control border-b border-line py-1 hover:bg-surface-1"
            style:padding-left="{row.depth * 20}px"
            data-testid="keyword-row"
          >
            {#if row.hasChildren}
              <Button
                size="sm"
                variant="ghost"
                icon={collapsed.has(k.keyword_id) ? 'chevron-right' : 'chevron-down'}
                aria-label="{collapsed.has(k.keyword_id)
                  ? 'Show'
                  : 'Hide'} the keywords inside {k.name}"
                title="{collapsed.has(k.keyword_id)
                  ? 'Show'
                  : 'Hide'} the keywords inside"
                onclick={() => toggle(k.keyword_id)}
              />
            {:else if anyChildren}
              <span class="inline-block w-8 shrink-0" aria-hidden="true"></span>
            {/if}
            <Icon name="keyword" size={16} class="shrink-0 text-fg-3" />
            <a
              class="inline-flex min-h-6 min-w-0 flex-1 items-center truncate text-body text-fg-1 hover:underline touch:min-h-11"
              href={resolve(photosHref(k) as '/')}
              title={k.path}
              data-testid="keyword-link"
            >
              <span class="truncate">{k.name}</span>
            </a>
            <span
              class="px-2 text-meta text-fg-2 tabular-nums"
              data-testid="keyword-count"
            >
              {plural(k.count, 'photo')}
            </span>
            <Menu
              label="Edit {k.name}"
              triggerIcon="ellipsis"
              items={menuOf(k)}
              align="end"
              triggerTestid="keyword-menu"
            />
          </li>
        {/each}
      </ul>
      {#if rows.length > limit}
        <InfiniteFooter
          shown={limit}
          total={rows.length}
          capped={false}
          unknown={false}
          noun="keywords"
          testid="keywords-more"
          onmore={() => void (limit += PAGE)}
        />
      {/if}
    {/if}
  </PageShell>

  {#if dialog}
    <KeywordNameDialog
      title={dialog.kind === 'rename'
        ? 'Rename keyword'
        : dialog.parent
          ? `New keyword inside ${dialog.parent.name}`
          : 'New keyword'}
      confirmLabel={dialog.kind === 'rename' ? 'Save keyword' : 'Create keyword'}
      initial={dialog.kind === 'rename' ? dialog.keyword.name : ''}
      onsave={save}
      onclose={() => (dialog = null)}
    />
  {/if}
  {#if deleting}
    <ConfirmDialog
      title="Delete this keyword?"
      confirmLabel="Delete keyword"
      danger
      {busy}
      onconfirm={() => void remove()}
      oncancel={() => (deleting = null)}
    >
      <p class="text-body text-fg-1">
        "{deleting.name}" is taken off its {plural(deleting.count, 'photo')}. The photos
        stay in the library.
      </p>
    </ConfirmDialog>
  {/if}
{/if}
