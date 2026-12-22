<script lang="ts">
  /**
   * Smart albums: the albums that fill themselves from a rule, and saved searches, as cards
   * with their live counts ("10,000+" when the server caps one), or the served reason when
   * the server cannot run an album's rule. New smart album opens the rule builder.
   */
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { SmartAlbum } from '$contracts/ts/libraryWire';
  import { listSmartAlbums } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import {
    ALBUM_KIND_LABELS,
    wordsOf,
  } from '$components/library/calendar/calendarLabels';
  import CollectionCard from './CollectionCard.svelte';
  import CollectionGrid from './CollectionGrid.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let albums = $state.raw<SmartAlbum[]>([]);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const all: SmartAlbum[] = [];
      let cursor: string | null = null;
      do {
        const page = await listSmartAlbums(cursor, signal);
        all.push(...page.smart_albums);
        cursor = page.next_cursor;
      } while (cursor);
      albums = all;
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

  // The empty state offers the one primary act; the header offers it otherwise.
  const empty = $derived(status === 'ready' && albums.length === 0);
  const newHref = libraryHref('/library/smart-albums/new');
  const count = (a: SmartAlbum): string =>
    a.count_capped ? `${a.count.toLocaleString()}+ photos` : plural(a.count, 'photo');
</script>

<PageShell width="full" data-testid="smart-albums-page">
  <PageHeader
    title="Smart albums"
    description="Albums that fill themselves with every photo matching a rule, such as favorites from last summer."
  >
    {#snippet actions()}
      {#if !empty}
        <a
          class="btn btn-primary"
          href={resolve(newHref as '/')}
          data-testid="new-smart-album"
        >
          <Icon name="plus" size={16} />New smart album
        </a>
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <CollectionGrid loading />
  {:else if status === 'failed'}
    <ErrorState
      title="Your smart albums did not load"
      {error}
      onretry={() => void load()}
    />
  {:else if albums.length === 0}
    <EmptyState
      icon="smart-album"
      title="No smart albums yet"
      description="Describe the photos you want, and the album keeps itself up to date."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(newHref as '/')}>
          <Icon name="plus" size={16} />New smart album
        </a>
      {/snippet}
    </EmptyState>
  {:else}
    <CollectionGrid items={albums} itemKey={(a) => a.smart_album_id} label="Smart albums">
      {#snippet card(a)}
        <CollectionCard
          href={libraryHref(
            `/library/smart-albums/${encodeURIComponent(a.smart_album_id)}`,
          )}
          title={a.title}
          detail={a.broken_reason ??
            (a.kind === 'smart_album'
              ? count(a)
              : `${count(a)} · ${wordsOf(ALBUM_KIND_LABELS, a.kind)}`)}
          coverUrl={a.cover_url}
          redact={a.redact}
          redactPending={a.redact_pending}
          icon="smart-album"
          testid="smart-album-card"
        />
      {/snippet}
    </CollectionGrid>
  {/if}
</PageShell>
