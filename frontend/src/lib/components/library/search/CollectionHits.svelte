<script lang="ts">
  /**
   * "Collections" above the photos of a search: the events, trips, albums and memories whose
   * words (a title, a note) match what was typed. The kind word, the title and the matching line
   * of the note are served; each hit is a link to the collection.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import { libraryHref, type LibraryPath } from '$lib/library/libraryUrl';
  import type { CollectionHit } from '$contracts/ts/libraryWire';

  interface Props {
    hits: readonly CollectionHit[];
  }
  let { hits }: Props = $props();

  /** The screen of each kind of collection; the kind is a code, never shown. */
  const ROUTES: Record<string, string> = {
    event: 'events',
    trip: 'events',
    album: 'albums',
    memory: 'memories',
  };

  function href(hit: CollectionHit): string {
    const base = ROUTES[hit.kind] ?? 'events';
    return libraryHref(
      `/library/${base}/${encodeURIComponent(hit.collection_id)}` as LibraryPath,
    );
  }
</script>

{#if hits.length > 0}
  <section
    class="mb-4"
    aria-labelledby="search-collections"
    data-testid="search-collections"
  >
    <h2 id="search-collections" class="mb-2 text-meta font-medium text-fg-2">
      Collections
    </h2>
    <ul class="flex flex-col gap-1">
      {#each hits as hit (hit.collection_id)}
        <li>
          <a
            class="flex min-h-11 items-start gap-3 rounded-card border border-line bg-surface-1 px-3 py-2 hover:bg-surface-2"
            href={resolve(href(hit) as '/')}
            data-testid="collection-hit"
          >
            <Icon name="album" class="mt-0.5 size-4 shrink-0 text-fg-3" />
            <span class="min-w-0">
              <span class="block truncate text-body text-fg-1">
                <span class="text-meta text-fg-3" data-testid="collection-kind">
                  {hit.kind_label}
                </span>
                {hit.title}
              </span>
              {#if hit.snippet}
                <span
                  class="block truncate text-meta text-fg-3"
                  data-testid="collection-line"
                >
                  {hit.snippet}
                </span>
              {/if}
            </span>
          </a>
        </li>
      {/each}
    </ul>
  </section>
{/if}
