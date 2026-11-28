<script lang="ts">
  /**
   * The facets beside the search results: for each field the server offers (year, objects,
   * country, camera, lens, keyword) its values with how many photos each holds. A value is a
   * toggle: pressing it narrows the search by it, pressing it again takes it out. Counts and
   * labels are the server's. A field with no values is left out.
   */
  import type { Snippet } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Facets, LibraryFilter } from '$contracts/ts/libraryWire';
  import {
    FACET_FIELDS,
    isFacetOn,
    valuesOf,
    type FacetFieldName,
  } from '$lib/library/facets';

  interface Props {
    facets: Facets | null;
    status: 'loading' | 'ready' | 'failed';
    error: string | null;
    filter: LibraryFilter;
    ontoggle: (field: FacetFieldName, value: string) => void;
    onretry: () => void;
    /** The filters above the facets (colour, file size, grouped filter). */
    before?: Snippet;
  }
  let { facets, status, error, filter, ontoggle, onretry, before }: Props = $props();

  const groups = $derived(
    facets
      ? FACET_FIELDS.map((f) => ({ ...f, values: valuesOf(facets, f.field) })).filter(
          (g) => g.values.length > 0,
        )
      : [],
  );
</script>

{@render before?.()}
<div data-testid="facet-panel" class="px-3 py-3 md:px-4">
  {#if status === 'loading'}
    <div data-testid="facets-loading"><Skeleton lines={8} /></div>
  {:else if status === 'failed'}
    <ErrorState title="Filters did not load" message={error ?? undefined} {onretry} />
  {:else if groups.length === 0}
    <p class="text-body text-fg-2">There is nothing to filter these photos by.</p>
  {:else}
    {#each groups as group (group.field)}
      <Section title={group.title}>
        <ul class="flex flex-col">
          {#each group.values as v (v.value)}
            {@const on = isFacetOn(filter, group.field, v.value)}
            <li>
              <button
                type="button"
                class="flex w-full items-center gap-2 rounded-control px-2 py-1.5 text-left text-body touch:min-h-11 {on
                  ? 'bg-accent-soft text-accent-text'
                  : 'text-fg-1 hover:bg-surface-2'}"
                aria-pressed={on}
                title={v.label}
                data-testid="facet-value"
                data-field={group.field}
                data-value={v.value}
                onclick={() => ontoggle(group.field, v.value)}
              >
                <span class="flex size-4 shrink-0 items-center justify-center">
                  {#if on}<Icon name="check" size={14} />{/if}
                </span>
                <span class="min-w-0 flex-1 truncate">{v.label}</span>
                <span class="text-meta text-fg-2 tabular-nums">
                  {v.count.toLocaleString()}
                </span>
              </button>
            </li>
          {/each}
        </ul>
      </Section>
    {/each}
  {/if}
</div>
