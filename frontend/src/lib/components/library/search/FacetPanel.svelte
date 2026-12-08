<script lang="ts">
  /**
   * The facets beside the search results: for each field the server offers (year, objects,
   * country, camera, lens, keyword) its values with how many photos each holds. A value is a
   * toggle: pressing it narrows the search by it, pressing it again takes it out. Counts and
   * labels are the server's. A field with no values is left out. Every value is in the list: a long
   * one scrolls in its own region and has a box to type in to narrow it.
   */
  import type { Snippet } from 'svelte';
  import { SvelteMap } from 'svelte/reactivity';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Facets, LibraryFilter } from '$contracts/ts/libraryWire';
  import {
    FACET_FIELDS,
    isFacetOn,
    totalOf,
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

  /** A field with more values than this scrolls in a box and offers a type-to-filter box. */
  const MANY = 8;
  type Group = ReturnType<typeof groupsOf>[number];
  const typed = new SvelteMap<FacetFieldName, string>();

  const groupsOf = (from: Facets) =>
    FACET_FIELDS.map((f) => ({
      ...f,
      values: valuesOf(from, f.field),
      total: totalOf(from, f.field),
    })).filter((g) => g.values.length > 0);
  const groups = $derived(facets ? groupsOf(facets) : []);
  /** The values whose label holds the typed words; a value that is on always shows. */
  const shownOf = <V extends { value: string; label: string }>(
    field: FacetFieldName,
    values: V[],
    on: (value: string) => boolean,
  ): V[] => {
    const needle = (typed.get(field) ?? '').trim().toLowerCase();
    return needle === ''
      ? values
      : values.filter((v) => v.label.toLowerCase().includes(needle) || on(v.value));
  };
</script>

{#snippet items(group: Group)}
  <ul class="flex flex-col">
    {#each shownOf( group.field, group.values, (value) => isFacetOn(filter, group.field, value) ) as v (v.value)}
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
{/snippet}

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
        {#if group.values.length > MANY}
          <div class="mb-1 px-1">
            <input
              class="input w-full touch:min-h-11"
              type="search"
              aria-label="Filter {group.title}"
              placeholder="Filter {group.title.toLowerCase()}"
              value={typed.get(group.field) ?? ''}
              oninput={(e) => typed.set(group.field, e.currentTarget.value)}
              data-testid="facet-filter"
              data-field={group.field}
            />
          </div>
          <ScrollRegion
            label="{group.title} values"
            class="max-h-64"
            data-testid="facet-values"
            data-field={group.field}
          >
            {@render items(group)}
          </ScrollRegion>
        {:else}
          {@render items(group)}
        {/if}
        {#if group.total > group.values.length}
          <p class="mt-1 px-2 text-meta text-fg-2 tabular-nums" data-testid="facet-cut">
            The {group.values.length} most common of {group.total.toLocaleString()}
          </p>
        {/if}
      </Section>
    {/each}
  {/if}
</div>
