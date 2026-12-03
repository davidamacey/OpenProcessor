<script lang="ts">
  /**
   * The facets beside the search results: for each field the server offers (year, objects,
   * country, camera, lens, keyword) its values with how many photos each holds. A value is a
   * toggle: pressing it narrows the search by it, pressing it again takes it out. Counts and
   * labels are the server's. A field with no values is left out.
   */
  import type { Snippet } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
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

  /** The values a field shows before "Show more"; a value that is on always shows. */
  const PREVIEW = 5;
  const expanded = new SvelteSet<FacetFieldName>();

  const groups = $derived(
    facets
      ? FACET_FIELDS.map((f) => ({
          ...f,
          values: valuesOf(facets, f.field),
          total: totalOf(facets, f.field),
        })).filter((g) => g.values.length > 0)
      : [],
  );
  const shownOf = <V extends { value: string }>(
    field: FacetFieldName,
    values: V[],
    on: (value: string) => boolean,
  ): V[] =>
    expanded.has(field) ? values : values.filter((v, i) => i < PREVIEW || on(v.value));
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
        {#if group.values.length > PREVIEW}
          <div class="mt-1 flex flex-col items-start gap-1">
            <Button
              variant="ghost"
              size="sm"
              data-testid="facet-more"
              data-field={group.field}
              aria-expanded={expanded.has(group.field)}
              aria-label={expanded.has(group.field)
                ? `Show fewer in ${group.title}`
                : `Show ${group.values.length - PREVIEW} more in ${group.title}`}
              onclick={() =>
                expanded.has(group.field)
                  ? expanded.delete(group.field)
                  : expanded.add(group.field)}
            >
              {expanded.has(group.field)
                ? 'Show fewer'
                : `Show ${group.values.length - PREVIEW} more`}
            </Button>
            {#if expanded.has(group.field) && group.total > group.values.length}
              <p class="px-2 text-meta text-fg-2 tabular-nums" data-testid="facet-cut">
                The {group.values.length} most common of {group.total.toLocaleString()}
              </p>
            {/if}
          </div>
        {/if}
      </Section>
    {/each}
  {/if}
</div>
