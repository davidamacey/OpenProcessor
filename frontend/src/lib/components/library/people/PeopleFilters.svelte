<script lang="ts">
  /**
   * The People screen's filters: who to show (everyone, named, unnamed), the order, and whether
   * hidden people are included. The server filters and orders; this only says what to ask for.
   */
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { PeopleFilter } from '$lib/components/library/people/peopleFilter';

  interface Props {
    filter: PeopleFilter;
    onchange: (filter: PeopleFilter) => void;
  }
  let { filter, onchange }: Props = $props();

  const NAMED = { all: null, named: true, unnamed: false } as const;
  const namedValue = $derived(
    filter.named === null ? 'all' : filter.named ? 'named' : 'unnamed',
  );
</script>

<div
  class="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2"
  role="toolbar"
  aria-label="Filters"
  data-testid="people-filters"
>
  <Segmented
    label="Show"
    showLabel
    value={namedValue}
    options={[
      { value: 'all', label: 'Everyone' },
      { value: 'named', label: 'Named' },
      { value: 'unnamed', label: 'Unnamed' },
    ]}
    onchange={(v) => onchange({ ...filter, named: NAMED[v as keyof typeof NAMED] })}
  />
  <Segmented
    label="Sort by"
    showLabel
    value={filter.sort}
    options={[
      { value: 'photos', label: 'Most photos' },
      { value: 'name', label: 'Name A-Z' },
      { value: 'recent', label: 'Most recent' },
    ]}
    onchange={(v) => onchange({ ...filter, sort: v as PeopleFilter['sort'] })}
  />
  <Button
    size="sm"
    icon="eye-off"
    aria-pressed={filter.includeHidden}
    title="Include the people you hid"
    class="max-md:min-h-11 {filter.includeHidden
      ? 'bg-accent-soft text-accent-text'
      : ''}"
    onclick={() => onchange({ ...filter, includeHidden: !filter.includeHidden })}
    >Hidden people</Button
  >
</div>
