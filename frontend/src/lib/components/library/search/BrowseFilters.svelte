<script lang="ts">
  /**
   * The filters of chapter 9 beside the facets: the colours the library can be searched by
   * (the served names, labels and swatches, and the served sentence about photos with no
   * colours yet), a file-size range typed in megabytes, a plate text, and the grouped filter, a rule built
   * with the rule builder. Each change goes up as a new filter; the screen puts it in the
   * address.
   */
  import Button from '$components/ui/Button.svelte';
  import PlateFilter from '$components/library/plates/PlateFilter.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LibraryFilter } from '$contracts/ts/libraryWire';
  import type { ColourStore } from '$lib/library/colourStore.svelte';
  import { bytesToMegabytes, megabytesToBytes } from '$lib/library/sizeRange';

  interface Props {
    filter: LibraryFilter;
    colours: ColourStore;
    onchange: (filter: LibraryFilter) => void;
    ongroup: () => void;
  }
  let { filter, colours, onchange, ongroup }: Props = $props();

  let sizeError = $state<string | null>(null);

  function toggleColour(name: string): void {
    const on = filter.colour?.includes(name) ?? false;
    const rest = (filter.colour ?? []).filter((c) => c !== name);
    const next = on ? rest : [...rest, name];
    onchange({ ...filter, colour: next.length > 0 ? next : null });
  }

  function setSize(key: 'size_min_bytes' | 'size_max_bytes', text: string): void {
    const bytes = megabytesToBytes(text);
    if (bytes === 'invalid') {
      sizeError = 'Type a number of megabytes, for example 2.5.';
      return;
    }
    sizeError = null;
    if (bytes !== filter[key]) onchange({ ...filter, [key]: bytes });
  }
</script>

<div class="px-3 pt-3 md:px-4" data-testid="browse-filters">
  <Section title="Color">
    {#if colours.status === 'loading'}
      <Skeleton lines={2} />
    {:else if colours.status === 'failed'}
      <p
        class="flex flex-wrap items-center gap-2 text-body text-fg-2"
        data-testid="colours-failed"
      >
        {colours.error}
        <Button size="sm" onclick={() => void colours.load()}>Retry</Button>
      </p>
    {:else if colours.choices}
      <ul class="flex flex-wrap gap-2" data-testid="colour-filter">
        {#each colours.choices.colours as colour (colour.name)}
          {@const on = filter.colour?.includes(colour.name) ?? false}
          <li>
            <button
              type="button"
              class="chip {on ? 'chip-accent' : ''} gap-1.5 touch:min-h-11"
              aria-pressed={on}
              data-testid="colour-chip"
              data-colour={colour.name}
              onclick={() => toggleColour(colour.name)}
            >
              <span
                class="size-3 shrink-0 rounded-full border border-line-strong"
                style:background-color={colour.swatch}
                aria-hidden="true"
              ></span>
              {colour.label}
            </button>
          </li>
        {/each}
      </ul>
      <p class="mt-2 text-meta text-fg-2" data-testid="colour-sentence">
        {colours.choices.sentence}
      </p>
    {/if}
  </Section>

  <Section title="File size">
    <div class="flex flex-wrap gap-3">
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">At least (MB)</span>
        <input
          class="input w-28 touch:min-h-11"
          type="text"
          inputmode="decimal"
          autocomplete="off"
          placeholder="0"
          value={bytesToMegabytes(filter.size_min_bytes)}
          data-testid="size-min"
          onchange={(e) => setSize('size_min_bytes', e.currentTarget.value)}
        />
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">At most (MB)</span>
        <input
          class="input w-28 touch:min-h-11"
          type="text"
          inputmode="decimal"
          autocomplete="off"
          placeholder="No limit"
          value={bytesToMegabytes(filter.size_max_bytes)}
          data-testid="size-max"
          onchange={(e) => setSize('size_max_bytes', e.currentTarget.value)}
        />
      </label>
    </div>
    <p class="mt-1 text-meta text-fg-2" data-testid="size-help">
      Type a size, then leave the box; the photos narrow at once.
    </p>
    {#if sizeError}
      <p class="mt-1 text-meta text-danger-text" role="alert" data-testid="size-error">
        {sizeError}
      </p>
    {/if}
  </Section>

  <PlateFilter {filter} {onchange} />

  <Section title="Grouped filter">
    <p class="mb-2 text-meta text-fg-2">
      Combine tests with all, any or none, in groups inside groups.
    </p>
    <Button
      icon="funnel"
      class="touch:min-h-11"
      aria-haspopup="dialog"
      data-testid="grouped-filter"
      onclick={ongroup}
    >
      {filter.rule ? 'Edit grouped filter' : 'Add a grouped filter'}
    </Button>
  </Section>
</div>
