<script lang="ts">
  /**
   * The plate text filter of the browse filters: a plate or part of one, and how it should match
   * (the served match words: the whole plate, a part of it, or close with up to two wrong
   * characters). `ABC-123` and `ABC123` are the same plate; the server folds both. Absent while
   * plate reading is off for the library, since the server refuses the filter then. Applying
   * goes up as a new filter; the screen puts it in the address and shows it as a chip.
   */
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { LibraryFilter } from '$contracts/ts/libraryWire';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { plateSwitch } from '$lib/library/plateSwitch';
  import { onMount } from 'svelte';

  interface Props {
    filter: LibraryFilter;
    onchange: (filter: LibraryFilter) => void;
  }
  let { filter, onchange }: Props = $props();

  /** The match kinds in the order the wire lists them: the whole plate first. */
  const MATCHES = ['exact', 'fragment', 'fuzzy'] as const;

  let on = $state(false);
  // The box follows the address (a chip taken out empties it) until the person types.
  let typed = $state<string | null>(null);
  let matchPick = $state<string | null>(null);
  const text = $derived(typed ?? filter.identity_text ?? '');
  const match = $derived(matchPick ?? filter.identity_text_match ?? 'exact');
  const help = $derived(words.match(match).help);

  onMount(() => {
    void words.ensure();
    const ctrl = new AbortController();
    getLibrarySettings(ctrl.signal).then(
      (s) => (on = plateSwitch(s).on),
      () => (on = false),
    );
    return () => ctrl.abort();
  });

  function apply(e: SubmitEvent): void {
    e.preventDefault();
    const plate = text.trim();
    typed = null;
    matchPick = null;
    onchange({
      ...filter,
      identity_text: plate === '' ? null : plate,
      identity_text_match: plate === '' || match === 'exact' ? null : match,
    });
  }
</script>

{#if on}
  <Section title="Plate text">
    <form
      class="flex flex-wrap items-end gap-3"
      onsubmit={apply}
      data-testid="plate-filter"
    >
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Plate</span>
        <input
          class="input w-40 font-mono touch:min-h-11"
          type="text"
          maxlength="64"
          autocomplete="off"
          autocapitalize="characters"
          spellcheck="false"
          placeholder="ABC-123"
          value={text}
          oninput={(e) => (typed = e.currentTarget.value)}
          data-testid="plate-filter-text"
        />
      </label>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Match</span>
        <select
          class="select touch:min-h-11"
          value={match}
          onchange={(e) => (matchPick = e.currentTarget.value)}
          data-testid="plate-filter-match"
        >
          {#each MATCHES as id (id)}
            <option value={id}>{words.match(id).label}</option>
          {/each}
        </select>
      </label>
      <Button
        type="submit"
        icon="search"
        class="touch:min-h-11"
        data-testid="plate-filter-apply"
      >
        Find plate
      </Button>
    </form>
    <p class="mt-1 text-meta text-fg-2" data-testid="plate-filter-help">{help}</p>
    <label class="mt-2 flex items-start gap-2 text-body touch:min-h-11">
      <input
        type="checkbox"
        class="mt-1"
        checked={filter.identity_text_to_check === true}
        onchange={(e) =>
          onchange({
            ...filter,
            identity_text_to_check: e.currentTarget.checked ? true : null,
          })}
        data-testid="plate-filter-check"
      />
      <span>
        <span class="block text-fg-1">{words.control('to_check').label}</span>
        <span class="block text-meta text-fg-2">{words.control('to_check').help}</span>
      </span>
    </label>
  </Section>
{/if}
