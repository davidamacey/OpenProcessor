<script lang="ts">
  /**
   * Finds a place to make the home place: the words typed ask the server what they could mean
   * (the same suggestions as the search box) and only the places are offered.
   */
  import Button from '$components/ui/Button.svelte';
  import type { SuggestItem } from '$contracts/ts/libraryWire';
  import { SuggestStore } from '$lib/library/suggestStore.svelte';

  interface Props {
    disabled?: boolean;
    /** A home place is already set, so the label offers another one. */
    hasHome?: boolean;
    /** A place was chosen: its `place` filter value and its name. */
    onpick: (key: string, name: string) => void;
  }
  let { disabled = false, hasHome = false, onpick }: Props = $props();

  const suggest = new SuggestStore();
  let words = $state('');
  const places = $derived(
    suggest.items.filter((i: SuggestItem) => i.kind === 'place' && i.filter.place?.[0]),
  );

  function pick(item: SuggestItem): void {
    onpick(item.filter.place![0]!, item.label);
    words = '';
    suggest.close();
  }
</script>

<div data-testid="home-place-picker">
  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">
      {hasHome ? 'Choose another place' : 'Choose a home place'}
    </span>
    <input
      class="input w-full max-w-sm touch:min-h-11"
      type="text"
      autocomplete="off"
      {disabled}
      bind:value={words}
      oninput={() => suggest.input(words)}
      placeholder="Town, region or country"
      data-testid="home-place-input"
    />
    <span class="mt-1 block text-meta text-fg-2">
      Type a town, region or country, then pick it from the list.
    </span>
  </label>
  {#if suggest.status === 'ready' && words.trim() !== ''}
    {#if places.length === 0}
      <p class="mt-2 text-meta text-fg-2" role="status">
        No place found for these words.
      </p>
    {:else}
      <ul class="mt-2 flex flex-wrap gap-2" aria-label="Places found">
        {#each places as item (item.label)}
          <li>
            <Button
              size="sm"
              class="touch:min-h-11"
              icon="location"
              data-testid="home-place-option"
              onclick={() => pick(item)}
            >
              {item.label}
            </Button>
          </li>
        {/each}
      </ul>
    {/if}
  {:else if suggest.status === 'failed'}
    <p class="mt-2 text-meta text-danger-text" role="status">
      Places did not load. Try again.
    </p>
  {/if}
</div>
