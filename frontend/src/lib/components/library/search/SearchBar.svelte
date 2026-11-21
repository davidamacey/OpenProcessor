<script lang="ts">
  /**
   * The search box with type-ahead. Typing asks the server what the words could mean (a place,
   * a keyword, an album, an object, a camera, text read in photos); the suggestions open under
   * the box as a listbox that the arrow keys walk and Enter or a press picks. Enter on plain
   * words searches them. Escape closes the suggestions first. The combobox pattern:
   * https://www.w3.org/WAI/ARIA/apg/patterns/combobox/ (focus stays in the input; the
   * highlighted option is `aria-activedescendant`).
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import type { SuggestItem } from '$contracts/ts/libraryWire';
  import type { SuggestStore } from '$lib/library/suggestStore.svelte';

  interface Props {
    /** The words in the box. */
    value: string;
    suggest: SuggestStore;
    /** The words were submitted. */
    onsearch: (words: string) => void;
    /** A suggestion was picked. */
    onpick: (item: SuggestItem) => void;
  }
  let { value = $bindable(), suggest, onsearch, onpick }: Props = $props();

  /** What each served suggestion kind is called, and its icon. */
  const KINDS: Record<string, { label: string; icon: IconName }> = {
    place: { label: 'Place', icon: 'location' },
    keyword: { label: 'Keyword', icon: 'keyword' },
    album: { label: 'Album', icon: 'album' },
    class: { label: 'Object', icon: 'scan' },
    camera: { label: 'Camera', icon: 'library' },
    text: { label: 'Text in photos', icon: 'type' },
    person: { label: 'Person', icon: 'people' },
  };

  const LIST_ID = 'search-suggestions';
  let focused = $state(false);
  const open = $derived(focused && suggest.status !== 'idle');
  const active = $derived(
    suggest.highlight >= 0 ? `${LIST_ID}-${suggest.highlight}` : undefined,
  );

  function oninput(): void {
    suggest.input(value);
  }

  function pick(item: SuggestItem): void {
    suggest.close();
    onpick(item);
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (suggest.items.length === 0) return;
      e.preventDefault();
      suggest.move(e.key === 'ArrowDown' ? 1 : -1);
    } else if (e.key === 'Escape' && open) {
      e.preventDefault();
      e.stopPropagation();
      suggest.close();
    } else if (e.key === 'Enter' && suggest.highlight >= 0) {
      e.preventDefault();
      pick(suggest.items[suggest.highlight]!);
    }
  }

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    suggest.close();
    onsearch(value.trim());
  }
</script>

<form role="search" class="flex items-start gap-2" onsubmit={submit}>
  <div class="min-w-0 flex-1">
    <div class="relative">
      <Icon
        name="search"
        class="pointer-events-none absolute top-2.5 left-3 text-fg-3 max-md:top-3"
      />
      <input
        type="text"
        class="input w-full pr-9 pl-9 max-md:min-h-11"
        role="combobox"
        aria-label="Search photos"
        aria-describedby="search-help"
        aria-autocomplete="list"
        aria-expanded={open}
        aria-controls={open && suggest.items.length > 0 ? LIST_ID : undefined}
        aria-activedescendant={active}
        autocomplete="off"
        placeholder="Search by words, place, camera or object"
        data-testid="search-input"
        bind:value
        {oninput}
        {onkeydown}
        onfocus={() => (focused = true)}
        onblur={() => {
          focused = false;
          suggest.close();
        }}
      />
      {#if value}
        <button
          type="button"
          class="absolute top-1 right-1 flex size-7 items-center justify-center rounded-control text-fg-2 hover:text-fg-1 max-md:top-0.5 max-md:size-10"
          aria-label="Clear the words"
          title="Clear the words"
          data-testid="search-clear"
          onmousedown={(e) => e.preventDefault()}
          onclick={() => {
            value = '';
            suggest.close();
          }}
        >
          <Icon name="x" size={16} />
        </button>
      {/if}
      <div
        class="absolute inset-x-0 top-full z-60 mt-1 rounded-card border border-line bg-surface-3 shadow-e3 {open
          ? ''
          : 'hidden'}"
        data-testid="search-suggestions"
      >
        {#if suggest.items.length > 0}
          <ul id={LIST_ID} role="listbox" aria-label="Suggestions" class="py-1">
            {#each suggest.items as item, i (`${item.kind}:${item.label}`)}
              {@const kind = KINDS[item.kind]}
              <!-- The input owns the keys of a combobox; an option is never focused. -->
              <!-- svelte-ignore a11y_click_events_have_key_events -->
              <li
                id="{LIST_ID}-{i}"
                role="option"
                aria-selected={suggest.highlight === i}
                class="flex cursor-pointer items-center gap-2 px-3 py-2 text-body text-fg-1 max-md:min-h-11 {suggest.highlight ===
                i
                  ? 'bg-surface-2'
                  : 'hover:bg-surface-2'}"
                onmousedown={(e) => e.preventDefault()}
                onclick={() => pick(item)}
              >
                <Icon name={kind?.icon ?? 'search'} size={16} class="text-fg-3" />
                <span class="min-w-0 flex-1 truncate">{item.label}</span>
                <span class="text-meta text-fg-3">{kind?.label ?? item.kind}</span>
              </li>
            {/each}
          </ul>
        {/if}
        {#if suggest.status === 'loading'}
          <p class="px-3 py-2 text-meta text-fg-2" role="status">
            Looking for suggestions
          </p>
        {:else if suggest.status === 'failed'}
          <p class="px-3 py-2 text-meta text-fg-2" role="status">
            Suggestions did not load. Press Enter to search the words as typed.
          </p>
        {:else if suggest.items.length === 0}
          <p class="px-3 py-2 text-meta text-fg-2" role="status">
            No suggestions. Press Enter to search the words as typed.
          </p>
        {/if}
      </div>
    </div>
    <p id="search-help" class="mt-1 text-meta text-fg-3">
      Words, a place, a keyword, a camera or text read in photos.
    </p>
  </div>
  <Button
    type="submit"
    variant="primary"
    class="max-md:min-h-11"
    data-testid="search-submit">Search</Button
  >
</form>
