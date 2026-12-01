<script lang="ts">
  /**
   * The bar of acts on the locked folder's selection, shown only while something is selected:
   * the count, Move out of the folder and Clear. At 430 px it sits at the bottom in one row with
   * 44 px buttons. Moving out applies at once and offers Undo where the server recorded the move.
   */
  import Button from '$components/ui/Button.svelte';
  import { plural } from '$lib/format/plural';
  import { reserveBarSpace } from '$lib/library/barClearance.svelte';
  import type { LibrarySelection } from '$lib/library/librarySelection.svelte';
  import { keymapStore } from '$stores/keymap.svelte';

  interface Props {
    selection: LibrarySelection;
    busy: boolean;
    onmoveout: () => void;
  }
  let { selection, busy, onmoveout }: Props = $props();
</script>

{#if !selection.empty}
  <div
    class="flex flex-wrap items-center gap-2 border-b border-line bg-surface-1 px-4 py-2 md:px-gutter max-md:fixed max-md:inset-x-0 max-md:bottom-0 max-md:z-40 max-md:border-t max-md:border-b-0 max-md:shadow-e3"
    role="toolbar"
    aria-label="Acts on the selected photos"
    data-testid="locked-bar"
    use:reserveBarSpace
  >
    <Button
      variant="ghost"
      icon="x"
      aria-label="Clear the selection"
      title="Clear the selection ({keymapStore.glyph('library.escape')})"
      class="touch:min-h-11"
      onclick={() => selection.clear()}
    />
    <span
      class="text-body text-fg-1 tabular-nums"
      aria-live="polite"
      data-testid="locked-count"
    >
      {plural(selection.count, 'photo')} selected
    </span>
    <span class="grow"></span>
    <Button
      variant="primary"
      icon="unlock"
      loading={busy}
      class="touch:min-h-11"
      data-testid="locked-move-out"
      onclick={onmoveout}
    >
      Move out of the folder
    </Button>
  </div>
{/if}
