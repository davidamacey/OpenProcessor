<script lang="ts">
  /**
   * The tile-size control of a family of grids: a native range input (so the arrow keys, Home,
   * End and the Page keys all work) with a four-tile grid icon at one end and a single large tile at
   * the other. The grid follows the thumb while it moves (`input`); letting go (`change`) saves
   * the rung for the person (`tileSizeStore`). The keymap actions `global.tile_bigger` and
   * `global.tile_smaller` do the same from the keyboard while a slider is on the screen; they go
   * through the keyboard store, so no listener of its own is added.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { RUNG_COUNT, RUNG_WORDS, type TileFamily } from '$lib/library/tileLadder';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';

  interface Props {
    family: TileFamily;
  }
  let { family }: Props = $props();

  const rung = $derived(tileSizeStore.rung(family));

  $effect(() => {
    const offs = [
      keyboardStore.registerAction('global.tile_bigger', () => {
        void tileSizeStore.bigger(family);
        return true;
      }),
      keyboardStore.registerAction('global.tile_smaller', () => {
        void tileSizeStore.smaller(family);
        return true;
      }),
    ];
    return () => offs.forEach((off) => off());
  });
</script>

<div class="flex items-center gap-2 text-fg-2" data-testid="tile-size">
  <Icon name="grid-2x2" size={16} />
  <input
    type="range"
    class="h-6 w-24 cursor-pointer accent-accent touch:h-11"
    min="0"
    max={RUNG_COUNT - 1}
    step="1"
    value={rung}
    aria-label="Tile size"
    aria-valuetext="{RUNG_WORDS[rung]}, {rung + 1} of {RUNG_COUNT}"
    title="Tile size"
    oninput={(e) => tileSizeStore.preview(family, Number(e.currentTarget.value))}
    onchange={(e) => void tileSizeStore.commit(family, Number(e.currentTarget.value))}
  />
  <Icon name="square" size={16} />
</div>
