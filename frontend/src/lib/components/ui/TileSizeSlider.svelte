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
    /** False where there is no person to keep a choice for (a guest of a link): the tiles change
     *  for this visit and nothing is saved. */
    persist?: boolean;
  }
  let { family, persist = true }: Props = $props();

  function choose(next: number, final: boolean): void {
    if (persist && final) void tileSizeStore.commit(family, next);
    else tileSizeStore.preview(family, next);
  }

  const rung = $derived(tileSizeStore.rung(family));

  $effect(() => {
    const offs = [
      keyboardStore.registerAction('global.tile_bigger', () => {
        if (persist) void tileSizeStore.bigger(family);
        else tileSizeStore.preview(family, rung + 1);
        return true;
      }),
      keyboardStore.registerAction('global.tile_smaller', () => {
        if (persist) void tileSizeStore.smaller(family);
        else tileSizeStore.preview(family, rung - 1);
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
    oninput={(e) => choose(Number(e.currentTarget.value), false)}
    onchange={(e) => choose(Number(e.currentTarget.value), true)}
  />
  <Icon name="square" size={16} />
</div>
