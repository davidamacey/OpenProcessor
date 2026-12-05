<script lang="ts">
  /**
   * Shared flat crop grid: dndzone + `createSelection`-based click/
   * multi-select + `<CropCard>` with absolute-positioned overlay chips.
   * Extracted from `/clusters/[id]`'s single-zone rendering pattern
   * (src/routes/clusters/[id]/+page.svelte) for reuse by the global
   * search-result grid on `/clusters` (see `CropResultGrid` usage in
   * `src/routes/clusters/+page.svelte`).
   *
   * Deliberately flat — one dndzone, no sub-cluster grouping, no cut-line.
   * Global search results aren't scoped to a single cluster, so AHC
   * sub-clustering and the outliers cut-line don't apply here; a caller
   * that needs those (i.e. `/clusters/[id]` itself) still owns its own
   * per-group dndzone loop today. This component only extracts the
   * flat-list case; retro-fitting `/clusters/[id]` onto it is a
   * follow-up, not done in this change (see report for why).
   *
   * The grid is a draggable-only zone: dragging a card out (onto the
   * layout's ClassSidebar) removes it locally; the real label RPC is the
   * caller's job via `dropOnClassStore`, mirroring `/clusters/[id]`.
   */
  import { dndzone, SOURCES, TRIGGERS } from 'svelte-dnd-action';
  import CropCard from '$components/CropCard.svelte';
  import ScoreChip from '$components/ScoreChip.svelte';
  import { captureDragSelection } from '$lib/dragSelection';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { isPlainClick, type Selection } from '$lib/selection.svelte';
  import type { Crop } from '$lib/types';

  /** The narrowest a card may be at the middle rung (9rem), before the tile-size slider moves it. */
  const CARD_WIDTH = 144;
  const cardWidth = $derived(tileSizeStore.px('workspace', CARD_WIDTH));

  interface Props {
    items: Crop[];
    sel: Selection;
    /** Match-score badge value (top-left), e.g. search similarity. Return
     *  null/undefined to omit the chip for that crop. */
    scoreOf?: (crop: Crop) => number | null | undefined;
    /** Extra overlay rendered top-right of each card (e.g. cluster-origin
     *  badge) — a snippet so the caller controls its own data lookups. */
    cornerBadge?: import('svelte').Snippet<[Crop]>;
    ondetail?: (crop: Crop) => void;
    /** A plain click (no Ctrl, Cmd or Shift) on a card: it is the card the details follow. */
    onfocuscrop?: (crop: Crop) => void;
    onsimilar?: (crop: Crop) => void;
    onacceptVlm?: (crop: Crop) => void;
    onrejectVlm?: (crop: Crop) => void;
    /** Fired whenever the in-flight drag's captured id set changes
     *  (drag start / drag end) — mirrors `/clusters/[id]`'s `dragIds`. */
    ondragidschange?: (ids: string[]) => void;
  }

  let {
    items,
    sel,
    scoreOf,
    cornerBadge,
    ondetail,
    onfocuscrop,
    onsimilar,
    onacceptVlm,
    onrejectVlm,
    ondragidschange,
  }: Props = $props();

  // Drag-local override of the rendered list, mirroring gridGroups.svelte's
  // reconciliation: reset on every finalize so a stale dnd snapshot can
  // never paint back an item the caller already removed from `items`.
  let dragItems = $state<Crop[] | null>(null);
  const renderItems = $derived(dragItems ?? items);

  let dragIds = $state<string[]>([]);

  function clickSelect(crop: Crop, e?: MouseEvent): void {
    sel.click(
      crop.id,
      e,
      items.map((c) => c.id),
    );
    if (isPlainClick(e)) onfocuscrop?.(crop);
  }

  function onConsider(
    e: CustomEvent<{
      items: Crop[];
      info: { id: string; trigger: TRIGGERS; source: SOURCES };
    }>,
  ): void {
    const captured = captureDragSelection(e.detail.info?.id, dragIds, sel);
    if (captured) {
      dragIds = captured;
      ondragidschange?.(dragIds);
    }
    dragItems = e.detail.items;
  }

  function onFinalize(
    e: CustomEvent<{ items: Crop[]; info: { trigger: TRIGGERS } }>,
  ): void {
    dragItems = null;
    if (e.detail.info.trigger === TRIGGERS.DROPPED_INTO_ANOTHER) {
      setTimeout(() => {
        dragIds = [];
        ondragidschange?.(dragIds);
      }, 0);
    } else {
      dragIds = [];
      ondragidschange?.(dragIds);
    }
  }
</script>

<div
  class="tile-grid gap-3"
  style:--tile-size="{cardWidth}px"
  use:dndzone={{
    items: renderItems,
    type: 'crop-card',
    flipDurationMs: 150,
    dropTargetStyle: { outline: '2px dashed rgb(59 130 246 / 0.6)' },
    dragDisabled: false,
    dropFromOthersDisabled: true,
  }}
  onconsider={onConsider}
  onfinalize={onFinalize}
>
  {#each renderItems as crop (crop.id)}
    <div class="relative">
      <CropCard
        {crop}
        selected={sel.has(crop.id)}
        onclick={(c, e) => clickSelect(c, e)}
        {onacceptVlm}
        {onrejectVlm}
        {ondetail}
        {onsimilar}
        chipsAbove={scoreOf?.(crop) != null || !!cornerBadge}
      />
      {#if scoreOf?.(crop) != null || cornerBadge}
        <!-- p7 (2026-09-24 interactive pass): the MATCH/cluster chips sit
             on top of the crop image itself (object-contain, so a
             tall/portrait crop has little letterbox padding up there to
             sit in) and were unreadable against busy image content. A
             scrim behind the whole top strip keeps them legible without
             needing per-image letterbox-rect math. -->
        <div
          class="pointer-events-none absolute inset-x-0 top-0 h-7 rounded-t-md bg-black/55"
        ></div>
      {/if}
      {#if scoreOf}
        {@const score = scoreOf(crop)}
        {#if score != null}
          <div class="pointer-events-none absolute left-1 top-1 z-10">
            <ScoreChip label="match" value={score} size="sm" />
          </div>
        {/if}
      {/if}
      {#if cornerBadge}
        <div
          class="pointer-events-none absolute right-1 top-1 z-10 flex max-w-[calc(100%-5.25rem)] justify-end"
        >
          {@render cornerBadge(crop)}
        </div>
      {/if}
    </div>
  {/each}
</div>
