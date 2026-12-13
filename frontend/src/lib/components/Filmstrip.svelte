<!--
  A row of thumbnails around the focused one, with where the focus sits in the served order
  ("12 of 412"). Shared by Review (buttons) and the image editor (links): the caller supplies the
  served page, in the served order; this only draws it. A tile whose thumbnail cannot be served
  (the source file is gone) stays an empty tile, not a broken-image icon.
-->
<script lang="ts">
  import { resolve } from '$app/paths';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import ScrollStrip from '$components/ScrollStrip.svelte';
  import type { RedactBox } from '$contracts/ts/libraryWire';
  import { tilesThatFit } from '$lib/library/filmstripWindow';

  interface FilmstripTile {
    id: string;
    /** The tile's accessible name. */
    label: string;
    /** Absent when the wire serves no thumbnail for the tile: it shows no picture. */
    thumbUrl?: string;
    /** The served blur and cover of the thumbnail (the library; the workspace serves none). */
    redact?: readonly RedactBox[];
    redactPending?: boolean;
    /** Set: the tile is a link to it; unset: a button that calls `onSelect`. */
    href?: string;
  }

  interface Props {
    tiles: FilmstripTile[];
    focusedId: string | null;
    /** The served 0-based index of the focused item and the served total. */
    index?: number | null;
    total?: number | null;
    navLabel?: string;
    onSelect?: (id: string) => void;
    /** Reports how many tiles the strip's width fits whenever it changes. */
    onfit?: (count: number) => void;
    /** Empty slots before and after the tiles, so a focused tile near an end of the list stays centred. */
    padStart?: number;
    padEnd?: number;
  }

  let {
    tiles,
    focusedId,
    index = null,
    total = null,
    navLabel = 'Filmstrip',
    onSelect,
    onfit,
    padStart = 0,
    padEnd = 0,
  }: Props = $props();

  let failed = $state<Record<string, boolean>>({});
  let box = $state<HTMLDivElement | null>(null);

  // Report what the measured width fits; absent in a test DOM without ResizeObserver.
  $effect(() => {
    if (!box || !onfit || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) onfit(tilesThatFit(entry.contentRect.width));
    });
    ro.observe(box);
    return () => ro.disconnect();
  });

  const position = $derived(
    index !== null && total !== null ? `${index + 1} of ${total}` : null,
  );
  const TILE =
    'block h-14 w-20 shrink-0 overflow-hidden rounded-md border-2 focus-visible:ring-2 focus-visible:ring-info focus-visible:outline-none';
  const tone = (current: boolean) =>
    current ? 'border-info' : 'border-line opacity-80 hover:opacity-100';
</script>

{#snippet thumb(tile: FilmstripTile)}
  {#if tile.thumbUrl && !failed[tile.id]}
    <CoveredPicture
      src={tile.thumbUrl}
      boxes={tile.redact}
      pending={tile.redactPending}
      class="h-full w-full"
      onerror={() => (failed[tile.id] = true)}
    />
  {/if}
{/snippet}

<div class="flex items-center gap-3">
  {#if position}
    <span class="shrink-0 text-meta text-fg-2" data-testid="filmstrip-position">
      {position}
    </span>
  {/if}
  <div class="flex min-w-0 grow" bind:this={box}>
    <ScrollStrip
      {navLabel}
      activeKey={focusedId}
      navClass="grow"
      class="gap-2"
      testId="filmstrip"
    >
      {#each { length: padStart } as _, i (i)}
        <span
          class="block h-14 w-20 shrink-0"
          aria-hidden="true"
          data-testid="filmstrip-pad"
        ></span>
      {/each}
      {#each tiles as tile (tile.id)}
        {@const current = tile.id === focusedId}
        {#if tile.href}
          <a
            href={resolve(tile.href)}
            class="{TILE} {tone(current)}"
            aria-current={current ? 'true' : undefined}
            data-active={current ? 'true' : undefined}
            aria-label={tile.label}
            title={tile.label}
            data-testid="filmstrip-item"
            data-image-id={tile.id}
          >
            {@render thumb(tile)}
          </a>
        {:else}
          <button
            type="button"
            class="{TILE} {tone(current)}"
            aria-current={current ? 'true' : undefined}
            data-active={current ? 'true' : undefined}
            aria-label={tile.label}
            title={tile.label}
            data-testid="filmstrip-item"
            onclick={() => onSelect?.(tile.id)}
          >
            {@render thumb(tile)}
          </button>
        {/if}
      {/each}
      {#each { length: padEnd } as _, i (i)}
        <span
          class="block h-14 w-20 shrink-0"
          aria-hidden="true"
          data-testid="filmstrip-pad"
        ></span>
      {/each}
    </ScrollStrip>
  </div>
</div>
