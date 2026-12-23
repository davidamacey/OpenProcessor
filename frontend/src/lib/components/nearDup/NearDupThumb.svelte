<!--
  One group member's picture: the served `thumbnail_url` (an image thumbnail
  at the image level, a crop thumbnail at the item level). The wire serves none (`null`) for a
  member no longer in the library: the tile then says so and no url is built from its id.
  `fill` is the compare tile's picture: the whole frame, as wide as its tile.
-->
<script lang="ts">
  import { retryThumb } from '$lib/actions/retryThumb';
  import { resolveApiUrl } from '$lib/api';

  let {
    url,
    label,
    size = 'md',
  }: {
    url: string | null;
    label: string;
    size?: 'sm' | 'md' | 'fill';
  } = $props();

  let failed = $state(false);
  const BOX = {
    sm: 'h-16 w-16 shrink-0 object-cover',
    md: 'h-28 w-28 shrink-0 object-cover',
    fill: 'aspect-[4/3] w-full object-contain',
  } as const;
  const box = $derived(BOX[size]);
</script>

{#if url !== null && !failed}
  <img
    src={resolveApiUrl(url)}
    alt={label}
    loading="lazy"
    {@attach retryThumb(() => (failed = true))}
    class="{box} rounded border border-line bg-surface-2"
    data-testid="near-dup-thumb"
  />
{:else}
  <div
    class="{box} flex items-center justify-center rounded border border-line bg-surface-1 text-center text-caption text-fg-3"
    data-testid="near-dup-thumb-missing"
  >
    no preview
  </div>
{/if}
