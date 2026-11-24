<script lang="ts">
  /**
   * The size of a stack on a photo tile (the `tile.badge` mount point): a layers icon and the
   * served `stack_size`. A photo that is in no stack shows nothing. The served `stack` badge has
   * no icon of its own in the registry, so the tile does not draw it a second time.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { PhotoTile } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';

  let { photo }: { photo: PhotoTile } = $props();
  const size = $derived(photo.stack_size ?? 0);
  const title = $derived(`Stack of ${plural(size, 'photo')}`);
</script>

{#if size > 1}
  <span
    class="flex items-center gap-1 rounded-full bg-black/50 py-1 pr-2 pl-1 text-meta text-white tabular-nums"
    data-badge="stack"
    data-testid="stack-badge"
    {title}
  >
    <Icon name="layers-2" size={12} label={title} />
    {size}
  </span>
{/if}
