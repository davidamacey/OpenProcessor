<script lang="ts">
  /**
   * A flat list of photos in the library's justified grid and tile, selected through a
   * `FlatPhotoList`. Search results and the photos of a thing, an event or the locked folder are
   * all drawn by it: the timeline's justified rows (`timelineLayout.ts`), best match or newest
   * first, of which only the rows near the screen are in the page (`VirtualList`). Every tile is
   * the timeline's own, with its selection and badges.
   */
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { justifiedPack } from '$lib/library/justifiedPack';
  import type { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { TILE_GAP } from '$lib/library/timelineLayout';
  import type { Pager } from '$lib/pager.svelte';

  interface Props {
    pager: Pager<Tile>;
    list: FlatPhotoList;
    /** The feed's accessible name. */
    label?: string;
  }
  let { pager, list, label = 'Photos' }: Props = $props();

  const pack = justifiedPack<Tile>((p) => p.aspect);
  let grid = $state<VirtualList<Tile>>();

  /** Scrolls so that the photo `imageId` is on screen, mounting its row. */
  export function reveal(imageId: string): void {
    const index = pager.items.findIndex((p) => p.image_id === imageId);
    if (index >= 0) grid?.scrollToItem(index, 'center');
  }
</script>

<VirtualList
  bind:this={grid}
  items={pager.items}
  itemKey={(p) => p.image_id}
  {pack}
  rowGap={TILE_GAP}
  {label}
  total={pager.total}
  capped={pager.totalCapped}
  unknown={pager.totalUnknown}
  busy={pager.loadingMore}
  kept={pager}
  testid="search-grid"
>
  {#snippet item(photo, _index, box)}
    <PhotoTile
      {photo}
      box={box!}
      month={list.scope}
      selected={list.has(photo)}
      selecting={!list.selection.empty}
      onpress={(e) => list.press(photo, e)}
      oncheck={() => list.check(photo)}
    />
  {/snippet}
</VirtualList>
