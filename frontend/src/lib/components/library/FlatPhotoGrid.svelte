<script lang="ts">
  /**
   * A flat list of photos in the library's justified grid and tile, selected through a
   * `FlatPhotoList`. Search results and the photos of a thing are both drawn by it.
   */
  import PhotoTile from '$components/library/PhotoTile.svelte';
  import SearchGrid from '$components/library/search/SearchGrid.svelte';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import type { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';

  interface Props {
    photos: readonly Tile[];
    list: FlatPhotoList;
  }
  let { photos, list }: Props = $props();
</script>

<SearchGrid {photos}>
  {#snippet tile(photo, box)}
    <PhotoTile
      {photo}
      {box}
      month={list.scope}
      selected={list.has(photo)}
      selecting={!list.selection.empty}
      onpress={(e) => list.press(photo, e)}
      oncheck={() => list.check(photo)}
    />
  {/snippet}
</SearchGrid>
