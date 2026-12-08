<script lang="ts">
  /**
   * Add photos to the album of a calendar entry: the photos of the entry's window that the album
   * does not hold (a utility photo, or one the person took out), as the server lists them, in the
   * shared picker. Choosing posts the ids and hands the album back.
   */
  import PhotoPickDialog from '$components/library/PhotoPickDialog.svelte';
  import type { SmartAlbum } from '$contracts/ts/libraryWire';
  import { addToSmartAlbum, getSmartAlbumCandidates } from '$lib/api_libraryCollections';

  interface Props {
    smartAlbumId: string;
    onclose: () => void;
    /** The photos were added: the ids and the album as the server now holds it. */
    onadded: (imageIds: string[], album: SmartAlbum) => void;
  }
  let { smartAlbumId, onclose, onadded }: Props = $props();
</script>

<PhotoPickDialog
  label="Add photos to this album"
  lead="Photos from the days of this entry that the album does not hold yet."
  empty="Every photo from these days is already in this album."
  read={(cursor, signal) => getSmartAlbumCandidates(smartAlbumId, cursor, signal)}
  add={async (ids) => onadded(ids, await addToSmartAlbum(smartAlbumId, ids))}
  {onclose}
/>
