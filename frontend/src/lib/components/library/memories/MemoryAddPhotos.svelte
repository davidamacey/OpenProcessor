<script lang="ts">
  /**
   * Add photos to a memory: the photos of its own period that it does not hold, as the server
   * lists them, in the shared picker. Choosing posts the ids and hands the memory back.
   */
  import PhotoPickDialog from '$components/library/PhotoPickDialog.svelte';
  import type { Memory } from '$contracts/ts/libraryWire';
  import { addMemoryPhotos, getMemoryCandidates } from '$lib/api_libraryMemories';

  interface Props {
    memoryId: string;
    onclose: () => void;
    /** The photos were added: the ids and the memory as the server now holds it. */
    onadded: (imageIds: string[], memory: Memory) => void;
  }
  let { memoryId, onclose, onadded }: Props = $props();
</script>

<PhotoPickDialog
  label="Add photos to this memory"
  lead="Photos from the days of this memory that it does not hold yet."
  empty="Every photo from these days is already in this memory."
  read={async (_cursor, signal) => ({
    photos: (await getMemoryCandidates(memoryId, signal)).photos,
    next_cursor: null,
  })}
  add={async (ids) => onadded(ids, await addMemoryPhotos(memoryId, ids))}
  {onclose}
/>
