<script lang="ts" module>
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import { projectsStore } from '$stores/projects.svelte';

  /** The link has something to open: a bound project and an item with objects. */
  export const showsObjects = (photo: PhotoDetail): boolean =>
    !!projectsStore.current?.slug && photo.objects.length > 0;
</script>

<script lang="ts">
  /**
   * "Show objects": opens this photo's or video's detections in the same project's workspace
   * (Detections view, image scope). Mounted by the viewer's info panel in its `actions` slot; the
   * panel draws it only when `showsObjects` says there are objects to open. A library has a
   * workspace too, its labels the detector's machine labels.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import { showObjectsHref } from '$lib/library/libraryLinks';
  import { mediaNoun } from '$lib/library/mediaKind';

  let { photo }: { photo: PhotoDetail } = $props();
  const slug = $derived(projectsStore.current?.slug ?? '');
</script>

<a
  class="btn min-h-11 sm:min-h-0"
  href={resolve(showObjectsHref(slug, photo.image_id))}
  title="Open the objects found in this {mediaNoun(photo)} in the workspace"
  data-testid="show-objects"
>
  <Icon name="workspace" size={16} />Show objects
</a>
