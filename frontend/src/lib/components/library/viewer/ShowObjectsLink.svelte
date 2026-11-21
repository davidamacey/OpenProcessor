<script lang="ts">
  /**
   * "Show objects": opens this photo's detections in the same project's workspace (Detections
   * view, image scope). Mounted by the viewer's info panel in its `actions` slot. A library has a
   * workspace too, its labels the detector's machine labels.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import { showObjectsHref } from '$lib/library/libraryLinks';
  import { projectsStore } from '$stores/projects.svelte';

  let { imageId }: { imageId: string } = $props();
  const slug = $derived(projectsStore.current?.slug);
</script>

{#if slug}
  <a
    class="btn min-h-11 sm:min-h-0"
    href={resolve(showObjectsHref(slug, imageId))}
    title="Open the objects found in this photo in the workspace"
    data-testid="show-objects"
  >
    <Icon name="workspace" size={16} />Show objects
  </a>
{/if}
