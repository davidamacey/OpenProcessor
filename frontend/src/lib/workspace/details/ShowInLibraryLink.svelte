<script lang="ts">
  /**
   * "Show in library": opens this image's photo in a library that holds it. Which library holds
   * it is each library's `by_content` answer; the link is absent until one says so.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import {
    libraryOfImage,
    showInLibraryHref,
    type HeldIn,
  } from '$lib/library/libraryLinks';
  import { projectsStore } from '$stores/projects.svelte';

  let { imageId }: { imageId: string } = $props();
  let held = $state<HeldIn | null>(null);

  $effect(() => {
    const id = imageId;
    const libraries = projectsStore.list;
    held = null;
    const ctrl = new AbortController();
    void libraryOfImage(id, libraries, ctrl.signal).then((found) => {
      if (!ctrl.signal.aborted) held = found;
    });
    return () => ctrl.abort();
  });
</script>

{#if held}
  <a
    class="btn"
    href={resolve(showInLibraryHref(held.slug, held.imageId))}
    title="Open this photo in your photo library"
    data-testid="show-in-library"
  >
    <Icon name="library" size={16} />Show in library
  </a>
{/if}
