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
  import { listProjectPages } from '$lib/projects/projectPages';
  import type { ProjectSummary } from '$lib/types_projects';

  let { imageId }: { imageId: string } = $props();
  let held = $state<HeldIn | null>(null);

  // The store's list is one served page, so the libraries are paged in once for this link.
  let libraries: Promise<ProjectSummary[]> | null = null;

  $effect(() => {
    const id = imageId;
    held = null;
    const ctrl = new AbortController();
    libraries ??= listProjectPages({ selectable: true });
    void libraries
      .then((all) => libraryOfImage(id, all, ctrl.signal))
      .then((found) => {
        if (!ctrl.signal.aborted) held = found;
      })
      .catch(() => {});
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
