<script lang="ts">
  /** Videos: the library's videos, newest month first, each tile with its poster and length. */
  import { resolve } from '$app/paths';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { VIDEOS_ONLY } from '$lib/library/libraryUrl';
  import { projectHref } from '$lib/projectPaths';
</script>

<LibraryPhotoList
  title="Videos"
  help="Grouped by the month each video was taken. Press a video to play it."
  filter={VIDEOS_ONLY}
  failedTitle="Your videos did not load"
  noun="video"
>
  {#snippet empty()}
    <EmptyState
      icon="video"
      title="No videos yet"
      description="Videos you add to this library appear here as soon as they are in."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(projectHref('/ingest'))}>Add videos</a>
      {/snippet}
    </EmptyState>
  {/snippet}
</LibraryPhotoList>
