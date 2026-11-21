<script lang="ts">
  /** Recently added: the whole library with the newest additions first inside each month. */
  import { resolve } from '$app/paths';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { projectHref } from '$lib/projectPaths';
</script>

<LibraryPhotoList
  title="Recently added"
  help="Newest additions first, in the month they were taken."
  filter={NO_FILTER}
  order="added"
  failedTitle="Your recent photos did not load"
>
  {#snippet empty()}
    <EmptyState
      icon="recent"
      title="Nothing added yet"
      description="Photos you add to this library appear here as soon as they are in."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(projectHref('/ingest'))}>Add photos</a>
      {/snippet}
    </EmptyState>
  {/snippet}
</LibraryPhotoList>
