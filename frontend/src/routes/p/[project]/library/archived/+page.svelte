<script lang="ts">
  /** Archived: photos put away from Photos but kept. */
  import { resolve } from '$app/paths';
  import { UNARCHIVE } from '$components/library/collections/collectionActs';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';

  const filter = { ...NO_FILTER, visibility: 'archived' } as const;
</script>

<LibraryPhotoList
  title="Archived"
  help="Archived photos are out of Photos but not deleted."
  {filter}
  failedTitle="Your archived photos did not load"
>
  {#snippet empty()}
    <EmptyState
      icon="archived"
      title="No archived photos"
      description="Select photos in Photos and choose Archive to put them away without deleting them."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}>
          Go to Photos
        </a>
      {/snippet}
    </EmptyState>
  {/snippet}
  {#snippet selectionActs({ run, busy })}
    <Button
      icon="archived"
      disabled={busy}
      onclick={() => void run(UNARCHIVE)}
      data-testid="unarchive"
    >
      Unarchive
    </Button>
  {/snippet}
</LibraryPhotoList>
