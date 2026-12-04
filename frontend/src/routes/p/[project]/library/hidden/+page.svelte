<script lang="ts">
  /** Hidden: the photos kept out of Photos, albums and search until they are unhidden. */
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import { UNHIDE } from '$components/library/collections/collectionActs';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';

  const filter = { ...NO_FILTER, visibility: 'hidden' } as const;
</script>

<LibraryPhotoList
  title="Hidden"
  help="Hidden photos stay out of Photos and search."
  {filter}
  failedTitle="Your hidden photos did not load"
>
  {#snippet empty()}
    <EmptyState
      icon="eye-off"
      title="No hidden photos"
      description="Select photos in Photos and choose Hide to keep them out of sight. They wait here."
    >
      {#snippet action()}
        <LibraryHomeLink label="Open Photos" />
      {/snippet}
    </EmptyState>
  {/snippet}
  {#snippet selectionActs({ run, busy })}
    <Button
      icon="eye"
      disabled={busy}
      onclick={() => void run(UNHIDE)}
      data-testid="unhide"
    >
      Unhide
    </Button>
  {/snippet}
</LibraryPhotoList>
