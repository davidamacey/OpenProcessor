<script lang="ts">
  /**
   * Photos: today's card, then the library's timeline, newest month first (`LibraryPhotoList`).
   * The URL may narrow the timeline to object classes (`?class=`), shown as chips in the filter
   * bar.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ClassChip from '$components/library/ClassChip.svelte';
  import FilterClearAll from '$components/library/FilterClearAll.svelte';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import TodayCard from '$components/library/today/TodayCard.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { filterOf, libraryHref, withoutClass } from '$lib/library/libraryUrl';
  import { projectHref } from '$lib/projectPaths';

  const filter = $derived(filterOf(page.url));
</script>

<div class="px-4 pt-4 md:px-gutter"><TodayCard /></div>

<LibraryPhotoList title="Photos" {filter} failedTitle="Your photos did not load">
  {#snippet chips()}
    {#if filter.class_name}
      {#each filter.class_name as name (name)}
        <ClassChip
          className={name}
          onremove={() => void goto(resolve(withoutClass(page.url, name) as '/'))}
        />
      {/each}
      <FilterClearAll
        count={filter.class_name.length}
        onclear={() => void goto(resolve(libraryHref('/library') as '/'))}
      />
    {/if}
  {/snippet}
  {#snippet empty()}
    {#if filter.class_name}
      <EmptyState
        icon="funnel"
        title="No photos match these filters"
        description="Take a filter out to see more photos."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}
            >Clear filters</a
          >
        {/snippet}
      </EmptyState>
    {:else}
      <EmptyState
        icon="library"
        title="No photos yet"
        description="Photos you add to this library appear here, newest first."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(projectHref('/ingest'))}>Add photos</a>
        {/snippet}
      </EmptyState>
    {/if}
  {/snippet}
</LibraryPhotoList>
