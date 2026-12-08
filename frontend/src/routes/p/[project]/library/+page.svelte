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
  import FilterChip from '$components/library/FilterChip.svelte';
  import FilterClearAll from '$components/library/FilterClearAll.svelte';
  import LibraryPhotoList from '$components/library/LibraryPhotoList.svelte';
  import ConnectPhoneEntry from '$lib/components/library/phones/ConnectPhoneEntry.svelte';
  import TodayCard from '$components/library/today/TodayCard.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
  import { filterTerms, termText } from '$lib/library/facets';
  import { filterOf, libraryHref, withFilter } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { projectHref } from '$lib/projectPaths';

  const filter = $derived(filterOf(page.url));
  const terms = $derived(filterTerms(filter, () => undefined));
  // A plate chip names its match with a served word.
  $effect(() => {
    if (filter.identity_text) void identityTextWords.ensure();
  });
  const go = (to: typeof filter): void =>
    void goto(resolve(withFilter(page.url, to) as '/'));
</script>

<LibraryPhotoList
  title="Photos"
  {filter}
  failedTitle="Your photos did not load"
  onclearfilters={terms.length > 0 ? () => go(NO_FILTER) : undefined}
>
  {#snippet top()}
    <TodayCard />
  {/snippet}
  {#snippet chips()}
    {#each terms as term (term.id)}
      {#if term.kind === 'class'}
        <ClassChip className={term.label} onremove={() => go(term.without)} />
      {:else}
        <FilterChip text={termText(term)} onremove={() => go(term.without)} />
      {/if}
    {/each}
    <FilterClearAll count={terms.length} onclear={() => go(NO_FILTER)} />
  {/snippet}
  {#snippet empty()}
    {#if terms.length > 0}
      <EmptyState
        icon="funnel"
        title="No photos match these filters"
        description="Take a filter out to see more photos."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}>
            Clear filters
          </a>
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
      <ConnectPhoneEntry />
    {/if}
  {/snippet}
</LibraryPhotoList>
