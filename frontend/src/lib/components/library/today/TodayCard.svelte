<script lang="ts">
  /**
   * The library's first screen opens with today: up to three memories with the reason each is
   * shown, the day's photos from earlier years, the birthdays of the day, at most two album
   * suggestions and a line for a memory that is still collecting. Every sentence and count is the
   * server's. The card can be folded; the fold is kept for this tab.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import FeaturedStrip from '$components/library/memories/FeaturedStrip.svelte';
  import { periodText } from '$components/library/memories/memoryText';
  import { STAGE_DRAFT, STAGE_WORDS } from '$components/library/memories/memoryWords';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import TodayMemory from './TodayMemory.svelte';
  import { TodayStore } from './todayStore.svelte';

  const store = new TodayStore();
  const today = $derived(store.today);
  const empty = $derived(
    today !== null &&
      today.memories.length === 0 &&
      today.photos.length === 0 &&
      today.birthdays.length === 0 &&
      today.album_suggestions.length === 0 &&
      today.collecting === null,
  );

  // Nothing for today and no sentence served: the card leaves the screen.
  const silent = $derived(
    store.status === 'ready' && empty && (today?.empty_sentence ?? '') === '',
  );

  onMount(() => {
    void store.load();
    return () => store.close();
  });
</script>

{#if !silent}
  <section
    class="mb-6 rounded-card border border-line bg-surface-1 p-4"
    aria-labelledby="today-heading"
    data-testid="today-card"
  >
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 id="today-heading" class="text-title font-semibold text-fg-1">Today</h2>
      <Button
        size="sm"
        variant="ghost"
        icon={store.folded ? 'chevron-down' : 'chevron-up'}
        aria-expanded={!store.folded}
        aria-controls="today-body"
        class="max-md:min-h-11"
        onclick={() => store.toggleFold()}
        data-testid="today-fold">{store.folded ? 'Show today' : 'Hide today'}</Button
      >
    </div>

    <div id="today-body" class="mt-3" hidden={store.folded}>
      {#if store.status === 'loading'}
        <div class="grid gap-4 md:grid-cols-3" data-testid="today-loading">
          <Skeleton block class="h-16" />
          <Skeleton block class="h-16" />
          <Skeleton block class="h-16" />
        </div>
      {:else if store.status === 'failed'}
        <ErrorState
          title="Today did not load"
          error={store.error}
          onretry={() => void store.load()}
        />
      {:else if today && empty}
        <EmptyState icon="memories" title={today.empty_sentence ?? ''}>
          {#snippet action()}
            <a class="btn" href={resolve(libraryHref('/library/memories') as '/')}
              >Browse memories</a
            >
          {/snippet}
        </EmptyState>
      {:else if today}
        {#if today.memories.length > 0}
          <ul class="grid gap-3 md:grid-cols-3" data-testid="today-memories">
            {#each today.memories as item (item.memory.memory_id)}
              <li class="min-w-0">
                <TodayMemory {item} onopen={(id) => void store.opened(id)} />
              </li>
            {/each}
          </ul>
        {/if}

        {#if today.collecting}
          <p class="mt-3 text-body text-fg-2" data-testid="today-collecting">
            <Icon name="recent" size={14} class="mr-1 inline align-text-bottom" />
            <span class="font-medium text-fg-1">{STAGE_WORDS[STAGE_DRAFT]}:</span>
            <a
              class="underline"
              href={resolve(
                libraryHref(
                  `/library/memories/${encodeURIComponent(today.collecting.memory_id)}`,
                ) as '/',
              )}>{today.collecting.title}</a
            >
          </p>
        {/if}

        {#if today.photos.length > 0}
          <div class="mt-4"><FeaturedStrip photos={today.photos} /></div>
        {/if}

        {#if today.birthdays.length > 0}
          <ul class="mt-3 flex flex-col gap-1" data-testid="today-birthdays">
            {#each today.birthdays as b (b.person_id)}
              <li class="flex items-center gap-2 text-body text-fg-1">
                <Icon name="person" size={14} class="text-fg-3" />
                <a
                  class="underline"
                  href={resolve(
                    libraryHref(
                      `/library/people/${encodeURIComponent(b.person_id)}`,
                    ) as '/',
                  )}>{b.sentence}</a
                >
              </li>
            {/each}
          </ul>
        {/if}

        {#if today.album_suggestions.length > 0}
          <ul class="mt-4 flex flex-col gap-2" data-testid="today-albums">
            {#each today.album_suggestions as a (a.smart_album_id)}
              <li
                class="flex flex-wrap items-center justify-between gap-2 rounded-card bg-surface-2 p-3"
                data-testid="today-album"
              >
                <div class="min-w-0">
                  <p class="truncate text-body font-medium text-fg-1" title={a.title}>
                    {a.title}
                  </p>
                  <p class="text-meta text-fg-2 tabular-nums">
                    {periodText(a.start, a.end)}, {plural(a.photo_count, 'photo')}
                  </p>
                </div>
                <div class="flex gap-2">
                  <Button
                    class="max-md:min-h-11"
                    loading={store.answering.has(a.smart_album_id)}
                    onclick={() => void store.make(a.smart_album_id, a.title)}
                    data-testid="today-album-make">Make album</Button
                  >
                  <Button
                    variant="ghost"
                    class="max-md:min-h-11"
                    disabled={store.answering.has(a.smart_album_id)}
                    onclick={() => void store.notNow(a.smart_album_id, a.title)}
                    data-testid="today-album-later">Not now</Button
                  >
                </div>
              </li>
            {/each}
          </ul>
        {/if}
      {/if}
    </div>
  </section>
{/if}
