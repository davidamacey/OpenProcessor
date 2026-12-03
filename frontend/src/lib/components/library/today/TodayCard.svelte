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
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarAlbumCard } from '$contracts/ts/libraryWire';
  import { pluralOrUnknown } from '$lib/format/count';
  import { libraryHref } from '$lib/library/libraryUrl';
  import TodayMemory from './TodayMemory.svelte';
  import { TodayStore } from './todayStore.svelte';

  const store = new TodayStore();
  const today = $derived(store.today);
  const empty = $derived(
    today !== null &&
      today.memories.length === 0 &&
      today.featured.length === 0 &&
      today.birthdays.length === 0 &&
      today.album_suggestions.length === 0 &&
      today.collecting === null,
  );

  // Nothing for today: the card leaves the screen.
  const silent = $derived(store.status === 'ready' && empty);

  /** "12 June to 14 June, 30 photos" for a suggested album, or the count alone. */
  function albumDetail(a: CalendarAlbumCard): string {
    const count = pluralOrUnknown(
      a.photo_count,
      a.photo_count_capped,
      a.count_unknown,
      'photo',
    );
    const ev = a.calendar_event;
    return ev
      ? `${periodText(ev.start.slice(0, 10), (ev.end ?? ev.start).slice(0, 10))}, ${count}`
      : count;
  }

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
        class="touch:min-h-11"
        onclick={() => store.toggleFold()}
        data-testid="today-fold"
      >
        {store.folded ? 'Show today' : 'Hide today'}
      </Button>
    </div>

    <div id="today-body" class="mt-3" hidden={store.folded}>
      {#if store.status === 'loading'}
        <div data-testid="today-loading">
          <div class="auto-grid [--grid-min:20rem]">
            {#each [0, 1, 2] as n (n)}
              <div class="flex items-center gap-3" data-testid="today-loading-memory">
                <Skeleton block class="size-16 shrink-0" />
                <Skeleton lines={2} class="min-w-0 flex-1" />
              </div>
            {/each}
          </div>
          <div class="mt-4 flex flex-col gap-2" data-testid="today-loading-strip">
            <Skeleton lines={1} class="w-40" />
            <div class="flex gap-3">
              {#each [0, 1, 2] as n (n)}
                <Skeleton block class="h-32 w-40 shrink-0" />
              {/each}
            </div>
          </div>
        </div>
      {:else if store.status === 'failed'}
        <ErrorState
          title="Today did not load"
          error={store.error}
          onretry={() => void store.load()}
        />
      {:else if today}
        {#if today.memories.length > 0}
          <ul class="auto-grid [--grid-min:20rem]" data-testid="today-memories">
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
              )}
            >
              {today.collecting.title}
            </a>
          </p>
        {/if}

        {#if today.featured.length > 0}
          <div class="mt-4"><FeaturedStrip photos={today.featured} /></div>
        {/if}

        {#if today.birthdays.length > 0}
          <ul class="mt-3 flex flex-col gap-1" data-testid="today-birthdays">
            {#each today.birthdays as b (b.person_id)}
              <li class="flex items-center gap-2 text-body text-fg-1">
                <Icon name="person" size={14} class="text-fg-3" />
                <a
                  class="inline-flex min-h-6 touch:min-h-11 items-center underline"
                  href={resolve(
                    libraryHref(
                      `/library/people/${encodeURIComponent(b.person_id)}`,
                    ) as '/',
                  )}
                >
                  {b.label}
                </a>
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
                    {albumDetail(a)}
                  </p>
                </div>
                <div class="flex gap-2">
                  <Button
                    class="touch:min-h-11"
                    aria-label={`Make album ${a.title}`}
                    loading={store.answering.has(a.smart_album_id)}
                    onclick={() => void store.make(a.smart_album_id, a.title)}
                    data-testid="today-album-make"
                  >
                    Make album
                  </Button>
                  <Button
                    variant="ghost"
                    class="touch:min-h-11"
                    aria-label={`Not now: ${a.title}`}
                    disabled={store.answering.has(a.smart_album_id)}
                    onclick={() => void store.notNow(a.smart_album_id, a.title)}
                    data-testid="today-album-later"
                  >
                    Not now
                  </Button>
                </div>
              </li>
            {/each}
          </ul>
        {/if}
      {/if}
    </div>
  </section>
{/if}
