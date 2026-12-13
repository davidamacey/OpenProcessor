<script lang="ts">
  /**
   * Albums suggested from calendar entries that line up with photos. Each shows the entry, its
   * dates, the photo count and a cover; "Make album" keeps it, "Not now" dismisses it for good.
   * The list, the counts and the order are the server's; answering a suggestion removes its row.
   */
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarAlbumCard } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getCalendarAlbums } from '$lib/api_libraryCalendar';
  import { dismissCalendarAlbum, saveCalendarAlbum } from '$lib/api_libraryToday';
  import { pluralOrUnknown } from '$lib/format/count';
  import { toastStore } from '$stores/toast.svelte';
  import { formatSpan } from './calendarLabels';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let albums = $state.raw<CalendarAlbumCard[]>([]);
  let cursor = $state<string | null>(null);
  let total = $state({ count: 0, capped: false, unknown: true });
  let more = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  const answering = new SvelteSet<string>();

  async function load(next: boolean, signal?: AbortSignal): Promise<void> {
    if (next) {
      more = true;
      moreError = null;
    } else status = 'loading';
    try {
      const page = await getCalendarAlbums(next ? cursor : null, signal);
      albums = next ? [...albums, ...page.albums] : page.albums;
      cursor = page.next_cursor;
      total = {
        count: page.total,
        capped: page.total_capped,
        unknown: page.total_unknown,
      };
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      if (next) moreError = e;
      else {
        error = e;
        status = 'failed';
      }
    } finally {
      more = false;
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(false, ctrl.signal);
    return () => ctrl.abort();
  });

  async function answer(
    album: CalendarAlbumCard,
    send: (id: string) => Promise<unknown>,
    said: string,
  ): Promise<void> {
    if (answering.has(album.smart_album_id)) return;
    answering.add(album.smart_album_id);
    try {
      await send(album.smart_album_id);
      albums = albums.filter((a) => a.smart_album_id !== album.smart_album_id);
      toastStore.success(said);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      answering.delete(album.smart_album_id);
    }
  }

  const dates = (a: CalendarAlbumCard): string =>
    a.calendar_event ? formatSpan(a.calendar_event.start, a.calendar_event.end) : '';
</script>

<Section
  title="Album suggestions"
  description="Calendar entries that line up with your photos. An album you make keeps filling as photos arrive."
>
  <div data-testid="album-suggestions">
    {#if status === 'loading'}
      <ul class="flex flex-col gap-2" data-testid="suggestions-loading">
        {#each [0, 1, 2] as n (n)}
          <li
            class="flex items-center gap-3 rounded-card bg-surface-2 p-3"
            data-testid="suggestions-loading-row"
          >
            <Skeleton block class="size-14 shrink-0" />
            <Skeleton lines={3} class="min-w-0 flex-1" />
            <Skeleton block class="h-8 w-28 shrink-0" />
          </li>
        {/each}
      </ul>
    {:else if status === 'failed'}
      <ErrorState
        title="The album suggestions did not load"
        {error}
        onretry={() => void load(false)}
      />
    {:else if albums.length === 0}
      <EmptyState
        icon="calendar"
        title="No album suggestions"
        description="When a calendar entry lines up with a day of photos, an album for it is suggested here."
      />
    {:else}
      <ul class="flex flex-col gap-2">
        {#each albums as a (a.smart_album_id)}
          <li
            class="flex flex-wrap items-center gap-3 rounded-card bg-surface-2 p-3"
            data-testid="suggestion-row"
          >
            <span class="size-14 shrink-0 overflow-hidden rounded-control bg-surface-1">
              {#if a.cover_url}
                <CoveredPicture
                  src={a.cover_url}
                  boxes={a.redact}
                  pending={a.redact_pending}
                  class="size-full"
                />
              {/if}
            </span>
            <div class="min-w-0 grow basis-48">
              <p class="truncate text-body font-medium text-fg-1" title={a.title}>
                {a.title}
              </p>
              <p class="text-meta text-fg-2">{dates(a)}</p>
              <p class="text-meta text-fg-3 tabular-nums">
                {pluralOrUnknown(
                  a.photo_count,
                  a.photo_count_capped,
                  a.count_unknown,
                  'photo',
                )}
              </p>
            </div>
            <div class="flex gap-2">
              <Button
                size="sm"
                class="touch:min-h-11"
                icon="plus"
                loading={answering.has(a.smart_album_id)}
                data-testid="suggestion-make"
                onclick={() =>
                  void answer(a, saveCalendarAlbum, `Album "${a.title}" made`)}
              >
                Make album
              </Button>
              <Button
                variant="ghost"
                size="sm"
                class="touch:min-h-11"
                disabled={answering.has(a.smart_album_id)}
                data-testid="suggestion-later"
                onclick={() =>
                  void answer(
                    a,
                    dismissCalendarAlbum,
                    `"${a.title}" will not be suggested`,
                  )}
              >
                Not now
              </Button>
            </div>
          </li>
        {/each}
      </ul>
      {#if cursor}
        <InfiniteFooter
          shown={albums.length}
          total={total.count}
          capped={total.capped}
          unknown={total.unknown}
          noun="album suggestions"
          loading={more}
          error={moreError}
          testid="suggestions-more"
          onmore={() => load(true)}
        />
      {/if}
    {/if}
  </div>
</Section>
