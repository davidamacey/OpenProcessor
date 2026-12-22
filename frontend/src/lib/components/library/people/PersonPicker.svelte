<script lang="ts">
  /**
   * A person to pick: the named people, most photos first, read page by page, narrowed by the
   * server to the names that have the typed words. A press picks one; `exceptId` is not offered.
   */
  import { onMount } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PersonCard } from '$contracts/ts/libraryWire';
  import { getPeople, PEOPLE_PAGE_LIMIT } from '$lib/api_libraryPeople';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { plural } from '$lib/format/plural';

  interface Props {
    /** A person not offered: the one faces leave, or the one already chosen. */
    exceptId: string;
    /** What it says when there is nobody to offer. */
    emptyText?: string;
    onpick: (person: PersonCard) => void;
  }
  let {
    exceptId,
    emptyText = 'No other named person yet. Name a person first, then move faces to them.',
    onpick,
  }: Props = $props();

  const QUERY_PAUSE_MS = 250;
  let typed = $state('');
  // The words the list on screen was asked for.
  let asked = $state('');
  let pause: ReturnType<typeof setTimeout> | null = null;

  const people = new CursorList<PersonCard>((cursor, signal) =>
    getPeople(
      {
        include_hidden: false,
        named: true,
        q: asked || null,
        sort: 'photos',
        cursor,
        limit: PEOPLE_PAGE_LIMIT,
      },
      signal,
    ).then((res) => ({ ...res, items: res.people })),
  );
  onMount(() => {
    void people.load();
    return () => {
      if (pause !== null) clearTimeout(pause);
      people.dispose();
    };
  });

  /** Asks for the typed words after a pause in typing, at once when they are cleared. */
  function search(): void {
    if (pause !== null) clearTimeout(pause);
    const words = typed.trim();
    const ask = (): void => {
      asked = words;
      void people.load(true);
    };
    pause = null;
    if (words === '') ask();
    else pause = setTimeout(ask, QUERY_PAUSE_MS);
  }
  const others = $derived(people.items.filter((p) => p.person_id !== exceptId));
</script>

<div data-testid="person-picker">
  <label class="mb-2 block text-body">
    <span class="mb-1 block text-meta text-fg-2">Search people</span>
    <input
      class="input w-full touch:min-h-11"
      type="search"
      maxlength="80"
      autocomplete="off"
      bind:value={typed}
      oninput={search}
      data-testid="picker-search"
    />
  </label>
  {#if people.status === 'loading'}
    <Skeleton lines={4} />
  {:else if people.status === 'failed'}
    <ErrorState
      title="The people did not load"
      error={people.error}
      onretry={() => void people.load()}
    />
  {:else if others.length === 0 && people.nextCursor === null}
    <p class="text-body text-fg-2" data-testid="picker-empty">
      {asked ? `No person matches "${asked}".` : emptyText}
    </p>
  {:else}
    <ul class="flex max-h-72 flex-col gap-1 overflow-y-auto" aria-label="People">
      {#each others as p (p.person_id)}
        <li>
          <button
            type="button"
            class="flex min-h-11 w-full items-center gap-3 rounded-control border border-line px-2 py-1 text-left hover:bg-surface-2 focus-visible:outline-2 focus-visible:outline-accent"
            data-testid="picker-person"
            data-person-id={p.person_id}
            onclick={() => onpick(p)}
          >
            <FaceImage url={p.cover_url} class="size-10 shrink-0 rounded-full" />
            <span
              class="min-w-0 flex-1 truncate text-body text-fg-1"
              title={p.name ?? ''}
            >
              {p.name}
            </span>
            <span class="text-meta text-fg-2 tabular-nums">
              {plural(p.photo_count, 'photo')}
            </span>
          </button>
        </li>
      {/each}
      {#if people.nextCursor !== null}
        <li>
          <InfiniteFooter
            compact
            shown={people.items.length}
            total={people.total}
            capped={people.totalCapped}
            unknown={people.totalUnknown}
            noun="people"
            loading={people.moreBusy}
            error={people.moreError}
            onmore={() => people.more()}
          />
        </li>
      {/if}
    </ul>
  {/if}
</div>
