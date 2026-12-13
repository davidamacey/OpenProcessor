<script lang="ts">
  /**
   * The matches between calendar entries and events, by where they stand (to review, accepted,
   * rejected). Each shows the entry beside the event with the server's reasons; accepting or
   * rejecting applies at once and the row leaves the list. Reasons, counts and order are served.
   */
  import { resolve } from '$app/paths';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Card from '$components/ui/Card.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarMatch } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import {
    acceptMatch,
    createCalendarAlbum,
    getMatches,
    rejectMatch,
  } from '$lib/api_libraryCalendar';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { toastStore } from '$stores/toast.svelte';
  import { MATCH_STATE_LABELS, formatSpan } from './calendarLabels';

  interface Props {
    /** Who decided a match, in the server's words by code (the accounts answer's labels). */
    decidedBy: Record<string, string>;
  }
  let { decidedBy }: Props = $props();

  const EMPTY: Record<string, { title: string; description: string }> = {
    suggested: {
      title: 'No matches to review',
      description:
        'When a calendar entry lines up with a day of photos, it shows up here for you to accept or reject.',
    },
    accepted: {
      title: 'No accepted matches yet',
      description: 'Matches you accept are listed here.',
    },
    rejected: {
      title: 'No rejected matches',
      description: 'Matches you reject are listed here, in case you change your mind.',
    },
  };

  let shown = $state('suggested');
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let matches = $state.raw<CalendarMatch[]>([]);
  let cursor = $state<string | null>(null);
  let paging = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  let total = $state({ count: 0, capped: false, unknown: true });
  let busy = $state<string | null>(null);

  async function load(more: boolean, signal?: AbortSignal): Promise<void> {
    if (more) {
      paging = true;
      moreError = null;
    } else status = 'loading';
    try {
      const page = await getMatches(
        { state: shown, cursor: more ? cursor : null },
        signal,
      );
      matches = more ? [...matches, ...page.matches] : page.matches;
      cursor = page.next_cursor;
      total = {
        count: page.total,
        capped: page.total_capped,
        unknown: page.total_unknown,
      };
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      if (more) moreError = e;
      else {
        error = e;
        status = 'failed';
      }
    } finally {
      paging = false;
    }
  }

  async function makeAlbum(row: CalendarMatch): Promise<void> {
    busy = row.match_id;
    try {
      const album = await createCalendarAlbum({
        calendar_event_id: row.calendar_event.calendar_event_id,
        mode: 'sync',
      });
      toastStore.success(`Album "${album.title}" made`);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = null;
    }
  }

  $effect(() => {
    void shown;
    const ctrl = new AbortController();
    void load(false, ctrl.signal);
    return () => ctrl.abort();
  });

  async function decide(row: CalendarMatch, accept: boolean): Promise<void> {
    busy = row.match_id;
    try {
      await (accept ? acceptMatch(row.match_id) : rejectMatch(row.match_id));
      matches = matches.filter((m) => m.match_id !== row.match_id);
      toastStore.success(accept ? 'Match accepted' : 'Match rejected');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = null;
    }
  }
</script>

<Section
  title="Calendar matches"
  description="Accept a match and the event can take the name of its calendar entry."
>
  {#snippet actions()}
    <Segmented
      label="Matches shown"
      size="sm"
      value={shown}
      onchange={(v) => (shown = v)}
      options={Object.entries(MATCH_STATE_LABELS).map(([value, label]) => ({
        value,
        label,
      }))}
    />
  {/snippet}
  <div data-testid="calendar-matches">
    {#if status === 'loading'}
      <div data-testid="matches-loading"><Skeleton lines={4} /></div>
    {:else if status === 'failed'}
      <ErrorState
        title="The matches did not load"
        {error}
        onretry={() => void load(false)}
      />
    {:else if matches.length === 0}
      <EmptyState
        icon="calendar"
        title={EMPTY[shown]?.title ?? 'No matches'}
        description={EMPTY[shown]?.description}
      />
    {:else}
      <ul class="flex flex-col gap-3">
        {#each matches as m (m.match_id)}
          <li data-testid="match-row">
            <Card>
              <div class="grid gap-4 md:grid-cols-2">
                <div class="min-w-0">
                  <p class="text-meta text-fg-3">Calendar entry</p>
                  <p
                    class="truncate text-body font-medium text-fg-1"
                    title={m.calendar_event.summary}
                  >
                    {m.calendar_event.summary}
                  </p>
                  <p class="text-meta text-fg-2">
                    {formatSpan(m.calendar_event.start, m.calendar_event.end)}
                  </p>
                  <p class="text-meta text-fg-3">{m.calendar_event.source_title}</p>
                  {#if m.decided_by && decidedBy[m.decided_by]}
                    <p class="mt-1" data-testid="match-decided-by">
                      <Badge tone={m.decided_by === 'auto' ? 'info' : 'neutral'}>
                        {decidedBy[m.decided_by]}
                      </Badge>
                    </p>
                  {/if}
                </div>
                <div class="min-w-0">
                  <p class="mb-1 text-meta text-fg-3">Event in your library</p>
                  <a
                    class="flex min-w-0 items-center gap-3 rounded-card"
                    href={resolve(
                      libraryHref(
                        `/library/events/${encodeURIComponent(m.library_event.event_id)}`,
                      ) as '/',
                    )}
                  >
                    <span
                      class="size-14 shrink-0 overflow-hidden rounded-control bg-surface-2"
                    >
                      {#if m.library_event.cover_url}
                        <CoveredPicture
                          src={m.library_event.cover_url}
                          boxes={m.library_event.redact}
                          pending={m.library_event.redact_pending}
                          class="size-full"
                        />
                      {/if}
                    </span>
                    <span class="min-w-0">
                      <span
                        class="block truncate text-body font-medium text-fg-1"
                        title={m.library_event.title}
                      >
                        {m.library_event.title}
                      </span>
                      <span class="block text-meta text-fg-2">
                        {formatSpan(
                          m.library_event.start_local,
                          m.library_event.end_local,
                        )}
                      </span>
                      <span class="block text-meta text-fg-3 tabular-nums">
                        {plural(m.library_event.photo_count, 'photo')}
                      </span>
                    </span>
                  </a>
                </div>
              </div>
              {#if m.reasons.length > 0}
                <ul class="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-meta text-fg-2">
                  {#each m.reasons as r (r.label)}
                    <li>
                      {r.label}: <span class="tabular-nums text-fg-1">{r.value}</span>
                    </li>
                  {/each}
                </ul>
              {/if}
              <div class="mt-3 flex flex-wrap justify-end gap-2">
                {#if shown !== 'rejected'}
                  <Button
                    size="sm"
                    variant="ghost"
                    class="touch:min-h-11"
                    icon="plus"
                    loading={busy === m.match_id}
                    data-testid="match-make-album"
                    onclick={() => void makeAlbum(m)}
                  >
                    Make an album
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    class="touch:min-h-11"
                    icon="x"
                    disabled={busy === m.match_id}
                    data-testid="match-reject"
                    onclick={() => void decide(m, false)}
                  >
                    Reject
                  </Button>
                {/if}
                {#if shown !== 'accepted'}
                  <Button
                    size="sm"
                    class="touch:min-h-11"
                    icon="check"
                    disabled={busy === m.match_id}
                    data-testid="match-accept"
                    onclick={() => void decide(m, true)}
                  >
                    Accept
                  </Button>
                {/if}
              </div>
            </Card>
          </li>
        {/each}
      </ul>
      {#if cursor}
        <InfiniteFooter
          shown={matches.length}
          total={total.count}
          capped={total.capped}
          unknown={total.unknown}
          noun="matches"
          loading={paging}
          error={moreError}
          testid="matches-more"
          onmore={() => load(true)}
        />
      {/if}
    {/if}
  </div>
</Section>
