<script lang="ts">
  /**
   * Birthdays: the birthday entries of the year ahead, each with the person it belongs to, so a
   * person can say whose it is, change it or take the link away. One link covers every year of
   * the entry.
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import PersonPicker from '$components/library/people/PersonPicker.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarEntryRow } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getCalendarEvents, linkBirthdayPerson } from '$lib/api_libraryCalendar';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import { formatSpan } from './calendarLabels';

  /** The year ahead holds each yearly birthday once (the sync stores a year ahead). */
  const AHEAD_DAYS = 365;
  const isoDay = (date: Date): string =>
    [date.getFullYear(), date.getMonth() + 1, date.getDate()]
      .map((n) => String(n).padStart(2, '0'))
      .join('-');
  const today = new Date();
  const until = new Date(
    today.getFullYear(),
    today.getMonth(),
    today.getDate() + AHEAD_DAYS,
  );

  const entries = new CursorList<CalendarEntryRow>((cursor, signal) =>
    getCalendarEvents(
      { from: isoDay(today), to: isoDay(until), event_type: 'birthday', cursor },
      signal,
    ).then((res) => ({ ...res, items: res.events })),
  );
  onMount(() => {
    void entries.load();
    return () => entries.dispose();
  });

  let choosing = $state<CalendarEntryRow | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function link(entry: CalendarEntryRow, personId: string | null): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      await linkBirthdayPerson(entry.calendar_event_id, personId);
      choosing = null;
      void entries.load();
    } catch (e) {
      if (choosing) error = apiErrorText(e);
      else toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  function choose(entry: CalendarEntryRow): void {
    error = null;
    choosing = entry;
  }

  const who = (entry: CalendarEntryRow): string =>
    entry.person_id === null
      ? 'No person linked'
      : (entry.person_name ?? 'An unnamed person');
</script>

<Section
  title="Birthdays"
  description="Say whose birthday each entry is. The link covers every year of it."
>
  {#if entries.status === 'loading'}
    <Skeleton lines={3} />
  {:else if entries.status === 'failed'}
    <ErrorState
      title="Your birthdays did not load"
      error={entries.error}
      onretry={() => void entries.load()}
    />
  {:else if entries.items.length === 0}
    <p class="text-body text-fg-2" data-testid="birthdays-empty">
      No birthdays in the year ahead. They come from the calendars that are switched on.
    </p>
  {:else}
    <ul class="flex flex-col gap-2">
      {#each entries.items as entry (entry.calendar_event_id)}
        <li
          class="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-card border border-line bg-surface-1 px-4 py-2"
          data-testid="birthday-row"
        >
          <div class="min-w-0 grow basis-56">
            <p class="truncate text-body font-medium text-fg-1" title={entry.summary}>
              {entry.summary}
            </p>
            <p class="text-meta break-words text-fg-2">
              {formatSpan(entry.start, null)} · {who(entry)}
            </p>
          </div>
          <div class="flex flex-wrap gap-2">
            <Button
              size="sm"
              class="touch:min-h-11"
              data-testid="birthday-link"
              onclick={() => choose(entry)}
            >
              {entry.person_id === null ? 'Link a person' : 'Change person'}
            </Button>
            {#if entry.person_id !== null}
              <Button
                size="sm"
                variant="ghost"
                class="touch:min-h-11"
                disabled={busy}
                data-testid="birthday-unlink"
                onclick={() => void link(entry, null)}
              >
                Remove link
              </Button>
            {/if}
          </div>
        </li>
      {/each}
    </ul>
    {#if entries.nextCursor !== null}
      <InfiniteFooter
        shown={entries.items.length}
        total={entries.total}
        capped={entries.totalCapped}
        unknown={entries.totalUnknown}
        noun="birthdays"
        loading={entries.moreBusy}
        error={entries.moreError}
        onmore={() => entries.more()}
      />
    {/if}
  {/if}
</Section>

{#if choosing}
  {@const entry = choosing}
  <Modal
    label={`Whose birthday is ${entry.summary}?`}
    onclose={busy ? undefined : () => (choosing = null)}
    data-testid="birthday-dialog"
  >
    <h2 class="mb-3 text-title font-semibold break-words text-fg-1">
      Whose birthday is {entry.summary}?
    </h2>
    <PersonPicker
      exceptId={entry.person_id ?? ''}
      emptyText="No named person to choose. Name a person on the People screen first."
      onpick={(person) => void link(entry, person.person_id)}
    />
    {#if error}
      <p
        class="mt-3 text-body text-danger-text"
        role="alert"
        data-testid="birthday-error"
      >
        {error}
      </p>
    {/if}
    <div class="mt-3 flex justify-end">
      <Button onclick={() => (choosing = null)} disabled={busy}>Cancel</Button>
    </div>
  </Modal>
{/if}
