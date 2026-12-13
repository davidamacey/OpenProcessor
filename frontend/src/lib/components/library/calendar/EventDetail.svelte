<script lang="ts">
  /**
   * One event or trip: its cover, when and where, the calendar entry that names it, its chapters
   * (the stretches it is made of) and the things its photos show. Everything on it is read from
   * the event the server answers. A person's note sits under the calendar entry; when the entry
   * has a description the server offers it as the note, and using it is one click with Undo.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import NoteBox from '$components/library/notes/NoteBox.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import EventPhotos from '$components/library/calendar/EventPhotos.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Event } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import {
    acceptMatch,
    createCalendarAlbum,
    getEvent,
    patchEvent,
    rejectMatch,
  } from '$lib/api_libraryCalendar';
  import { toastStore } from '$stores/toast.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import {
    EVENT_KIND_LABELS,
    MATCH_STATE_LABELS,
    formatSpan,
    wordsOf,
  } from './calendarLabels';
  import { backTo } from '$lib/projectPaths';

  interface Props {
    eventId: string;
  }
  let { eventId }: Props = $props();

  const back = backTo('/library/events');

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let event = $state.raw<Event | null>(null);
  let attempt = $state(0);

  /** Writes the note against the revision read; the answer is the event as it is now. */
  async function saveNote(text: string): Promise<boolean> {
    const before = event;
    if (!before) return false;
    event = await patchEvent(before.event_id, {
      note: text,
      expected_revision: before.revision,
    });
    return true;
  }

  let makingAlbum = $state(false);

  /** "Make an album" for the entry this event is matched with; a second ask answers the album
   *  that exists. */
  async function makeAlbum(entryId: string): Promise<void> {
    if (makingAlbum) return;
    makingAlbum = true;
    try {
      const album = await createCalendarAlbum({
        calendar_event_id: entryId,
        mode: 'sync',
      });
      toastStore.push({
        kind: 'success',
        text: `Album "${album.title}" made`,
        ttl_ms: 8000,
        action: {
          label: 'Open',
          run: () =>
            void goto(
              resolve(
                libraryHref(
                  `/library/smart-albums/${encodeURIComponent(album.smart_album_id)}`,
                ) as '/',
              ),
            ),
        },
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      makingAlbum = false;
    }
  }

  let deciding = $state<'accept' | 'reject' | null>(null);

  /** Answers the suggested match, then reads the event again so the page shows what the server
   *  now holds: the accepted state, or no match after a reject. */
  async function decide(matchId: string, accept: boolean): Promise<void> {
    if (deciding) return;
    deciding = accept ? 'accept' : 'reject';
    try {
      await (accept ? acceptMatch(matchId) : rejectMatch(matchId));
      event = await getEvent(eventId);
      toastStore.success(accept ? 'Match accepted' : 'Match rejected');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      deciding = null;
    }
  }

  let using = $state(false);

  async function useSuggestion(suggestion: string): Promise<void> {
    if (using) return;
    using = true;
    const previous = event?.note ?? '';
    try {
      await saveNote(suggestion);
      toastStore.push({
        kind: 'success',
        text: 'Note saved',
        ttl_ms: 8000,
        action: {
          label: 'Undo',
          run: () =>
            void saveNote(previous)
              .then(() => toastStore.success('Undone'))
              .catch((e) => toastStore.error(apiErrorText(e))),
        },
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      using = false;
    }
  }

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    status = 'loading';
    getEvent(eventId, ctrl.signal).then(
      (got) => {
        event = got;
        status = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        error = e;
        status = 'failed';
      },
    );
    return () => ctrl.abort();
  });
</script>

<PageShell data-testid="event-page">
  {#if status === 'loading'}
    <PageHeader title="Event" titleLoading {back} />
    <div data-testid="event-loading" class="flex flex-col gap-4">
      <Skeleton block class="aspect-[3/2] w-full max-w-sm" />
      <Skeleton lines={1} class="w-32" />
      <div
        class="grid grid-cols-2 gap-2 md:grid-cols-4"
        data-testid="event-loading-photos"
      >
        {#each [0, 1, 2, 3] as n (n)}
          <Skeleton block class="aspect-[4/3]" />
        {/each}
      </div>
      <Skeleton lines={1} class="w-32" />
      <Skeleton block class="h-24" />
    </div>
  {:else if status === 'failed' || !event}
    <PageHeader title="Event" {back} />
    <ErrorState title="This event did not load" {error} onretry={() => attempt++} />
  {:else}
    <PageHeader
      title={event.title}
      {back}
      description={`${formatSpan(event.start_local, event.end_local)}${event.place_label ? `, ${event.place_label}` : ''}`}
    >
      {#snippet meta()}
        <Badge>{wordsOf(EVENT_KIND_LABELS, event!.kind)}</Badge>
      {/snippet}
    </PageHeader>
    {#if event.cover_url}
      <CoveredPicture
        src={event.cover_url}
        boxes={event.redact}
        pending={event.redact_pending}
        class="mb-4 aspect-[3/2] w-full max-w-sm rounded-card bg-surface-2"
      />
    {/if}
    <Section
      title="Photos"
      description={`${plural(event.photo_count, 'photo')} in this event. Open one to look at it.`}
    >
      <EventPhotos {eventId} />
    </Section>

    {#if event.calendar_match}
      <Section
        title="Calendar entry"
        description="The calendar entry this event is matched with."
      >
        <Card>
          <p class="flex flex-wrap items-center gap-2 text-body text-fg-1">
            <Icon name="calendar" size={16} class="text-fg-2" />
            <span class="min-w-0 break-words">{event.calendar_match.summary}</span>
            <Badge
              tone={event.calendar_match.state === 'accepted' ? 'success' : 'neutral'}
            >
              {wordsOf(MATCH_STATE_LABELS, event.calendar_match.state)}
            </Badge>
          </p>
          <div
            class="mt-2 flex flex-wrap items-center gap-2"
            data-testid="event-match-acts"
          >
            <Button
              size="sm"
              variant="ghost"
              class="touch:min-h-11"
              icon="plus"
              loading={makingAlbum}
              data-testid="event-make-album"
              onclick={() => void makeAlbum(event!.calendar_match!.calendar_event_id)}
            >
              Make an album
            </Button>
            {#if event.calendar_match.state === 'suggested'}
              <Button
                size="sm"
                class="touch:min-h-11"
                loading={deciding === 'accept'}
                disabled={deciding !== null}
                data-testid="event-match-accept"
                onclick={() => void decide(event!.calendar_match!.match_id, true)}
              >
                Accept
              </Button>
              <Button
                size="sm"
                variant="ghost"
                class="touch:min-h-11"
                loading={deciding === 'reject'}
                disabled={deciding !== null}
                data-testid="event-match-reject"
                onclick={() => void decide(event!.calendar_match!.match_id, false)}
              >
                Reject
              </Button>
            {/if}
            <a
              class="btn-sm btn-ghost touch:min-h-11"
              href={resolve(libraryHref('/library/calendars') as '/')}
            >
              Review matches on Calendars
            </a>
          </div>
        </Card>
      </Section>
    {/if}

    <Section
      title="Your note"
      description="Only you see this. It is found when you search for its words."
    >
      <div class="flex flex-col gap-3" data-testid="event-note">
        {#if event.note_suggestion && event.note_suggestion !== event.note}
          <div
            class="flex flex-wrap items-start justify-between gap-2 rounded-card bg-surface-2 p-3"
            data-testid="note-suggestion"
          >
            <div class="min-w-0">
              <p class="text-meta font-medium text-fg-1">From the calendar entry</p>
              <p class="break-words text-body text-fg-2">{event.note_suggestion}</p>
            </div>
            <Button
              size="sm"
              class="touch:min-h-11"
              loading={using}
              data-testid="note-use-suggestion"
              onclick={() => void useSuggestion(event!.note_suggestion!)}
            >
              Use the entry's description
            </Button>
          </div>
        {/if}
        <NoteBox value={event.note ?? ''} onsave={saveNote} onreload={() => attempt++} />
      </div>
    </Section>

    {#if event.chapters.length > 1}
      <Section
        title="Chapters"
        description="The stretches of time this event is made of."
      >
        <ul class="flex flex-col" data-testid="event-chapters">
          {#each event.chapters as c (c.start_local)}
            <li
              class="flex flex-wrap items-center justify-between gap-2 border-b border-line py-2"
            >
              <span class="text-body text-fg-1">
                {formatSpan(c.start_local, c.end_local)}
              </span>
              <span class="text-meta text-fg-2 tabular-nums">
                {plural(c.photo_count, 'photo')}
              </span>
            </li>
          {/each}
        </ul>
      </Section>
    {/if}

    {#if event.meanings.length > 0}
      <Section
        title="Things in this event"
        description="What its photos show, best match first."
      >
        <ul class="flex flex-wrap gap-2" data-testid="event-things">
          {#each event.meanings as m (m.meaning_id)}
            <li><Badge>{m.label}</Badge></li>
          {/each}
        </ul>
      </Section>
    {/if}
  {/if}
</PageShell>
