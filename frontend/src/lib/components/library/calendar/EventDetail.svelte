<script lang="ts">
  /**
   * One event or trip: its cover, when and where, the calendar entry that names it, its chapters
   * (the stretches it is made of) and the things its photos show. Everything on it is read from
   * the event the server answers.
   */
  import { resolve } from '$app/paths';
  import Badge from '$components/ui/Badge.svelte';
  import Card from '$components/ui/Card.svelte';
  import EventPhotos from '$components/library/calendar/EventPhotos.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Event } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { getEvent } from '$lib/api_libraryCalendar';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import {
    EVENT_KIND_LABELS,
    MATCH_STATE_LABELS,
    formatSpan,
    wordsOf,
  } from './calendarLabels';

  interface Props {
    eventId: string;
  }
  let { eventId }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let event = $state.raw<Event | null>(null);
  let attempt = $state(0);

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
  <p class="mb-2">
    <a
      class="btn-sm btn-ghost touch:min-h-11"
      href={resolve(libraryHref('/library/events') as '/')}
      data-testid="events-back"
    >
      <Icon name="arrow-left" size={14} />Events and trips
    </a>
  </p>
  {#if status === 'loading'}
    <div data-testid="event-loading" class="flex flex-col gap-4">
      <Skeleton lines={2} class="w-1/2" />
      <Skeleton block class="aspect-[16/7]" />
      <Skeleton lines={4} />
    </div>
  {:else if status === 'failed' || !event}
    <ErrorState title="This event did not load" {error} onretry={() => attempt++} />
  {:else}
    <PageHeader
      title={event.title}
      description={`${formatSpan(event.start_local, event.end_local)}${event.place_label ? `, ${event.place_label}` : ''}`}
    >
      {#snippet meta()}
        <Badge>{wordsOf(EVENT_KIND_LABELS, event!.kind)}</Badge>
      {/snippet}
    </PageHeader>
    {#if event.cover_url}
      <img
        src={resolveApiUrl(event.cover_url)}
        alt=""
        class="mb-4 aspect-[3/2] w-full max-w-sm rounded-card bg-surface-2 object-cover object-top"
        data-testid="event-cover"
      />
    {/if}
    <Section
      title="Photos"
      description={`${plural(event.photo_count, 'photo')} you can see in this event. Open one to look at it.`}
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
            <a
              class="btn-sm btn-ghost touch:min-h-11"
              href={resolve(libraryHref('/library/calendars') as '/')}
            >
              Review matches
            </a>
          </p>
        </Card>
      </Section>
    {/if}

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
