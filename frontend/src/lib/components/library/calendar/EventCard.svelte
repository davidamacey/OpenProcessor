<script lang="ts">
  /**
   * One event or trip in a grid: its cover, title, when and where, how many photos, and the
   * calendar entry that names it when one matches. The whole card opens the event.
   */
  import { resolve } from '$app/paths';
  import Badge from '$components/ui/Badge.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { EventCard } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import {
    EVENT_KIND_LABELS,
    MATCH_STATE_HELP,
    MATCH_STATE_LABELS,
    formatSpan,
    wordsOf,
  } from './calendarLabels';

  interface Props {
    event: EventCard;
  }
  let { event }: Props = $props();
</script>

<a
  href={resolve(
    libraryHref(`/library/events/${encodeURIComponent(event.event_id)}`) as '/',
  )}
  class="group flex min-w-0 flex-col gap-2 rounded-card focus-visible:outline-offset-2"
  data-testid="event-card"
>
  <div
    class="relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-surface-2"
  >
    {#if event.cover_url}
      <CoveredPicture
        src={event.cover_url}
        boxes={event.redact}
        pending={event.redact_pending}
        class="size-full transition duration-200 group-hover:scale-105"
      />
    {:else}
      <Icon
        name={event.kind === 'trip' ? 'trip' : 'events'}
        size={32}
        class="text-fg-3"
      />
    {/if}
    {#if event.kind === 'trip'}
      <span class="absolute top-2 left-2">
        <Badge>{wordsOf(EVENT_KIND_LABELS, event.kind)}</Badge>
      </span>
    {/if}
  </div>
  <div class="min-w-0">
    <p
      class="line-clamp-2 text-body font-medium break-words text-fg-1"
      title={event.title}
    >
      {event.title}
    </p>
    <p class="text-meta text-fg-2">{formatSpan(event.start_local, event.end_local)}</p>
    {#if event.place_label}
      <p class="truncate text-meta text-fg-3" title={event.place_label}>
        {event.place_label}
      </p>
    {/if}
    <p class="text-meta text-fg-2 tabular-nums">{plural(event.photo_count, 'photo')}</p>
    {#if event.calendar_match}
      <p
        class="mt-1 flex min-w-0 flex-wrap items-center gap-x-1 gap-y-0.5 text-meta text-fg-2"
        data-testid="event-card-match"
      >
        <Icon name="calendar" size={14} class="shrink-0" />
        <span class="min-w-0 truncate" title={event.calendar_match.summary}>
          {event.calendar_match.summary}
        </span>
        <span
          class="shrink-0 whitespace-nowrap"
          title={MATCH_STATE_HELP[event.calendar_match.state]}
        >
          <Badge tone={event.calendar_match.state === 'accepted' ? 'success' : 'neutral'}>
            {wordsOf(MATCH_STATE_LABELS, event.calendar_match.state)}
          </Badge>
        </span>
      </p>
    {/if}
  </div>
</a>
