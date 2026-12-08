<script lang="ts">
  /**
   * Why a memory was made and what it is about, as the server states them: its reasons as
   * sentences, a chip for each subject (a person, group, event, trip, holiday or place) and what
   * it was made from, label and value. A person, an event and a trip open their own page and a place
   * the server keyed opens its photos; a group, a holiday and a place with no key have no page, so
   * they are text.
   */
  import Chip from '$components/ui/Chip.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import type { MemoryAboutFact, ReasonItem } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { searchHref } from '$lib/library/searchUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';

  interface Props {
    why: string[];
    about: MemoryAboutFact[];
    reasons: ReasonItem[];
  }
  let { why, about, reasons }: Props = $props();

  const ICONS: Record<string, IconName> = {
    person: 'person',
    group: 'people',
    event: 'events',
    trip: 'trip',
    holiday: 'calendar',
    place: 'location',
  };

  /** The page a subject opens, or null where it has none. */
  function target(fact: MemoryAboutFact): string | null {
    if (fact.kind === 'person')
      return libraryHref(`/library/people/${encodeURIComponent(fact.id)}`);
    if (fact.kind === 'event' || fact.kind === 'trip')
      return libraryHref(`/library/events/${encodeURIComponent(fact.id)}`);
    if (fact.kind === 'place' && fact.place)
      return searchHref({ q: '', filter: { ...NO_FILTER, place: [fact.place] } });
    return null;
  }
</script>

{#if why.length > 0 || about.length > 0 || reasons.length > 0}
  <Section
    title="Why this memory"
    description="Why it was made, who and where it is about, and how many photos it holds."
  >
    <div class="flex flex-col gap-2" data-testid="memory-why">
      {#if why.length > 0}
        <ul class="flex flex-col gap-1 text-body text-fg-1">
          {#each why as sentence (sentence)}
            <li>{sentence}</li>
          {/each}
        </ul>
      {/if}
      {#if about.length > 0}
        <h3 id="memory-about-title" class="text-meta text-fg-2">About</h3>
        <ul
          class="flex flex-wrap items-center gap-1"
          aria-labelledby="memory-about-title"
          data-testid="memory-about"
        >
          {#each about as fact (fact.kind + fact.id)}
            {@const href = target(fact)}
            <li>
              <Chip icon={ICONS[fact.kind]} href={href ?? undefined}>
                {fact.label}
              </Chip>
            </li>
          {/each}
        </ul>
      {/if}
      {#if reasons.length > 0}
        <dl class="flex flex-col gap-2 text-body" data-testid="memory-reasons">
          {#each reasons as reason, i (i)}
            <div class="flex min-w-0 flex-wrap items-baseline gap-x-2">
              <dt class="text-meta text-fg-2">{reason.label}</dt>
              <dd class="min-w-0 text-fg-1 tabular-nums">{reason.value}</dd>
            </div>
          {/each}
        </dl>
      {/if}
    </div>
  </Section>
{/if}
