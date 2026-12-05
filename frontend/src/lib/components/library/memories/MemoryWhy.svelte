<script lang="ts">
  /**
   * Why a memory was made and what it is about, as the server states them: its reasons as
   * sentences, then a chip for each subject (a person, group, event, trip, holiday or place). A
   * person, an event and a trip open their own page; a group, a holiday and a place have no page
   * of their own, so they are text.
   */
  import Chip from '$components/ui/Chip.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import type { MemoryAboutFact } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    why: string[];
    about: MemoryAboutFact[];
  }
  let { why, about }: Props = $props();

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
    return null;
  }
</script>

{#if why.length > 0 || about.length > 0}
  <Section title="Why this memory">
    <div class="flex flex-col gap-2" data-testid="memory-why">
      {#if why.length > 0}
        <ul class="flex flex-col gap-1 text-body text-fg-1">
          {#each why as sentence (sentence)}
            <li>{sentence}</li>
          {/each}
        </ul>
      {/if}
      {#if about.length > 0}
        <ul class="flex flex-wrap items-center gap-1" data-testid="memory-about">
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
    </div>
  </Section>
{/if}
