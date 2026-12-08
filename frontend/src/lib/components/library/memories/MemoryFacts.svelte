<script lang="ts">
  /**
   * The facts a year or month memory states about itself, as the server labels and counts them.
   * A person or a place value links to its own screen; the rest is text.
   */
  import { resolve } from '$app/paths';
  import Section from '$components/ui/Section.svelte';
  import type { FactItem } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { searchHref } from '$lib/library/searchUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';

  interface Props {
    facts: FactItem[];
  }
  let { facts }: Props = $props();

  /** A number is formatted here; a string is already the served sentence. */
  function shown(fact: FactItem): string {
    return typeof fact.value === 'number' ? fact.value.toLocaleString('en') : fact.value;
  }

  function target(fact: FactItem): string | null {
    if (fact.ref_kind === 'person' && fact.ref_id)
      return libraryHref(`/library/people/${encodeURIComponent(fact.ref_id)}`);
    if (fact.ref_kind === 'place' && fact.ref_id)
      return searchHref({ q: '', filter: { ...NO_FILTER, place: [fact.ref_id] } });
    return null;
  }
</script>

{#if facts.length > 0}
  <Section title="Facts">
    <dl
      class="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1"
      data-testid="memory-facts"
    >
      {#each facts as fact (fact.key + fact.value)}
        {@const href = target(fact)}
        <dt class="text-meta text-fg-2">{fact.label}</dt>
        <dd class="min-w-0 text-body text-fg-1 tabular-nums">
          {#if href}
            <a
              class="underline"
              href={resolve(href as '/')}
              data-testid="memory-fact-link"
            >
              {shown(fact)}
            </a>
          {:else}
            {shown(fact)}
          {/if}
        </dd>
      {/each}
    </dl>
  </Section>
{/if}
