<script lang="ts">
  /**
   * Who a person is with, as the library's graph serves it: the people often with them and the
   * groups of people who show up together over the years. Each person is a chip that opens their
   * page. A group has no name; it is its other members. The rows are the server's (top few,
   * strongest first, nobody the library's rules keep out); nothing shows until the nightly build
   * has found someone.
   */
  import Chip from '$components/ui/Chip.svelte';
  import type { GroupFact, PersonRelationFact } from '$contracts/ts/libraryWire';
  import { formatDay } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    /** The person of the page: their own name is left out of the groups. */
    personId: string;
    name: string | null;
    oftenWith: PersonRelationFact[];
    groups: GroupFact[];
  }
  let { personId, name, oftenWith, groups }: Props = $props();

  const UNNAMED = 'Unnamed person';
  const NAME_THEM = 'No name yet. Open their page to name them';

  function pageOf(id: string): string {
    return libraryHref(`/library/people/${encodeURIComponent(id)}`);
  }

  const others = (g: GroupFact) => g.members.filter((m) => m.person_id !== personId);
</script>

{#if oftenWith.length > 0 || groups.length > 0}
  <section
    class="mb-4 flex flex-col gap-2 px-4 md:px-gutter"
    aria-label="Who {name ?? UNNAMED} is with"
    data-testid="person-relations"
  >
    {#if oftenWith.length > 0}
      <div class="flex flex-wrap items-center gap-2" data-testid="person-often-with">
        <h2 class="text-meta font-semibold text-fg-2">Often with</h2>
        <ul class="flex flex-wrap items-center gap-1">
          {#each oftenWith as other (other.person_id)}
            <li>
              <Chip
                icon="person"
                href={pageOf(other.person_id)}
                title={other.name === null
                  ? NAME_THEM
                  : other.last_date
                    ? `Last together ${formatDay(other.last_date)}`
                    : undefined}
              >
                {other.name ?? UNNAMED}
                <span class="tabular-nums text-fg-2">{plural(other.n_days, 'day')}</span>
              </Chip>
            </li>
          {/each}
        </ul>
      </div>
    {/if}
    {#if groups.length > 0}
      <div class="flex flex-wrap items-start gap-2" data-testid="person-groups">
        <h2 class="py-0.5 text-meta font-semibold text-fg-2">Groups</h2>
        <ul class="flex min-w-0 flex-col gap-2">
          {#each groups as group (group.group_id)}
            <li
              class="flex flex-wrap items-center gap-1 rounded-card border border-line px-2 py-1"
              data-testid="person-group"
            >
              {#each others(group) as member (member.person_id)}
                <Chip
                  icon="person"
                  href={pageOf(member.person_id)}
                  title={member.name === null ? NAME_THEM : undefined}
                >
                  {member.name ?? UNNAMED}
                </Chip>
              {/each}
              <span class="ml-1 text-meta tabular-nums text-fg-2">
                {plural(group.n_days, 'day')} together
              </span>
            </li>
          {/each}
        </ul>
      </div>
    {/if}
  </section>
{/if}
