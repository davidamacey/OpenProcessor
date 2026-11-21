<script lang="ts">
  /**
   * The report's headline numbers, each with a line saying what it counts. The numbers are the
   * served ones; a file with no time or no readable tags is a thing to look at, so those two
   * carry a warning tone when they are above zero.
   */
  import Card from '$components/ui/Card.svelte';
  import type { MetadataReport } from '$contracts/ts/libraryWire';
  import { formatCount } from '$lib/format/count';

  let { report }: { report: MetadataReport } = $props();

  const stats = $derived([
    {
      id: 'undated',
      label: 'Files with no capture time',
      value: report.undated,
      help: 'They sit at the end of the timeline until you give them a date.',
      warn: report.undated > 0,
    },
    {
      id: 'unreadable',
      label: 'Files that could not be read',
      value: report.unreadable,
      help: 'The file is damaged or in a format that is not supported.',
      warn: report.unreadable > 0,
    },
    {
      id: 'with-location',
      label: 'Files with a location',
      value: report.with_location,
      help: 'They appear on the map.',
      warn: false,
    },
    {
      id: 'tracks',
      label: 'Tracks',
      value: report.tracks,
      help: 'Recorded routes, such as a walk or a drive.',
      warn: false,
    },
  ]);
</script>

<ul
  class="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4"
  data-testid="report-stats"
>
  {#each stats as s (s.id)}
    <li>
      <Card class="h-full" data-testid="report-stat-{s.id}">
        <p class="text-meta text-fg-2">{s.label}</p>
        <p
          class="mt-1 text-h1 font-semibold tabular-nums {s.warn
            ? 'text-warn-text'
            : 'text-fg-1'}"
        >
          {formatCount(s.value)}
        </p>
        <p class="mt-1 text-meta text-fg-3">{s.help}</p>
      </Card>
    </li>
  {/each}
</ul>
