<script lang="ts">
  /**
   * One row per camera: how many photos and videos, the dates it covers, where its times came
   * from and which UTC offsets were found (a camera clock set to the wrong zone shows here).
   */
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { CameraRow } from '$contracts/ts/libraryWire';
  import { formatCount } from '$lib/format/count';
  import { formatDateOnly } from '$lib/format/date';
  import { middleTruncate } from '$lib/format/middleTruncate';
  import { formatLocalTime } from '$lib/library/metadataFormat';
  import { breakdown, cameraName } from './reportRows';

  let {
    cameras,
    timeSourceLabels,
    offsetLabels,
  }: {
    cameras: CameraRow[];
    timeSourceLabels: Record<string, string>;
    offsetLabels: Record<string, string>;
  } = $props();

  const columns: Column<CameraRow>[] = [
    { id: 'camera', label: 'Camera', value: cameraName },
    {
      id: 'serial',
      label: 'Serial ending',
      title: 'The last four characters of the camera serial number',
      value: (r) => r.serial_suffix ?? '',
    },
    { id: 'photos', label: 'Photos', align: 'right', value: (r) => r.photos },
    { id: 'videos', label: 'Videos', align: 'right', value: (r) => r.videos },
    { id: 'first', label: 'First taken', value: (r) => r.first_taken ?? '' },
    { id: 'last', label: 'Last taken', value: (r) => r.last_taken ?? '' },
    { id: 'sources', label: 'Where the time came from (photos)' },
    { id: 'offsets', label: 'Time zone offsets (photos)' },
  ];
</script>

{#snippet lines(counts: Record<string, unknown>, labels: Record<string, string>)}
  <ul class="flex flex-col gap-0.5">
    {#each breakdown(counts, labels) as l (l.key)}
      <li class="flex justify-between gap-3 whitespace-nowrap">
        <span class="text-fg-2">{l.label}</span>
        <span class="tabular-nums" title="{l.count} photos">{l.count}</span>
      </li>
    {/each}
  </ul>
{/snippet}

<DataTable
  {columns}
  rows={cameras}
  rowKey={(r) => `${r.make}|${r.model}|${r.serial_suffix}`}
  label="Cameras in the library"
  initialSort={{ column: 'photos', dir: 'desc' }}
>
  {#snippet cell(row, col)}
    {#if col.id === 'camera'}
      <span class="font-medium whitespace-nowrap text-fg-1" title={cameraName(row)}
        >{middleTruncate(cameraName(row), 20)}</span
      >
    {:else if col.id === 'serial'}
      {row.serial_suffix ?? '—'}
    {:else if col.id === 'photos'}
      {formatCount(row.photos)}
    {:else if col.id === 'videos'}
      {formatCount(row.videos)}
    {:else if col.id === 'first'}
      <span title={row.first_taken ? formatLocalTime(row.first_taken) : ''}
        >{formatDateOnly(row.first_taken)}</span
      >
    {:else if col.id === 'last'}
      <span title={row.last_taken ? formatLocalTime(row.last_taken) : ''}
        >{formatDateOnly(row.last_taken)}</span
      >
    {:else if col.id === 'sources'}
      {@render lines(row.time_sources, timeSourceLabels)}
    {:else}
      {@render lines(row.offsets, offsetLabels)}
    {/if}
  {/snippet}
</DataTable>
