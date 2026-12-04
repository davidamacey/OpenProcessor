<script lang="ts">
  /** Per-class coverage as served: how far a person has checked each class's items. */
  import EmptyState from '$components/ui/EmptyState.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { ClassCoverage } from '$lib/types_quality';

  let { coverage }: { coverage: ClassCoverage[] } = $props();

  const columns: Column<ClassCoverage>[] = [
    { id: 'class_name', label: 'Class', value: (r) => r.display_name },
    { id: 'validated', label: 'Checked', value: (r) => r.validated, numeric: true },
    {
      id: 'machine_only',
      label: 'Machine only',
      value: (r) => r.machine_only,
      numeric: true,
    },
    {
      id: 'detector_only',
      label: 'Detector only',
      value: (r) => r.detector_only,
      numeric: true,
    },
    { id: 'test', label: 'In test', value: (r) => r.test, numeric: true },
  ];
  const cellText = (r: ClassCoverage, id: string): string =>
    id === 'class_name'
      ? r.display_name
      : (
          r[id as 'validated' | 'machine_only' | 'detector_only' | 'test'] ?? 0
        ).toLocaleString();
</script>

{#if coverage.length === 0}
  <div data-testid="readiness-coverage">
    <EmptyState
      icon="keyword"
      title="No classes yet"
      description="Coverage shows once the project has classes. Add them on the Classes page, or import a dataset that has them."
    />
  </div>
{:else}
  <div data-testid="readiness-coverage" class="space-y-1">
    <p class="text-meta text-fg-2" data-testid="coverage-total">
      {coverage.length.toLocaleString()}
      {coverage.length === 1 ? 'class' : 'classes'}
    </p>
    <DataTable
      {columns}
      rows={coverage}
      rowKey={(r) => r.class_name}
      label="Coverage per class"
      maxHeightClass="max-h-96"
      initialSort={{ column: 'validated', dir: 'asc' }}
    >
      {#snippet cell(row, col)}{cellText(row, col.id)}{/snippet}
    </DataTable>
  </div>
{/if}
