<script lang="ts">
  /** /export's per-class dataset table: sortable, with the classes that
   *  have no validated or held-out crop folded behind one toggle row. */
  import CopyId from '$components/ui/CopyId.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import {
    GAP_COLUMN_TITLE,
    gapCellTitle,
    isServedSortField,
    nextClassSort,
    TRAINABLE_COLUMN_TITLE,
    type ExportRow,
  } from '$lib/export/exportDatasetRows';
  import type { SortOption } from '$lib/types_cursor';

  interface Props {
    /** The rows in the order the server sent them. */
    rows: ExportRow[];
    loading: boolean;
    error: string | null;
    /** The served `thresholds.block_below` the Gap cell titles cite. */
    blockBelow: number | null;
    /** The served order of `rows` (`<field>:<direction>`) and the orders the server accepts. */
    sortApplied: string | null;
    sortOptions: SortOption[];
    onSort: (sort: string) => void;
  }

  let { rows, loading, error, blockBelow, sortApplied, sortOptions, onSort }: Props =
    $props();

  // The server orders the rows (`GET /stats/classes?sort=`); a header click asks it again. A
  // column id is the served field it sorts by; the adequacy column has no served order.
  const appliedOrder = $derived.by((): { column: string; dir: 'asc' | 'desc' } | null => {
    const [column, dir] = (sortApplied ?? '').split(':');
    if (!column) return null;
    return { column, dir: dir === 'asc' ? 'asc' : 'desc' };
  });

  const isActive = (r: ExportRow) => r.validated > 0 || r.test_count > 0;
  const emptyRows = $derived(rows.filter((r) => !isActive(r)));
  let showEmptyClasses = $state(false);
  // Classes with data first, in the served order; the rest only when asked for.
  const shown = $derived([
    ...rows.filter(isActive),
    ...(showEmptyClasses ? emptyRows : []),
  ]);

  // Plain words and a tooltip for every column; the figures are the served ones.
  const columns: Column<ExportRow>[] = [
    { id: 'class_name', label: 'Class' },
    {
      id: 'count',
      label: 'Labelled',
      numeric: true,
      title:
        'Photos with an object of this class. Regions are not counted here, so this can differ from the Classes page.',
    },
    {
      id: 'validated_count',
      label: 'Checked',
      numeric: true,
      title: 'Objects a person checked, including any frozen as test photos',
    },
    {
      id: 'trainable',
      label: 'Usable',
      numeric: true,
      title: TRAINABLE_COLUMN_TITLE,
    },
    {
      id: 'aug_target',
      label: 'Goal with copies',
      numeric: true,
      title:
        'How many examples the class should have once training has added altered copies',
    },
    {
      id: 'trainable_gap',
      label: 'Still needed',
      numeric: true,
      title: GAP_COLUMN_TITLE,
    },
    {
      id: 'test_count',
      label: 'Test photos',
      numeric: true,
      title: 'Objects kept back for testing; training never sees them',
    },
    {
      id: 'adequacy',
      label: 'Enough to train?',
      title: 'Whether the class has enough checked examples to train on',
    },
  ];

  function gapClass(gap: number): string {
    if (gap <= 0) return 'bg-success/20 text-success-text border-success/40';
    if (gap <= 200) return 'bg-warn/20 text-warn-text border-warn/40';
    return 'bg-danger/20 text-danger-text border-danger/40';
  }

  function testBadge(deficient: boolean): string {
    return deficient
      ? 'bg-danger/20 text-danger-text border-danger/40'
      : 'bg-surface-2 text-fg-2 border-line-strong';
  }

  // The server's own adequacy tier picks the colour; its label is the word.
  function adequacyClass(adequacy: string | null): string {
    if (adequacy === 'block') return 'bg-danger/20 text-danger-text border-danger/40';
    if (adequacy === 'warn') return 'bg-warn/20 text-warn-text border-warn/40';
    if (adequacy === 'ok') return 'bg-success/20 text-success-text border-success/40';
    return 'bg-surface-2 text-fg-2 border-line-strong';
  }
</script>

<section data-testid="export-class-table">
  {#if loading && rows.length === 0}
    <div class="surface p-6 text-body text-fg-3">Loading dataset stats…</div>
  {:else if error}
    <div class="surface p-6 text-body text-danger-text">{error}</div>
  {:else if rows.length === 0}
    <div class="surface p-6 text-body text-fg-3">
      No classes in this project yet. Add them on the Classes page.
    </div>
  {:else}
    {#if shown.length === 0}
      <div class="surface p-6 text-body text-fg-3" data-testid="export-class-table-empty">
        No class has a checked object yet, so there is nothing to compare.
      </div>
    {:else}
      <DataTable
        {columns}
        rows={shown}
        rowKey={(r) => String(r.class_id)}
        label="Classes in the dataset"
        maxHeightClass="max-h-[70vh]"
        serverSort={{
          applied: appliedOrder,
          sortable: (col) => isServedSortField(col.id, sortOptions),
          onSort: (col) => onSort(nextClassSort(col.id, sortApplied)),
        }}
      >
        {#snippet cell(row, col)}
          {#if col.id === 'class_name'}
            <span class="inline-flex items-center gap-1 text-fg-1">
              {row.display_name}
              <CopyId what="Class id" value={row.class_name} />
            </span>
          {:else if col.id === 'count'}
            <span class="text-fg-2">{row.total.toLocaleString()}</span>
          {:else if col.id === 'validated_count'}
            <span class="text-fg-2">{row.validated.toLocaleString()}</span>
          {:else if col.id === 'trainable'}
            <span class="text-fg-1">{row.trainable.toLocaleString()}</span>
          {:else if col.id === 'aug_target'}
            <span class="text-fg-2">{row.aug_target.toLocaleString()}</span>
          {:else if col.id === 'trainable_gap'}
            <span
              class="rounded-md border px-1.5 py-0.5 text-meta {gapClass(
                row.trainableGap,
              )} tabular-nums"
              title={gapCellTitle(row.trainableGap, blockBelow)}
            >
              {row.trainableGap > 0 ? '+' : ''}{row.trainableGap.toLocaleString()}
            </span>
          {:else if col.id === 'test_count'}
            <span
              class="rounded-md border px-1.5 py-0.5 text-meta {testBadge(
                row.testDeficient,
              )} tabular-nums"
            >
              {row.test_count}
            </span>
          {:else if col.id === 'adequacy'}
            <span
              class="rounded-md border px-1.5 py-0.5 text-meta {adequacyClass(
                row.adequacy,
              )}"
            >
              {row.adequacy_label}
            </span>
          {/if}
        {/snippet}
      </DataTable>
    {/if}
    {#if emptyRows.length > 0}
      <button
        type="button"
        class="mt-2 inline-flex min-h-6 touch:min-h-11 items-center gap-1 text-meta text-fg-2 hover:text-fg-1"
        aria-expanded={showEmptyClasses}
        data-testid="export-empty-classes-toggle"
        onclick={() => (showEmptyClasses = !showEmptyClasses)}
      >
        <Icon
          name={showEmptyClasses ? 'chevron-down' : 'chevron-right'}
          size={14}
          class="inline-block"
        />
        {emptyRows.length}
        {emptyRows.length === 1 ? 'class' : 'classes'} with no checked objects
      </button>
    {/if}
  {/if}
</section>
