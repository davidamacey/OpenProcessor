<script lang="ts" module>
  export interface Column<R> {
    id: string;
    label: string;
    /** The sort key; a column without it is not sortable. */
    value?: (row: R) => number | string;
    /** A number column: right-aligned with tabular figures, so digits line up; sorts largest first. */
    numeric?: boolean;
    /** The full text of a long cell: the cell is then cut with an ellipsis and shows this as its tooltip. */
    full?: (row: R) => string;
    title?: string;
    /**
     * The column holds the row's own acts (buttons, a menu). A table with such a column stacks
     * below `md`: each row becomes a block, each cell labelled by its column, so no act sits off
     * the edge of a phone screen.
     */
    acts?: boolean;
  }
</script>

<script lang="ts" generics="T">
  /**
   * A compact table for many rows: a sticky header inside a scrolling frame, click-to-sort
   * headers (`aria-sort`, ascending then descending), and one `cell` snippet that renders each
   * body cell. Sorting is by the column's `value(row)`; filtering and what a row is are the
   * caller's. Every sortable header shows a sort cue (the arrow of the current sort, a
   * neutral up-down mark on the others) and is a 24px target. The frame scrolls both ways, so a
   * wide matrix never widens the page; below `md` the first column stays pinned while the rest
   * scrolls, and a fade at the right edge says there is more (at any width: a tablet or a page with a
   * sidebar holds a wide table too). A `numeric` column is right-aligned
   * with tabular figures so digits line up. When a column is flagged `acts`, the table stacks
   * below `md` instead (one block per row, cells labelled by their column, no height cap, so a
   * phone scrolls the page and not a box inside it).
   *
   * `serverSort` hands the order to the caller (a list the server sorts): the rows render as
   * given, a header click calls `onSort` and `aria-sort` follows `applied`. Without it the table
   * sorts the loaded rows itself.
   */
  import { onMount, untrack, type Snippet } from 'svelte';
  import Icon from './Icon.svelte';

  interface Props {
    columns: Column<T>[];
    rows: T[];
    rowKey: (row: T) => string;
    label: string;
    cell: Snippet<[T, Column<T>]>;
    /** Height cap of the scrolling frame, a Tailwind class. */
    maxHeightClass?: string;
    initialSort?: { column: string; dir: 'asc' | 'desc' };
    /** The caller sorts: `applied` is the order the rows arrive in, `sortable` says which headers
     *  are buttons, `onSort` asks for another order (the caller reloads `rows`). */
    serverSort?: {
      applied: { column: string; dir: 'asc' | 'desc' } | null;
      sortable: (column: Column<T>) => boolean;
      onSort: (column: Column<T>) => void;
    };
    /** A `data-testid` for each body row, for a test or a stub to find one row. */
    rowTestId?: (row: T) => string;
  }
  let {
    columns,
    rows,
    rowKey,
    label,
    cell,
    maxHeightClass = 'max-h-[60vh]',
    initialSort,
    serverSort,
    rowTestId,
  }: Props = $props();

  // The starting sort only; the user's clicks own it afterwards.
  let sort = $state<{ column: string; dir: 'asc' | 'desc' } | null>(
    untrack(() => initialSort) ?? null,
  );

  // The order the header shows: the caller's when it sorts, else this table's own.
  const active = $derived(serverSort ? serverSort.applied : sort);
  const sortable = (col: Column<T>): boolean =>
    serverSort ? serverSort.sortable(col) : !!col.value;

  const sorted = $derived.by(() => {
    const col = columns.find((c) => c.id === sort?.column);
    if (serverSort || !col?.value || !sort) return rows;
    const value = col.value;
    const sign = sort.dir === 'asc' ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = value(a);
      const y = value(b);
      const cmp =
        typeof x === 'number' && typeof y === 'number'
          ? x - y
          : String(x).localeCompare(String(y));
      return cmp * sign;
    });
  });

  // The fade at the right edge, while the frame has more to the right (narrow screens).
  let frame = $state<HTMLDivElement | null>(null);
  let moreRight = $state(false);
  function measure(): void {
    if (!frame) return;
    moreRight = frame.scrollWidth - frame.clientWidth - frame.scrollLeft > 1;
  }
  onMount(() => {
    measure();
    if (!frame || typeof ResizeObserver === 'undefined') return;
    const watch = new ResizeObserver(measure);
    watch.observe(frame);
    // Rows arriving widen the table, not the frame.
    const grid = frame.querySelector('table');
    if (grid) watch.observe(grid);
    return () => watch.disconnect();
  });

  const stacked = $derived(columns.some((c) => c.acts));
  const PINNED_HEAD = 'max-md:sticky max-md:left-0 max-md:z-[1] max-md:bg-surface-2';
  const PINNED_CELL =
    'max-md:sticky max-md:left-0 max-md:z-[1] max-md:bg-surface-1 max-md:group-hover:bg-surface-2';
  // Stacked below md: every table part is a block, the header is read out but not drawn (the
  // sort buttons are a desktop act), and a cell prints its column label before its value.
  const STACK_HEAD = 'max-md:sr-only';
  const STACK_ROW = 'max-md:block max-md:py-1.5';
  const STACK_CELL =
    'max-md:flex max-md:items-center max-md:justify-between max-md:gap-3 max-md:before:text-meta max-md:before:text-fg-2 max-md:before:content-[attr(data-label)]';

  function toggle(col: Column<T>): void {
    if (serverSort) {
      if (serverSort.sortable(col)) serverSort.onSort(col);
      return;
    }
    if (!col.value) return;
    sort =
      sort?.column === col.id
        ? { column: col.id, dir: sort.dir === 'asc' ? 'desc' : 'asc' }
        : { column: col.id, dir: col.numeric ? 'desc' : 'asc' };
  }
  const ariaSort = (col: Column<T>) =>
    active?.column === col.id
      ? active.dir === 'asc'
        ? 'ascending'
        : 'descending'
      : sortable(col)
        ? 'none'
        : undefined;
</script>

<div class="relative min-w-0">
  <div
    bind:this={frame}
    class="scroll-cue-y min-w-0 overflow-auto rounded-card border border-line bg-surface-1 {maxHeightClass} {stacked
      ? 'max-md:max-h-none'
      : ''}"
    data-testid="data-table"
    onscroll={measure}
  >
    <table
      class="w-full border-collapse text-body {stacked ? 'max-md:block' : ''}"
      aria-label={label}
    >
      <thead
        class="sticky top-0 z-10 bg-surface-2 text-meta text-fg-2 {stacked
          ? STACK_HEAD
          : ''}"
      >
        <tr>
          {#each columns as col, i (col.id)}
            <th
              scope="col"
              class="border-b border-line px-3 py-1.5 font-medium whitespace-nowrap {col.numeric
                ? 'text-right tabular-nums'
                : 'text-left'} {i === 0 && !stacked ? PINNED_HEAD : ''}"
              aria-sort={ariaSort(col)}
              title={col.title}
            >
              {#if sortable(col)}
                <button
                  type="button"
                  class="inline-flex min-h-6 items-center gap-1 hover:text-fg-1"
                  onclick={() => toggle(col)}
                >
                  {col.label}
                  {#if active?.column === col.id}
                    <Icon
                      name={active.dir === 'asc' ? 'arrow-up' : 'arrow-down'}
                      size={12}
                    />
                  {:else}
                    <Icon name="chevrons-up-down" size={12} class="text-fg-3" />
                  {/if}
                </button>
              {:else}
                {col.label}
              {/if}
            </th>
          {/each}
        </tr>
      </thead>
      <tbody class={stacked ? 'max-md:block' : ''}>
        {#each sorted as row (rowKey(row))}
          <tr
            class="group border-b border-line last:border-b-0 hover:bg-surface-2 {stacked
              ? STACK_ROW
              : ''}"
            data-testid={rowTestId?.(row)}
          >
            {#each columns as col, i (col.id)}
              <td
                class="px-3 py-1 {col.numeric ? 'text-right tabular-nums' : ''} {col.full
                  ? 'max-w-64 truncate'
                  : ''} {i === 0 && !stacked ? PINNED_CELL : ''} {stacked
                  ? STACK_CELL
                  : ''}"
                data-label={stacked && !col.acts ? col.label : undefined}
                title={col.full?.(row)}
              >
                {@render cell(row, col)}
              </td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
  {#if moreRight}
    <div
      class="pointer-events-none absolute inset-y-px right-px w-8 rounded-r-card bg-gradient-to-l from-surface-1"
      aria-hidden="true"
      data-testid="data-table-fade"
    ></div>
  {/if}
</div>
