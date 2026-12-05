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
     * The column holds only the row's own acts (buttons, a menu), so it needs no label of its
     * own. A table with such a column stacks when its container is narrow (see `stack`).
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
   * neutral up-down mark on the others) and is a 24px target (44px on a touch screen). The
   * frame scrolls both ways, so a wide matrix never widens the page; in a narrow container the
   * first column stays pinned while the rest scrolls, and a fade with a chevron at the right
   * edge says there is more. A `numeric` column is right-aligned with tabular figures so digits
   * line up.
   *
   * It stacks when its own container is narrow, not when the window is (a library pane beside
   * a sidebar is 544px wide at a 768px window): one block per row, every cell labelled by its
   * column except an `acts` column, no height cap, so a phone scrolls the page and not a box
   * inside it. Every table stacks unless it sets `stack={false}` (a matrix that must stay a grid).
   * https://tailwindcss.com/docs/responsive-design#container-queries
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
    /** Height cap of the scrolling frame, a Tailwind class. A table whose rows arrive a page at a
     *  time under an `InfiniteFooter` sets `max-h-none`: the page scrolls, and a foot under a
     *  capped frame is always near, so it would read every page at once. */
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
    /** Stack in a narrow container (the default): one labelled block per row. `false` keeps a
     *  matrix a sideways-scrolling grid with its first column pinned. */
    stack?: boolean;
    /** The container width from which a stacked table is a table again: `4xl` (56rem, the
     *  default) or `7xl` (80rem) for a table whose columns need that much room. */
    stackUntil?: '4xl' | '7xl';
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
    stack = true,
    stackUntil = '4xl',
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
  // Rows in view down to the last whole one, while the frame scrolls up and down: the total that
  // says how much of the table is on screen.
  let rowsInView = $state<number | null>(null);
  function measure(): void {
    if (!frame) return;
    moreRight = frame.scrollWidth - frame.clientWidth - frame.scrollLeft > 1;
    if (frame.scrollHeight - frame.clientHeight <= 1) {
      rowsInView = null;
      return;
    }
    const bottom = frame.getBoundingClientRect().bottom + 1;
    rowsInView = [...frame.querySelectorAll('tbody tr')].filter(
      (tr) => tr.getBoundingClientRect().bottom <= bottom,
    ).length;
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

  const stacked = $derived(stack || columns.some((c) => c.acts));
  const PINNED_HEAD =
    '@max-4xl:sticky @max-4xl:left-0 @max-4xl:z-[1] @max-4xl:bg-surface-2';
  const PINNED_CELL =
    '@max-4xl:sticky @max-4xl:left-0 @max-4xl:z-[1] @max-4xl:bg-surface-1 @max-4xl:group-hover:bg-surface-2';
  // Stacked in a narrow container: every table part is a block, the header is read out but not
  // drawn (the sort buttons are a wide-screen act), and a cell prints its column label before
  // its value. Whole class names, so Tailwind sees them.
  const STACKS = {
    '4xl': {
      head: '@max-4xl:sr-only',
      row: '@max-4xl:block @max-4xl:py-1.5',
      cell: '@max-4xl:flex @max-4xl:items-center @max-4xl:justify-between @max-4xl:gap-3 @max-4xl:before:text-meta @max-4xl:before:text-fg-2 @max-4xl:before:content-[attr(data-label)]',
      block: '@max-4xl:block',
      free: '@max-4xl:max-h-none',
      full: '@4xl:max-w-64 @4xl:truncate',
    },
    '7xl': {
      head: '@max-7xl:sr-only',
      row: '@max-7xl:block @max-7xl:py-1.5',
      cell: '@max-7xl:flex @max-7xl:items-center @max-7xl:justify-between @max-7xl:gap-3 @max-7xl:before:text-meta @max-7xl:before:text-fg-2 @max-7xl:before:content-[attr(data-label)]',
      block: '@max-7xl:block',
      free: '@max-7xl:max-h-none',
      full: '@7xl:max-w-64 @7xl:truncate',
    },
  } as const;
  const st = $derived(STACKS[stackUntil]);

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

<div class="min-w-0">
  <div class="@container relative min-w-0">
    <!-- A scroller with no control inside it cannot be scrolled by keyboard: it is a named, focusable region (axe scrollable-region-focusable). -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div
      bind:this={frame}
      class="scroll-cue-y min-w-0 overflow-auto rounded-card border border-line bg-surface-1 {maxHeightClass} {stacked
        ? st.free
        : ''}"
      data-testid="data-table"
      role="region"
      tabindex="0"
      aria-label="{label}, scrollable"
      onscroll={measure}
    >
      <table
        class="w-full border-collapse text-body {stacked ? st.block : ''}"
        aria-label={label}
      >
        <thead
          class="sticky top-0 z-10 bg-surface-2 text-meta text-fg-2 {stacked
            ? st.head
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
                    class="inline-flex min-h-6 items-center gap-1 hover:text-fg-1 touch:min-h-11"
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
        <tbody class={stacked ? st.block : ''}>
          {#each sorted as row (rowKey(row))}
            <tr
              class="group border-b border-line last:border-b-0 hover:bg-surface-2 {stacked
                ? st.row
                : ''}"
              data-testid={rowTestId?.(row)}
            >
              {#each columns as col, i (col.id)}
                <td
                  class="px-3 py-1 {col.numeric
                    ? 'text-right tabular-nums'
                    : ''} {col.full
                    ? stacked
                      ? st.full
                      : 'max-w-64 truncate'
                    : ''} {i === 0 && !stacked ? PINNED_CELL : ''} {stacked
                    ? st.cell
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
        class="pointer-events-none absolute inset-y-px right-px flex w-12 items-center justify-end rounded-r-card bg-gradient-to-l from-surface-1 from-25% to-transparent pr-1 text-fg-2"
        aria-hidden="true"
        data-testid="data-table-fade"
      >
        <Icon name="chevron-right" size={16} />
      </div>
    {/if}
  </div>
  {#if rowsInView !== null}
    <p class="mt-1 text-meta text-fg-2" data-testid="data-table-total">
      {rowsInView < rows.length
        ? `${rowsInView.toLocaleString()} of ${rows.length.toLocaleString()} rows in view, scroll for the rest`
        : `All ${rows.length.toLocaleString()} rows`}
    </p>
  {/if}
</div>
