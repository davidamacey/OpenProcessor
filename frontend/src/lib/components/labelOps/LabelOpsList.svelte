<!--
  The recorded operations, newest first, as served. One "Details" button per
  row (no nested interactive controls); the row is a plain list item.
-->
<script lang="ts">
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { humanizeId } from '$lib/humanizeId';
  import {
    labelOpStillLabel,
    labelOpSubtitle,
    labelOpTitle,
  } from '$lib/labelOps/labelOpText';
  import type { LabelOp } from '$lib/types_labelOps';

  interface Props {
    items: LabelOp[];
    onopen: (opId: string) => void;
  }
  let { items, onopen }: Props = $props();
</script>

<ul class="flex flex-col gap-2" data-testid="label-ops-list">
  {#each items as op (op.op_id)}
    <li
      class="surface flex flex-wrap items-center gap-x-4 gap-y-2 p-3 text-body"
      data-testid="label-op-row"
    >
      <div class="flex min-w-0 grow flex-col gap-0.5">
        <span class="truncate font-medium" data-testid="label-op-title">
          {labelOpTitle(op)}
        </span>
        <span class="text-meta text-fg-2" title={op.at}>
          {labelOpSubtitle(op)}
        </span>
      </div>
      <span class="text-meta text-fg-2" data-testid="label-op-count">
        <span class="tabular-nums">
          {op.count == null ? '—' : plural(op.count, 'item')}
        </span>,
        <span class="tabular-nums">{formatCount(op.current)}</span>
        {labelOpStillLabel(op)}
      </span>
      <span
        class="rounded border border-line-strong px-1.5 py-0.5 text-meta text-fg-2"
        data-testid="label-op-status"
      >
        {humanizeId(op.status)}
      </span>
      <button
        type="button"
        class="btn"
        aria-label={`Details for ${labelOpTitle(op)} at ${formatInstant(op.at)}`}
        onclick={() => onopen(op.op_id)}
      >
        Details
      </button>
    </li>
  {/each}
</ul>
