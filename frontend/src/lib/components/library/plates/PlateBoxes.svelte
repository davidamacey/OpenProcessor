<script lang="ts">
  /**
   * The plates of a photo drawn over it, on request: a box per served reading (normalized
   * corners) with its text under it. The boxes are positioned in percent, so they follow the
   * picture at any zoom. A reading the readers disagree on is drawn in the warning color, so the
   * person sees which plates to check. The text is plain text, never markup.
   */
  import type { IdentityTextReading } from '$contracts/ts/libraryWire';
  import { needsCheck } from '$lib/library/plateView';

  interface Props {
    readings: readonly IdentityTextReading[];
  }
  let { readings }: Props = $props();
</script>

<div class="pointer-events-none absolute inset-0" data-testid="plate-boxes">
  {#each readings as r (`${r.vehicle_item}:${r.box_id}`)}
    {@const [x1, y1, x2, y2] = r.bbox_norm}
    <div
      class="absolute rounded-chip border-2 {needsCheck(r)
        ? 'border-warn'
        : 'border-success'}"
      style:left="{x1 * 100}%"
      style:top="{y1 * 100}%"
      style:width="{(x2 - x1) * 100}%"
      style:height="{(y2 - y1) * 100}%"
      title={r.text}
      data-testid="plate-box"
      data-box-id={r.box_id}
    >
      <span
        class="absolute top-full left-0 mt-0.5 max-w-40 truncate rounded-chip bg-surface-3 px-1.5 py-0.5 font-mono text-caption text-fg-1"
      >
        {r.text}
      </span>
    </div>
  {/each}
</div>
