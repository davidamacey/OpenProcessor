<script lang="ts">
  /**
   * What the loop achieved, as the server measured it: labels per hour, VLM crops per label, the
   * second opinion's agreement, the precision against a person in the blind audit (with its
   * Wilson range) and the review minutes per 100 labels. A figure the server has not measured
   * yet (null) says so; nothing here is computed.
   */
  import type { AssistLoopMetrics } from '$lib/types_assistLoop';
  import { formatCount } from '$lib/format/count';

  interface Props {
    metrics: AssistLoopMetrics;
  }

  let { metrics }: Props = $props();

  const NOT_MEASURED = 'not measured yet';
  const percent = (x: number) => `${(x * 100).toFixed(1)} percent`;
  const fixed = (x: number, digits: number) => x.toFixed(digits);
</script>

<dl
  class="grid grid-cols-2 gap-x-6 gap-y-2 text-meta sm:grid-cols-3"
  data-testid="loop-metrics"
>
  <div>
    <dt class="text-fg-3">Labels written</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-items-labeled">
      {formatCount(metrics.items_labeled)}
    </dd>
  </div>
  <div>
    <dt class="text-fg-3">Labels per hour</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-labels-per-hour">
      {#if metrics.labels_per_hour === null}
        <span class="text-body text-fg-2">{NOT_MEASURED}</span>
      {:else}
        {fixed(metrics.labels_per_hour, 0)}
      {/if}
    </dd>
  </div>
  <div>
    <dt class="text-fg-3">VLM crops per label</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-crops-per-label">
      {#if metrics.vlm_crops_per_labeled_item === null}
        <span class="text-body text-fg-2">{NOT_MEASURED}</span>
      {:else}
        {fixed(metrics.vlm_crops_per_labeled_item, 2)}
      {/if}
    </dd>
  </div>
  <div>
    <dt class="text-fg-3">Second opinion agreement</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-audit-agreement">
      {#if metrics.audit_agreement === null}
        <span class="text-body text-fg-2">{NOT_MEASURED}</span>
      {:else}
        {percent(metrics.audit_agreement)}
      {/if}
    </dd>
  </div>
  <div>
    <dt class="text-fg-3">Precision against a person (blind audit)</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-precision">
      {#if metrics.precision_vs_human === null}
        <span class="text-body text-fg-2">{NOT_MEASURED}</span>
      {:else}
        {percent(metrics.precision_vs_human.estimate)}
        <span class="block text-meta text-fg-2" data-testid="metric-precision-range">
          range {percent(metrics.precision_vs_human.wilson_low)} to
          {percent(metrics.precision_vs_human.wilson_high)}; {formatCount(
            metrics.precision_vs_human.agreed,
          )} of {formatCount(metrics.precision_vs_human.n)} answers named the loop's class
        </span>
      {/if}
    </dd>
  </div>
  <div>
    <dt class="text-fg-3">Review minutes per 100 labels</dt>
    <dd class="text-title text-fg-1 tabular-nums" data-testid="metric-review-minutes">
      {#if metrics.review_minutes_per_100_labels === null}
        <span class="text-body text-fg-2">{NOT_MEASURED}</span>
      {:else}
        {fixed(metrics.review_minutes_per_100_labels, 1)}
      {/if}
      <span class="block text-meta text-fg-2">
        {formatCount(metrics.reviewed_items)} items reviewed
      </span>
    </dd>
  </div>
</dl>
