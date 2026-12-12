<script lang="ts">
  /** The accuracy line of one `/models` card: a warning, or a neutral "not measured"; nothing otherwise. */
  import Icon from '$components/ui/Icon.svelte';
  import { accuracyBadge } from '$lib/modelAccuracy';
  import type { ModelInfo } from '$lib/types_models';

  let { model }: { model: Pick<ModelInfo, 'accuracy'> } = $props();
  const badge = $derived(accuracyBadge(model));
</script>

{#if badge}
  <p
    class="mt-3 flex items-start gap-1.5 rounded border px-2 py-1 text-caption {badge.className}"
    title={badge.detail ?? undefined}
    role={badge.state === 'warning' ? 'alert' : 'status'}
    data-testid="model-accuracy"
    data-state={badge.state}
  >
    <Icon name={badge.icon} size={14} class="mt-px shrink-0" />
    <span>{badge.text}</span>
  </p>
{/if}
