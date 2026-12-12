<script lang="ts">
  /**
   * One preset as a card: its label, the served description and the stages it runs, in plain
   * words. The stage list is the preset's served `stages` set; nothing is worked out here. A
   * preset the server marks unavailable shows the served reason and cannot be picked.
   */
  import Card from '$components/ui/Card.svelte';
  import type { PresetShape } from '$lib/processing/stageShapes';

  interface Props {
    preset: PresetShape;
    /** Stage key to its served label. */
    labels: Record<string, string>;
    selected: boolean;
    disabled?: boolean;
    onpick: () => void;
  }
  let { preset, labels, selected, disabled = false, onpick }: Props = $props();

  const runs = $derived(
    preset.stages
      ? (Object.entries(preset.stages) as [string, boolean][])
          .filter(([, on]) => on)
          .map(([stage]) => labels[stage] ?? stage)
      : [],
  );
  const blocked = $derived(disabled || !preset.available);
</script>

<Card {selected} class="h-full" data-testid="preset-card-{preset.name}">
  <button
    type="button"
    class="flex h-full w-full flex-col gap-2 text-left touch:min-h-11 disabled:cursor-not-allowed disabled:opacity-60"
    aria-pressed={selected}
    disabled={blocked}
    data-testid="preset-pick-{preset.name}"
    onclick={onpick}
  >
    <span class="text-body font-semibold text-fg-1">{preset.label}</span>
    <span class="text-meta text-fg-2">{preset.description}</span>
    {#if !preset.available && preset.unavailable_reason}
      <span
        class="text-meta text-warn-text"
        data-testid="preset-unavailable-{preset.name}"
      >
        {preset.unavailable_reason}
      </span>
    {:else if runs.length > 0}
      <span class="text-caption text-fg-3" data-testid="preset-stages-{preset.name}">
        Runs: {runs.join(', ')}
      </span>
    {/if}
  </button>
</Card>
