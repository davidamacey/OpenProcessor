<script lang="ts">
  /**
   * How much of their space a person has used: the served sentence, and a bar when there is a
   * limit. The bar is the served `fraction`; a person without a limit sees the sentence alone.
   * It reads once on mount and shows nothing at all if the server cannot say (a meter is never
   * a reason to block the screen it sits on).
   */
  import { onMount } from 'svelte';
  import { getUsage, type UsageView } from '$lib/api_account';

  interface Props {
    /** The compact form for a dialog header: one line, a thinner bar. */
    compact?: boolean;
  }
  let { compact = false }: Props = $props();

  let usage = $state<UsageView | null>(null);
  const id = $props.id();

  onMount(() => {
    const controller = new AbortController();
    (async () => {
      try {
        usage = await getUsage(controller.signal);
      } catch {
        // The meter is never a reason to block the screen it sits on.
      }
    })();
    return () => controller.abort();
  });

  const percent = $derived(
    usage?.fraction == null ? null : Math.min(100, Math.round(usage.fraction * 100)),
  );
</script>

{#if usage}
  <div class={compact ? 'space-y-1' : 'max-w-md space-y-1.5'} data-testid="usage-meter">
    <p
      id="usage-{id}"
      class={compact ? 'text-meta text-fg-2' : 'text-body text-fg-1'}
      data-testid="usage-sentence"
    >
      {usage.sentence}
    </p>
    {#if percent !== null}
      <div
        class="overflow-hidden rounded-chip bg-surface-2 {compact ? 'h-1.5' : 'h-2'}"
        role="meter"
        aria-labelledby="usage-{id}"
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={percent}
      >
        <div
          class="h-full rounded-chip {(usage.fraction ?? 0) >= 1
            ? 'bg-danger'
            : 'bg-accent'}"
          style:width="{percent}%"
        ></div>
      </div>
    {/if}
  </div>
{/if}
