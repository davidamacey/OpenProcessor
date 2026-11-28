<script lang="ts">
  /**
   * The segmenter every open-vocabulary pass and every segmenter leg needs, as the server reports
   * it (`segmenter{configured, reachable, message, next_step}`): what is the case, and what to do
   * about it. Shown on the open-vocabulary pages and the region-profile editor. It states the
   * served fact; the controls that need a segmenter are disabled by their page, with this
   * message as the reason.
   */
  import type { SegmenterAvailability } from '$lib/types_openVocab';

  interface Props {
    segmenter: SegmenterAvailability | null;
  }

  let { segmenter }: Props = $props();

  const state = $derived(
    segmenter == null
      ? null
      : !segmenter.configured
        ? 'not_configured'
        : segmenter.reachable
          ? 'ready'
          : 'unreachable',
  );
</script>

{#if segmenter && state}
  <div
    class="rounded border px-3 py-2 text-meta {state === 'ready'
      ? 'border-line-strong bg-surface-1/60 text-fg-2'
      : 'border-warn/40 bg-warn/10 text-warn-text'}"
    data-testid="segmenter-notice"
    data-state={state}
  >
    <p>{segmenter.message}</p>
    {#if segmenter.next_step}
      <p class="mt-1" data-testid="segmenter-next-step">{segmenter.next_step}</p>
    {/if}
  </div>
{/if}
