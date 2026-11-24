<script lang="ts">
  /**
   * What a rule would do before it is saved: the photos it would leave out on each surface, the
   * photos that might also match (to review after saving) and the photos not processed yet. The
   * request is read again a moment after the form stops changing; every number is the server's.
   */
  import { untrack } from 'svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    ExclusionPreview,
    ExclusionPreviewRequest,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { previewExclusion } from '$lib/api_libraryExclusions';
  import { plural } from '$lib/format/plural';
  import { humanizeId } from '$lib/humanizeId';

  interface Props {
    /** The rule as the form describes it now; null while the form is not complete. */
    request: ExclusionPreviewRequest | null;
  }
  let { request }: Props = $props();

  const SETTLE_MS = 300;
  let status = $state<'idle' | 'loading' | 'ready' | 'failed'>('idle');
  let preview = $state<ExclusionPreview | null>(null);
  let reason = $state('');

  $effect(() => {
    const asked = request;
    if (!asked) {
      status = 'idle';
      return;
    }
    // The form's every change restarts the wait: only the rule it settles on is asked.
    const key = JSON.stringify(asked);
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      untrack(() => (status = 'loading'));
      previewExclusion(JSON.parse(key) as ExclusionPreviewRequest, ctrl.signal)
        .then((res) => {
          preview = res;
          status = 'ready';
        })
        .catch((e: unknown) => {
          if (ctrl.signal.aborted) return;
          reason = apiErrorText(e);
          status = 'failed';
        });
    }, SETTLE_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  });

  const surfaces = $derived(
    Object.entries(preview?.by_surface ?? {}).sort(([a], [b]) => a.localeCompare(b)),
  );
</script>

<section
  class="rounded-card border border-line bg-surface-1 p-3"
  aria-labelledby="rule-preview-title"
  aria-live="polite"
  data-testid="rule-preview"
>
  <h4 id="rule-preview-title" class="mb-1 text-body font-semibold text-fg-1">
    What this rule would do
  </h4>
  {#if status === 'idle'}
    <p class="text-meta text-fg-3">
      Fill in the form to see how many photos this rule would leave out.
    </p>
  {:else if status === 'loading'}
    <div data-testid="rule-preview-loading"><Skeleton lines={3} /></div>
  {:else if status === 'failed'}
    <p class="text-meta text-danger-text" role="alert" data-testid="rule-preview-error">
      {reason}
    </p>
  {:else if preview}
    {#if surfaces.length === 0}
      <p class="text-meta text-fg-2" data-testid="rule-preview-none">
        No photo would be left out today.
      </p>
    {:else}
      <dl
        class="grid grid-cols-[1fr_auto] gap-x-6 gap-y-0.5 text-body"
        data-testid="rule-preview-surfaces"
      >
        {#each surfaces as [surface, n] (surface)}
          <dt class="text-fg-2">{humanizeId(surface)}</dt>
          <dd class="text-right text-fg-1 tabular-nums">
            {n == null ? 'Too many to count quickly' : plural(n, 'photo')}
          </dd>
        {/each}
      </dl>
    {/if}
    <p class="mt-2 text-meta text-fg-2" data-testid="rule-preview-candidates">
      {plural(preview.n_candidates, 'photo')} might also match. You can review them after you
      save the rule.
    </p>
    {#if preview.n_waiting != null && preview.n_waiting > 0}
      <p class="mt-1 text-meta text-warn-text" data-testid="rule-preview-waiting">
        {plural(preview.n_waiting, 'photo')}
        {preview.n_waiting === 1 ? 'is' : 'are'} not processed yet, so the rule has not judged
        {preview.n_waiting === 1 ? 'it' : 'them'}.
      </p>
    {/if}
  {/if}
</section>
