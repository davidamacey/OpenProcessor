<script lang="ts">
  /**
   * "Memories that learn": whether the ranking fitted to the person's own saved and dismissed
   * memories is off, offered or on. The state and its sentences are served; this screen words
   * the state, and only offers "Turn on" when it is `offered` and "Reset" when it is `on`.
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getRanking, patchRanking } from '$lib/api_libraryRanking';
  import type { RankingPatch, RankingStatus } from '$contracts/ts/libraryWire';
  import { toastStore } from '$stores/toast.svelte';

  const STATE_WORDS: Record<string, string> = {
    not_enough: 'Not enough yet',
    no_gain: 'No gain',
    offered: 'Ready',
    on: 'On',
    off: 'Off',
  };

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let loadError = $state<unknown>(null);
  let ranking = $state.raw<RankingStatus | null>(null);
  let busy = $state(false);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    status = 'loading';
    getRanking(ctrl.signal).then(
      (got) => {
        ranking = got;
        status = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        loadError = e;
        status = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  /** The counts and accuracy the fit is judged by, as label and value. */
  function numbers(r: RankingStatus): { label: string; value: string }[] {
    const rows = [
      { label: 'Decisions', value: String(r.n_decisions) },
      { label: 'Saved', value: String(r.n_saved) },
      { label: 'Dismissed', value: String(r.n_dismissed) },
    ];
    if (r.auc_fitted !== null) {
      rows.push({ label: 'Accuracy of your order', value: r.auc_fitted.toFixed(2) });
    }
    if (r.auc_default !== null) {
      rows.push({ label: 'Accuracy of the default', value: r.auc_default.toFixed(2) });
    }
    return rows;
  }

  async function act(change: RankingPatch, said: string): Promise<void> {
    if (!ranking || busy) return;
    busy = true;
    try {
      ranking = await patchRanking(change);
      toastStore.success(said);
    } catch (e) {
      toastStore.error(apiErrorText(e));
      attempt++;
    } finally {
      busy = false;
    }
  }
</script>

<Section
  title="Memories that learn"
  description="After you have saved or dismissed enough memories, the order they are shown in can follow your choices. It never changes which photos are left out."
>
  <div data-testid="ranking-status">
    {#if status === 'loading'}
      <Skeleton lines={2} />
    {:else if status === 'failed' || !ranking}
      <ErrorState title="This did not load" error={loadError} onretry={() => attempt++} />
    {:else}
      <p class="flex flex-wrap items-center gap-2 text-body text-fg-1">
        <Badge tone={ranking.state === 'on' ? 'success' : 'neutral'}
          >{STATE_WORDS[ranking.state] ?? ranking.state}</Badge
        >
        {#if ranking.reason}
          <span data-testid="ranking-reason">{ranking.reason}</span>
        {/if}
      </p>
      {#each ranking.kind_sentences as sentence (sentence)}
        <p class="mt-1 text-meta text-fg-2" data-testid="ranking-kind-sentence">
          {sentence}
        </p>
      {/each}
      <div class="mt-3 flex flex-wrap gap-2">
        {#if ranking.state === 'offered'}
          <Button
            variant="primary"
            class="max-md:min-h-11"
            loading={busy}
            data-testid="ranking-turn-on"
            onclick={() =>
              void act({ state: 'on', reset: false }, 'Memories now follow your choices')}
            >Turn on</Button
          >
        {:else if ranking.state === 'on'}
          <Button
            class="max-md:min-h-11"
            loading={busy}
            data-testid="ranking-reset"
            onclick={() =>
              void act(
                { state: 'off', reset: true },
                'Memories are back to the default order',
              )}>Reset</Button
          >
        {/if}
      </div>
      {#if ranking.n_decisions > 0}
        <details class="mt-3" data-testid="ranking-numbers">
          <summary class="cursor-pointer text-meta text-fg-2 max-md:min-h-11"
            >The numbers behind it</summary
          >
          <dl class="mt-2 grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-meta">
            {#each numbers(ranking) as n (n.label)}
              <dt class="text-fg-3">{n.label}</dt>
              <dd class="tabular-nums text-fg-1">{n.value}</dd>
            {/each}
          </dl>
        </details>
      {/if}
    {/if}
  </div>
</Section>
