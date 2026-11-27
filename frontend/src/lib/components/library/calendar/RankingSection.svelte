<script lang="ts">
  /**
   * "Memories that learn": whether the ranking fitted to the person's own saved and dismissed
   * memories is off, offered or on. The state word, the reason and the numbers are served; this
   * screen only offers "Turn on" when the state is `offered` and "Reset" when it is `on`.
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getRanking, patchRanking } from '$lib/api_libraryRanking';
  import type { RankingStatus } from '$lib/library/wireStage0';
  import { toastStore } from '$stores/toast.svelte';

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

  async function act(action: 'turn_on' | 'reset', said: string): Promise<void> {
    if (!ranking || busy) return;
    busy = true;
    try {
      ranking = await patchRanking({ action, expected_revision: ranking.revision });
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
          >{ranking.state_word}</Badge
        >
        <span data-testid="ranking-reason">{ranking.reason}</span>
      </p>
      <div class="mt-3 flex flex-wrap gap-2">
        {#if ranking.state === 'offered'}
          <Button
            variant="primary"
            class="max-md:min-h-11"
            loading={busy}
            data-testid="ranking-turn-on"
            onclick={() => void act('turn_on', 'Memories now follow your choices')}
            >Turn on</Button
          >
        {:else if ranking.state === 'on'}
          <Button
            class="max-md:min-h-11"
            loading={busy}
            data-testid="ranking-reset"
            onclick={() => void act('reset', 'Memories are back to the default order')}
            >Reset</Button
          >
        {/if}
      </div>
      {#if ranking.numbers.length > 0}
        <details class="mt-3" data-testid="ranking-numbers">
          <summary class="cursor-pointer text-meta text-fg-2 max-md:min-h-11"
            >The numbers behind it</summary
          >
          <dl class="mt-2 grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-meta">
            {#each ranking.numbers as n (n.label)}
              <dt class="text-fg-3">{n.label}</dt>
              <dd class="tabular-nums text-fg-1">{n.value}</dd>
            {/each}
          </dl>
        </details>
      {/if}
    {/if}
  </div>
</Section>
