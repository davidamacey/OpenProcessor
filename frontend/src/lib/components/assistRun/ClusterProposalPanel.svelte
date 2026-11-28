<script lang="ts">
  /**
   * The newest VLM proposal for the viewed cluster or sub-cluster, folded to
   * one summary line so it does not push the grid down; opening it shows the
   * proposal card (which asks the server for the apply dry run only then).
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import AssistProposalCard from '$components/assistRun/AssistProposalCard.svelte';
  import { scopeLabel } from '$lib/assistRun/scopeLabel';
  import type { AssistRunState } from '$lib/types_assist';

  interface Props {
    run: AssistRunState;
    onapplied?: () => void;
  }

  let { run, onapplied }: Props = $props();

  let open = $state(false);
  const proposal = $derived(run.result?.proposal ?? null);
</script>

{#if proposal}
  <Disclosure
    data-testid="cluster-assist-proposal"
    ontoggle={(e) => (open = e.currentTarget.open)}
    class="rounded-md border border-info/30 bg-info/5"
    summaryClass="flex flex-wrap items-baseline gap-x-2 px-3 py-2 text-body"
  >
    {#snippet summary()}<span class="font-medium text-fg-1">
        VLM proposal for {scopeLabel(run.request.target)}:
      </span>
      <span class="text-fg-1" data-testid="proposal-summary-class">
        {proposal.class_name ?? 'no class reached the gate'}
      </span>
      <span class="text-meta text-fg-2">
        {Math.round(proposal.agreement * 100)}% of {proposal.answered} answers
      </span>
      {#if run.scope_now?.changed}
        <span class="text-meta text-warn-text">scope changed since</span>
      {/if}{/snippet}
    {#if open}
      <div class="px-3 pb-3">
        <AssistProposalCard {run} {onapplied} />
      </div>
    {/if}
  </Disclosure>
{/if}
