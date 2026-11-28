<script lang="ts">
  /**
   * What leaves this host: one row per place the product can send data off the server, what it
   * sends, whether it is on, and where it is changed. Every word is served.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { Outbound } from '$contracts/ts/libraryWire';
  import { getOutbound } from '$lib/api_libraryRunning';

  let outbound = $state<Outbound | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  const ctrl = new AbortController();

  async function load(): Promise<void> {
    try {
      outbound = await getOutbound(ctrl.signal);
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  const TONE: Record<string, 'warn' | 'success' | 'neutral'> = {
    on: 'warn',
    off: 'success',
    not_configured: 'neutral',
  };
  const WORD: Record<string, string> = {
    on: 'On',
    off: 'Off',
    not_configured: 'Not set up',
  };
  const SCOPE: Record<string, string> = {
    library: 'This library',
    deployment: 'This whole server',
  };

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<PageShell width="full" data-testid="outbound-page">
  <PageHeader
    title="What leaves this host"
    description={outbound?.sentence}
    describing={status === 'loading'}
  />

  {#if status === 'loading'}
    <div data-testid="outbound-loading"><Skeleton lines={6} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The list did not load"
      {error}
      onretry={() => {
        status = 'loading';
        void load();
      }}
    />
  {:else if outbound && outbound.entries.length === 0}
    <EmptyState
      icon="outbound"
      title="Nothing leaves this host"
      description={outbound.sentence}
    />
  {:else if outbound}
    <ul class="divide-y divide-line rounded-card border border-line">
      {#each outbound.entries as e (e.entry_id)}
        <li class="flex flex-col gap-1 p-4" data-testid="outbound-entry">
          <div class="flex flex-wrap items-center gap-2">
            <h2 class="text-title font-semibold text-fg-1">{e.label}</h2>
            <Badge tone={TONE[e.state] ?? 'neutral'}>{WORD[e.state] ?? e.state}</Badge>
            <span class="text-meta text-fg-3">{SCOPE[e.scope] ?? e.scope}</span>
          </div>
          <p class="text-body text-fg-2">{e.sends}</p>
          <p class="text-meta text-fg-3">{e.where_to_change}</p>
        </li>
      {/each}
    </ul>
  {/if}
</PageShell>
