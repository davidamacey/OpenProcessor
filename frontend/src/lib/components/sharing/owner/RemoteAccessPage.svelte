<script lang="ts">
  /**
   * Whether links and shares can be reached from outside the home network: the server's own
   * checks, each with its state and a plain sentence, and the guide page that explains the fix.
   * The checks, their words and the guide addresses are all served.
   */
  import { onMount } from 'svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { RemoteAccess, RemoteAccessCheck } from '$contracts/ts/libraryWire';
  import { getRemoteAccess } from '$lib/api_sharing';
  import { ReadState } from '$lib/sharing/readState.svelte';

  const access = new ReadState<RemoteAccess>((s) => getRemoteAccess(s));

  onMount(() => {
    void access.load();
    return () => access.dispose();
  });

  const TONE = {
    ok: 'success',
    warning: 'warn',
    problem: 'danger',
    unknown: 'neutral',
  } as const;
  const WORD = {
    ok: 'Ready',
    warning: 'Check',
    problem: 'Fix this',
    unknown: 'Not known',
  } as const;
  const ICON = {
    ok: 'circle-check',
    warning: 'triangle-alert',
    problem: 'circle-x',
    unknown: 'circle-help',
  } as const;

  const stateOf = (c: RemoteAccessCheck) => c.state as keyof typeof TONE;
</script>

<PageShell>
  <PageHeader
    title="Remote access"
    description="What has to be true for a link to work from outside your home network."
  />
  <div data-testid="remote-access">
    {#if access.status === 'loading'}
      <div data-testid="remote-loading"><Skeleton lines={6} /></div>
    {:else if access.status === 'failed' || !access.data}
      <ErrorState
        title="The checks did not run"
        error={access.error}
        onretry={() => void access.load()}
      />
    {:else}
      <p class="mb-4 text-body text-fg-1" data-testid="remote-summary">
        {access.data.sentence}
      </p>
      <ul class="flex flex-col divide-y divide-line rounded-card border border-line">
        {#each access.data.checks as c (c.check)}
          <li class="flex flex-wrap items-start gap-3 p-4" data-testid="remote-check">
            <Icon name={ICON[stateOf(c)]} size={20} class="mt-0.5 shrink-0 text-fg-2" />
            <div class="min-w-0 flex-1">
              <p
                class="flex flex-wrap items-center gap-2 text-body font-medium text-fg-1"
              >
                {c.label}
                <Chip tone={TONE[stateOf(c)]}>{WORD[stateOf(c)]}</Chip>
              </p>
              <p class="text-meta text-fg-2">{c.sentence}</p>
            </div>
            {#if c.guide_url}
              <!-- eslint-disable svelte/no-navigation-without-resolve -- a served guide page, not a SvelteKit route -->
              <a
                class="btn-sm btn-ghost touch:min-h-11"
                href={c.guide_url}
                target="_blank"
                rel="noopener noreferrer"
                data-testid="remote-guide"
              >
                <Icon name="external-link" size={14} />Open the guide
              </a>
              <!-- eslint-enable svelte/no-navigation-without-resolve -->
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
  </div>
</PageShell>
