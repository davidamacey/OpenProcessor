<script lang="ts">
  /**
   * The page the phone app opens in the system browser (RFC 8252): behind the web sign-in, it
   * names the device and library the app asked for and has one "Connect this iPhone" button.
   * The button asks the server for the one-time code (`POST /curation/account/devices/connect`)
   * and opens the address it serves, which hands the code back to the app. States: ready,
   * connecting, connected (the app has been opened) and failed (the served sentence).
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { connectDevice } from '$lib/api_libraryPhones';
  import { backTo } from '$lib/projectPaths';

  interface Params {
    device_name: string;
    platform: string;
    challenge: string;
    state: string;
    library: string;
  }
  interface Props {
    params: Params;
    /** Every value the app must send was in the address. */
    complete: boolean;
    /** Opens the served address; the browser hands a private-use scheme to the app. */
    navigate?: (url: string) => void;
  }
  let {
    params,
    complete,
    navigate = (url) => window.location.assign(url),
  }: Props = $props();

  let phase = $state<'ready' | 'connecting' | 'connected' | 'failed'>('ready');
  let failure = $state('');

  const label = $derived(params.platform === 'android' ? 'phone' : 'iPhone');

  async function connect(): Promise<void> {
    if (phase === 'connecting') return;
    phase = 'connecting';
    failure = '';
    try {
      const answer = await connectDevice({
        device_name: params.device_name,
        platform: params.platform,
        challenge: params.challenge,
        state: params.state,
        project: params.library,
      });
      phase = 'connected';
      navigate(answer.redirect);
    } catch (e) {
      failure = apiErrorText(e);
      phase = 'failed';
    }
  }
</script>

<main>
  <PageShell data-testid="connect-device-page">
    <PageHeader
      title="Connect this {label}"
      description="Let the Cropwright app on your {label} back up to this library."
      back={backTo('/')}
    />
    {#if !complete}
      <EmptyState
        icon="smartphone"
        title="This page needs the app"
        description="The Cropwright app opens this page with the name of your phone and the library to connect. Start again from the app."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve('/')} data-testid="connect-open-app">
            Open the app
          </a>
        {/snippet}
      </EmptyState>
    {:else}
      <dl class="mb-4 grid gap-2 text-body" data-testid="connect-asked">
        <div>
          <dt class="text-meta text-fg-3">Device</dt>
          <dd class="text-fg-1" data-testid="connect-device-name">
            {params.device_name}
          </dd>
        </div>
        <div>
          <dt class="text-meta text-fg-3">Library</dt>
          <dd class="text-fg-1" data-testid="connect-device-library">{params.library}</dd>
        </div>
      </dl>
      {#if phase === 'failed'}
        <div class="mb-4">
          <ErrorState title="The phone was not connected" message={failure} />
        </div>
      {/if}
      {#if phase === 'connected'}
        <p class="text-body text-fg-2" data-testid="connect-done">
          The app should open now. If it does not, go back to it and try again.
        </p>
      {:else}
        <Button
          variant="primary"
          icon="smartphone"
          loading={phase === 'connecting'}
          data-testid="connect-device"
          onclick={() => void connect()}
        >
          {phase === 'failed' ? 'Try again' : `Connect this ${label}`}
        </Button>
      {/if}
    {/if}
  </PageShell>
</main>
