<script lang="ts">
  /**
   * The Phones page: every phone that backs up into this library, with the served state words,
   * counts and last error; forget a phone; connect a new one with a QR code.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhoneDevice } from '$contracts/ts/libraryWire';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import ConnectPhoneDialog from '$lib/components/library/phones/ConnectPhoneDialog.svelte';
  import ForgetPhoneDialog from '$lib/components/library/phones/ForgetPhoneDialog.svelte';
  import PhoneList from '$lib/components/library/phones/PhoneList.svelte';
  import { PhoneDevicesController } from '$lib/components/library/phones/phoneDevices.svelte';
  import { toastStore } from '$stores/toast.svelte';

  const phones = new PhoneDevicesController();
  let connecting = $state(false);
  // A refusal (a 4xx, such as `project_reserved` on the built-in library) names what the server will
  // not do: it is shown as served, with no Retry and no way to pair a phone.
  const refused = $derived(
    phones.error instanceof ApiError &&
      phones.error.status >= 400 &&
      phones.error.status < 500,
  );
  let forgetting = $state<PhoneDevice | null>(null);

  function forgot(device: PhoneDevice): void {
    phones.removed(device);
    forgetting = null;
    toastStore.success(`${device.name} forgotten`);
  }

  // The list follows the server while the page is open: a backup that lands photos changes a phone's
  // counts, its last seen and its last error.
  onMount(() => {
    void phones.load();
    const stop = phones.start();
    return () => {
      stop();
      phones.dispose();
    };
  });
</script>

<PageShell data-testid="phones-page">
  <PageHeader title="Phones" description="The phones that back up into this library.">
    {#snippet actions()}
      <Button
        variant="primary"
        icon="qr-code"
        data-testid="phones-connect"
        disabled={!phones.page || phones.status === 'failed'}
        onclick={() => (connecting = true)}
      >
        Connect a phone
      </Button>
    {/snippet}
  </PageHeader>

  {#if phones.status === 'loading'}
    <div data-testid="phones-loading"><Skeleton lines={4} /></div>
  {:else if phones.status === 'failed'}
    <ErrorState
      title={refused
        ? 'Phones cannot back up into this library'
        : 'The phones did not load'}
      error={phones.error}
      onretry={refused ? undefined : () => void phones.load()}
    />
  {:else}
    {#if phones.page?.feed_sentence}
      <p
        class="mb-4 rounded-card border border-line bg-surface-1 p-3 text-body text-fg-2"
        data-testid="phones-feed-sentence"
      >
        {phones.page.feed_sentence}
      </p>
    {/if}
    {#if phones.refreshError}
      <p
        class="mb-4 rounded-card border border-warn-line bg-surface-1 p-3 text-body text-warn-text"
        role="status"
        data-testid="phones-refresh-error"
      >
        These numbers may be behind: {apiErrorText(phones.refreshError)}
      </p>
    {/if}
    {#if phones.devices.length === 0}
      <EmptyState
        icon="smartphone"
        title="No phones yet"
        description="A phone appears here after you connect it and it backs up its first photo."
      >
        {#snippet action()}
          <Button icon="qr-code" onclick={() => (connecting = true)}>
            Connect a phone
          </Button>
        {/snippet}
      </EmptyState>
    {:else}
      <PhoneList devices={phones.devices} onforget={(d) => (forgetting = d)} />
      {#if phones.page?.next_cursor}
        <InfiniteFooter
          shown={phones.devices.length}
          total={0}
          capped={false}
          unknown
          noun="phones"
          loading={phones.moreBusy}
          error={phones.moreError}
          testid="phones-more"
          onmore={() => phones.more()}
        />
      {/if}
    {/if}
  {/if}
</PageShell>

{#if connecting && phones.page}
  <ConnectPhoneDialog words={phones.page.words} onclose={() => (connecting = false)} />
{/if}
{#if forgetting && phones.page}
  <ForgetPhoneDialog
    device={forgetting}
    words={phones.page.words}
    onforgot={forgot}
    onclose={() => (forgetting = null)}
  />
{/if}
