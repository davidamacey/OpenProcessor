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
  import type { PhoneDevice, PhoneDevices } from '$contracts/ts/libraryWire';
  import { getPhoneDevices } from '$lib/api_libraryPhones';
  import ConnectPhoneDialog from '$lib/components/library/phones/ConnectPhoneDialog.svelte';
  import ForgetPhoneDialog from '$lib/components/library/phones/ForgetPhoneDialog.svelte';
  import PhoneList from '$lib/components/library/phones/PhoneList.svelte';
  import { toastStore } from '$stores/toast.svelte';

  let page = $state<PhoneDevices | null>(null);
  let devices = $state<PhoneDevice[]>([]);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let moreBusy = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  let connecting = $state(false);
  let forgetting = $state<PhoneDevice | null>(null);
  const ctrl = new AbortController();

  async function load(more = false): Promise<void> {
    try {
      const next = await getPhoneDevices(
        more ? (page?.next_cursor ?? null) : null,
        ctrl.signal,
      );
      page = next;
      devices = more ? [...devices, ...next.devices] : next.devices;
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (more) {
        moreError = e;
      } else {
        error = e;
        status = 'failed';
      }
    }
  }

  async function showMore(): Promise<void> {
    if (moreBusy) return;
    moreBusy = true;
    moreError = null;
    await load(true);
    moreBusy = false;
  }

  function forgot(device: PhoneDevice): void {
    devices = devices.filter((d) => d.device_id !== device.device_id);
    forgetting = null;
    toastStore.success(`${device.name} forgotten`);
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<PageShell data-testid="phones-page">
  <PageHeader title="Phones" description="The phones that back up into this library.">
    {#snippet actions()}
      <Button
        variant="primary"
        icon="qr-code"
        data-testid="phones-connect"
        disabled={!page}
        onclick={() => (connecting = true)}
      >
        Connect a phone
      </Button>
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <div data-testid="phones-loading"><Skeleton lines={4} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The phones did not load"
      {error}
      onretry={() => {
        status = 'loading';
        void load();
      }}
    />
  {:else}
    {#if page?.feed_sentence}
      <p
        class="mb-4 rounded-card border border-line bg-surface-1 p-3 text-body text-fg-2"
        data-testid="phones-feed-sentence"
      >
        {page.feed_sentence}
      </p>
    {/if}
    {#if devices.length === 0}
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
      <PhoneList {devices} onforget={(d) => (forgetting = d)} />
      {#if page?.next_cursor}
        <InfiniteFooter
          shown={devices.length}
          total={0}
          capped={false}
          unknown
          noun="phones"
          loading={moreBusy}
          error={moreError}
          testid="phones-more"
          onmore={() => showMore()}
        />
      {/if}
    {/if}
  {/if}
</PageShell>

{#if connecting && page}
  <ConnectPhoneDialog words={page.words} onclose={() => (connecting = false)} />
{/if}
{#if forgetting && page}
  <ForgetPhoneDialog
    device={forgetting}
    words={page.words}
    onforgot={forgot}
    onclose={() => (forgetting = null)}
  />
{/if}
