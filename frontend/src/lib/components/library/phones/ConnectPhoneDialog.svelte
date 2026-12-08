<script lang="ts">
  /**
   * "Connect a phone": the QR code of the server address, the library and a one-time pairing code
   * (the served `PhoneConnect` plus the pairing this signed-in computer made; never a credential),
   * the same text to copy, and one line of help. The phone scans the code and asks to join; this
   * dialog then names the phone and offers Approve and Deny (`PhonePairingController`). When the
   * pairing could not be made, the code carries no `pairing` and the app signs in through the
   * connect page instead. While the install uses its own certificate authority, the optional
   * steps that remove the browser's warning follow (`LocalCaSteps`).
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhoneConnect, PhoneScreenWords } from '$contracts/ts/libraryWire';
  import { getPhoneConnect } from '$lib/api_libraryPhones';
  import LocalCaSteps from '$lib/components/library/phones/LocalCaSteps.svelte';
  import { PhonePairingController } from '$lib/components/library/phones/phonePairing.svelte';
  import { qrDrawing } from '$lib/library/qrMatrix';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The served sentences of the page (`PhoneDevices.words`). */
    words: PhoneScreenWords;
    onclose: () => void;
  }
  let { words, onclose }: Props = $props();

  let connect = $state<PhoneConnect | null>(null);
  let failure = $state<unknown>(null);
  const ctrl = new AbortController();
  const pairing = new PhonePairingController();
  let verdictPanel = $state<HTMLElement | null>(null);

  const PLATFORM_WORDS: Record<string, string> = {
    ios: 'iPhone',
    android: 'Android phone',
  };
  const platformWord = $derived(PLATFORM_WORDS[pairing.platform ?? ''] ?? 'phone');
  /** The code is good to scan: nothing has claimed it yet. */
  const scannable = $derived(pairing.phase === 'open' || pairing.phase === 'unavailable');

  /** What the code carries and what Copy copies: the server address, the library and, when the install
   * signs its certificate with its own authority, the key the app trusts for it. `local_ca` is for this
   * page only. */
  const text = $derived(
    connect
      ? JSON.stringify({
          server_url: connect.server_url,
          library: connect.library,
          ...(connect.pin ? { pin: connect.pin } : {}),
          ...(pairing.phase === 'open' && pairing.code ? { pairing: pairing.code } : {}),
        })
      : '',
  );
  const drawing = $derived(connect ? qrDrawing(text) : null);

  async function load(): Promise<void> {
    failure = null;
    try {
      connect = await getPhoneConnect(ctrl.signal);
    } catch (e) {
      if (!ctrl.signal.aborted) failure = e;
      return;
    }
    await pairing.begin(connect.library);
  }
  onMount(() => {
    void load();
    return () => {
      ctrl.abort();
      pairing.stop();
    };
  });

  // The phone's name appears while the person looks at the code: move the reading position to it.
  $effect(() => {
    if (pairing.phase === 'waiting') verdictPanel?.focus();
  });

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      toastStore.success('Connection text copied');
    } catch {
      toastStore.error('The connection text could not be copied');
    }
  }
</script>

<Modal
  label="Connect a phone"
  {onclose}
  panelClass="max-h-[90vh] w-full max-w-md overflow-y-auto rounded-lg border border-line bg-surface-0 p-5 shadow-2xl"
  data-testid="connect-phone-dialog"
>
  <h3 class="mb-3 text-title font-semibold text-fg-1">Connect a phone</h3>
  {#if failure}
    <ErrorState
      title="The connection code did not load"
      error={failure}
      onretry={() => void load()}
    />
  {:else if !connect || !drawing || pairing.phase === 'idle' || pairing.phase === 'starting'}
    <div data-testid="connect-loading"><Skeleton lines={4} /></div>
  {:else}
    <div aria-live="polite">
      {#if pairing.phase === 'waiting'}
        <section
          bind:this={verdictPanel}
          tabindex="-1"
          class="mb-3 rounded-card border border-line-strong p-4 outline-none"
          aria-labelledby="pairing-title"
          data-testid="pairing-waiting"
        >
          <h4 id="pairing-title" class="mb-1 text-body font-semibold text-fg-1">
            A phone wants to connect
          </h4>
          <p class="mb-3 text-body text-fg-2">
            <span class="font-medium text-fg-1" data-testid="pairing-device">
              {pairing.deviceName}
            </span>
            ({platformWord}) scanned the code. Approve it only if this is your phone: it
            will back up photos into {connect.library}.
          </p>
          <div class="flex gap-2">
            <Button
              variant="primary"
              icon="check"
              loading={pairing.deciding === 'approve'}
              disabled={pairing.deciding !== null}
              data-testid="pairing-approve"
              onclick={() => void pairing.decide('approve')}
            >
              Approve
            </Button>
            <Button
              icon="x"
              loading={pairing.deciding === 'deny'}
              disabled={pairing.deciding !== null}
              data-testid="pairing-deny"
              onclick={() => void pairing.decide('deny')}
            >
              Deny
            </Button>
          </div>
        </section>
      {:else if pairing.phase === 'approved'}
        <p class="mb-3 text-body text-fg-2" data-testid="pairing-approved">
          Approved. {pairing.deviceName} is finishing the connection.
        </p>
      {:else if pairing.phase === 'connected'}
        <p class="mb-3 text-body text-fg-1" data-testid="pairing-connected">
          {pairing.deviceName} is connected. It appears in the list of phones.
        </p>
      {:else if pairing.phase === 'denied' || pairing.phase === 'expired'}
        <div class="mb-3" data-testid="pairing-ended">
          <p class="mb-2 text-body text-fg-2">
            {pairing.phase === 'denied'
              ? `You turned ${pairing.deviceName ?? 'the phone'} away.`
              : 'The code ran out before a phone was approved.'}
          </p>
          <Button
            icon="refresh-cw"
            data-testid="pairing-new-code"
            onclick={() => void pairing.begin(connect!.library)}
          >
            Show a new code
          </Button>
        </div>
      {/if}
      {#if pairing.error}
        <p
          class="mb-3 text-body text-danger-text"
          role="alert"
          data-testid="pairing-error"
        >
          {pairing.error}
        </p>
      {/if}
    </div>
    {#if scannable}
      <p class="mb-3 text-body text-fg-2">{words.connect_help}</p>
      <div
        class="mx-auto mb-3 w-56 max-w-full rounded-card border border-line-strong p-2"
      >
        <svg
          viewBox="-2 -2 {drawing.size + 4} {drawing.size + 4}"
          role="img"
          aria-label="QR code with the server address and the library"
          shape-rendering="crispEdges"
          data-testid="connect-qr"
        >
          <rect
            x="-2"
            y="-2"
            width={drawing.size + 4}
            height={drawing.size + 4}
            fill="#fff"
          />
          <path d={drawing.path} fill="#000" />
        </svg>
      </div>
      {#if pairing.phase === 'unavailable'}
        <div class="mb-3" data-testid="pairing-unavailable">
          <p class="mb-2 text-meta text-fg-3">
            This code does not confirm here, so the phone will ask you to sign in on it.
          </p>
          <Button
            icon="shield-check"
            data-testid="pairing-retry"
            onclick={() => void pairing.begin(connect!.library)}
          >
            Confirm on this computer
          </Button>
        </div>
      {/if}
      <dl class="mb-3 grid gap-2 text-body">
        <div>
          <dt class="text-meta text-fg-3">Server address</dt>
          <dd class="break-all text-fg-1" data-testid="connect-server">
            {connect.server_url}
          </dd>
        </div>
        <div>
          <dt class="text-meta text-fg-3">Library</dt>
          <dd class="break-all text-fg-1" data-testid="connect-library">
            {connect.library}
          </dd>
        </div>
      </dl>
      <p class="mb-3 text-meta text-fg-3">{words.connect_copy_help}</p>
    {/if}
    {#if connect.local_ca}
      <LocalCaSteps help={connect.local_ca} />
    {/if}
  {/if}
  <div class="flex justify-end gap-2">
    {#if connect && scannable}
      <Button icon="copy" data-testid="connect-copy" onclick={() => void copy()}>
        Copy connection text
      </Button>
    {/if}
    <Button variant="primary" onclick={onclose}>Done</Button>
  </div>
</Modal>
