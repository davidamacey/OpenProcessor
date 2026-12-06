<script lang="ts">
  /**
   * "Connect a phone": the QR code of the server address and the library (the served
   * `PhoneConnect`; never a credential), the same text to copy, and one line of help. The app
   * reads the code, then signs in through the connect page. While the install uses its own
   * certificate authority, the optional steps that remove the browser's warning follow (`LocalCaSteps`).
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhoneConnect, PhoneScreenWords } from '$contracts/ts/libraryWire';
  import { getPhoneConnect } from '$lib/api_libraryPhones';
  import LocalCaSteps from '$lib/components/library/phones/LocalCaSteps.svelte';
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

  /** What the code carries and what Copy copies: the server address, the library and, when the install
   * signs its certificate with its own authority, the key the app trusts for it. `local_ca` is for this
   * page only. */
  const text = $derived(
    connect
      ? JSON.stringify({
          server_url: connect.server_url,
          library: connect.library,
          ...(connect.pin ? { pin: connect.pin } : {}),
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
    }
  }
  onMount(() => {
    void load();
    return () => ctrl.abort();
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
  {:else if !connect || !drawing}
    <div data-testid="connect-loading"><Skeleton lines={4} /></div>
  {:else}
    <p class="mb-3 text-body text-fg-2">{words.connect_help}</p>
    <div class="mx-auto mb-3 w-56 max-w-full rounded-card border border-line-strong p-2">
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
    {#if connect.local_ca}
      <LocalCaSteps help={connect.local_ca} />
    {/if}
  {/if}
  <div class="flex justify-end gap-2">
    {#if connect}
      <Button icon="copy" data-testid="connect-copy" onclick={() => void copy()}>
        Copy connection text
      </Button>
    {/if}
    <Button variant="primary" onclick={onclose}>Done</Button>
  </div>
</Modal>
