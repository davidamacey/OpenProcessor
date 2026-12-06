<script lang="ts">
  /**
   * The optional steps that remove the browser's certificate warning on a phone, shown below the connect
   * code while the install uses its own certificate authority: a code and a link for the public
   * certificate the web app serves, then the served steps of each kind of phone. The app needs none of
   * it (the connect code carries the key it trusts). Every sentence comes from the server.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { LocalCaHelp } from '$contracts/ts/libraryWire';
  import { qrDrawing } from '$lib/library/qrMatrix';

  interface Props {
    help: LocalCaHelp;
  }
  let { help }: Props = $props();

  const drawing = $derived(qrDrawing(help.ca_url));
</script>

<Disclosure
  class="mb-3 rounded-card border border-line bg-surface-1 p-3"
  summaryClass="text-body font-semibold text-fg-1"
  data-testid="local-ca"
>
  {#snippet summary()}{help.title}{/snippet}
  <p class="my-2 text-body text-fg-2">{help.intro}</p>
  <div class="mx-auto mb-3 w-40 max-w-full rounded-card border border-line-strong p-2">
    <svg
      viewBox="-2 -2 {drawing.size + 4} {drawing.size + 4}"
      role="img"
      aria-label="QR code with the address of the certificate"
      shape-rendering="crispEdges"
      data-testid="local-ca-qr"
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
  <div class="mb-3 flex justify-center">
    <!-- eslint-disable-next-line svelte/no-navigation-without-resolve -- the served address of a file, not a route of the app -->
    <a class="btn" href={help.ca_url} data-testid="local-ca-link">
      <Icon name="download" size={16} />
      Download the certificate
    </a>
  </div>
  <h5 class="mb-1 flex items-center gap-1 text-meta font-semibold text-fg-2">
    <Icon name="smartphone" size={14} class="text-fg-3" />
    iPhone
  </h5>
  <ol class="mb-3 list-decimal pl-5 text-body text-fg-2" data-testid="local-ca-ios">
    {#each help.ios_steps as step (step)}
      <li>{step}</li>
    {/each}
  </ol>
  <h5 class="mb-1 text-meta font-semibold text-fg-2">Android</h5>
  <ol class="list-decimal pl-5 text-body text-fg-2" data-testid="local-ca-android">
    {#each help.android_steps as step (step)}
      <li>{step}</li>
    {/each}
  </ol>
</Disclosure>
