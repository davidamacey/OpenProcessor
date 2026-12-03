<script lang="ts">
  /**
   * `/s/#<key>`: a link's key is in the address fragment, which no server or log ever receives.
   * It is read once here, posted in a body (never in a path or query), and as soon as the
   * server has answered the address is replaced with `/s/l/<link_id>` so the key is in neither
   * the visible address nor a later history entry. A reload then resumes through the per-link
   * cookie (`/s/l/[link_id]`). An address with no key says so.
   */
  import { goto } from '$app/navigation';
  import PublicShell from '$components/account/PublicShell.svelte';
  import LinkGate from '$components/sharing/link/LinkGate.svelte';
  import { keyFromHash } from '$components/sharing/link/linkAddress';
  import { resolve } from '$app/paths';

  const key = typeof window === 'undefined' ? null : keyFromHash(window.location.hash);

  function opened(linkId: string): void {
    // Shallow and replacing: the address changes, the page stays, no history entry holds the key.
    void goto(resolve('/s/l/[link_id]', { link_id: linkId }), {
      shallow: true,
      replace: true,
    });
  }
</script>

{#if key}
  <LinkGate entry={{ kind: 'key', key }} onopened={opened} />
{:else}
  <PublicShell
    title="This link is missing its key"
    description="Open the link you were sent again, in full."
  >
    <p class="text-body text-fg-2" data-testid="link-no-key">
      The address you opened has no key at the end of it.
    </p>
  </PublicShell>
{/if}
